import asyncio
import json
import os
import unittest
from unittest import mock

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from scripts.router import LOCALITY_SLACK, ROUTER, Router, application


def chat(prefix, **extra):
    return json.dumps({"messages": [{"role": "system", "content": "shared"},
                                    {"role": "user", "content": prefix}], **extra}).encode()


class RouterTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.origins = []
        self.release = asyncio.Event()
        self.calls = []
        self.healthy = [True, True]
        for i in range(2):
            app = web.Application()

            async def health(request, i=i):
                return web.Response(status=200 if self.healthy[i] else 503)

            async def reply(request, i=i):
                raw = await request.read()
                self.calls.append((i, raw))
                if b"boom" in raw:
                    return web.Response(status=500, text="engine error")
                if b"drop" in raw:
                    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                    await resp.prepare(request)
                    await resp.write(b"data: partial\n\n")
                    request.transport.close()
                    return resp
                if request.path.endswith("chat/completions"):
                    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                    await resp.prepare(request)
                    await resp.write(b"data: first\n\n")
                    await self.release.wait()
                    await resp.write(b'data: {"usage":{"completion_tokens":32}}\n\ndata: [DONE]\n\n')
                    return resp
                return web.Response(body=raw, content_type="application/json")

            app.router.add_get("/health", health)
            app.router.add_post("/v1/chat/completions", reply)
            app.router.add_post("/v1/completions", reply)
            server = TestServer(app)
            await server.start_server()
            self.addAsyncCleanup(server.close)
            self.origins.append(str(server.make_url("")).rstrip("/"))
        self.client = await self.start_router()

    async def start_router(self, policy=None):
        env = {k: v for k, v in os.environ.items() if k != "ROUTING_POLICY"}
        if policy:
            env["ROUTING_POLICY"] = policy
        with mock.patch.dict(os.environ, env, clear=True):
            app = application(self.origins)
        client = TestClient(TestServer(app, handler_cancellation=True))
        await client.start_server()
        self.addAsyncCleanup(client.close)
        return client

    async def hold(self, client, raw):
        """Open a stream that stays outstanding until release; return (response, worker)."""
        response = await client.post("/v1/chat/completions", data=raw)
        self.assertEqual(await asyncio.wait_for(response.content.readline(), 1), b"data: first\n")
        return response, self.calls[-1][0]

    async def complete(self, client, raw):
        response = await client.post("/v1/completions", data=raw)
        self.assertEqual(await response.read(), raw)
        return self.calls[-1][0]

    async def drain(self, responses):
        self.release.set()
        for response in responses:
            self.assertTrue((await response.read()).endswith(b"data: [DONE]\n\n"))

    async def test_inflight_distribution_and_incremental_stream(self):
        raw = b'{"messages":[{"role":"user","content":"same prefix"}],"ignore_eos":true}'
        first = await self.client.post("/v1/chat/completions", data=raw)
        try:
            self.assertEqual(await asyncio.wait_for(first.content.readline(), 1), b"data: first\n")
            second = await self.client.post("/v1/completions", data=raw)
            self.assertEqual(await second.read(), raw)
            self.assertEqual({i for i, _ in self.calls}, {0, 1})
            self.assertTrue(all(sent == raw for _, sent in self.calls))
        finally:
            self.release.set()
        self.assertIn(b'{"usage":{"completion_tokens":32}}\n\ndata: [DONE]', await first.read())

    async def test_health_requires_both_workers(self):
        self.assertEqual((await self.client.get("/health")).status, 200)
        self.healthy[1] = False
        self.assertEqual((await self.client.get("/health")).status, 503)

    async def test_policy_selection(self):
        self.assertEqual(self.client.server.app[ROUTER].policy, "count-plus-tiehash")
        self.assertEqual((await self.start_router("locality")).server.app[ROUTER].policy, "locality")
        with self.assertRaises(ValueError):
            Router(self.origins, "sticky")

    async def test_default_policy_keeps_no_affinity(self):
        raw = chat("warm prefix")
        warm = await self.complete(self.client, raw)
        held, worker = await self.hold(self.client, raw)
        self.assertEqual(worker, warm)
        self.assertNotEqual(await self.complete(self.client, raw), warm)
        self.assertEqual(len(self.client.server.app[ROUTER].affinity), 0)
        await self.drain([held])

    async def test_locality_sticks_to_warm_worker_when_modestly_busier(self):
        client = await self.start_router("locality")
        bodies = [chat("warm prefix"), chat("warm prefix", stream=True),
                  chat("warm prefix", temperature=0.7), chat("warm prefix", n=1), chat("warm prefix")]
        warm = await self.complete(client, bodies[0])
        first, worker = await self.hold(client, bodies[1])
        self.assertEqual(worker, warm)
        # Warm card is one request busier (within the slack): stay on it.
        self.assertEqual(await self.complete(client, bodies[2]), warm)
        second, worker = await self.hold(client, bodies[3])
        self.assertEqual(worker, warm)
        # Two busier exceeds the slack: fall back to the less busy card.
        self.assertNotEqual(await self.complete(client, bodies[4]), warm)
        # Bodies reach the workers byte-for-byte as sent.
        self.assertEqual([sent for _, sent in self.calls], bodies)
        await self.drain([first, second])

    async def test_locality_balances_crowd(self):
        client = await self.start_router("locality")
        warm = await self.complete(client, chat("popular"))
        held = [await self.hold(client, chat("popular")) for _ in range(6)]
        per_card = [sum(w == i for _, w in held) for i in range(2)]
        self.assertEqual(per_card[warm], 4)
        self.assertLessEqual(per_card[warm] - per_card[1 - warm], LOCALITY_SLACK + 1)
        # Unrelated conversations are never steered toward the warm card.
        others = [await self.hold(client, chat(f"unrelated {n}")) for n in range(4)]
        self.assertEqual([w for _, w in others[:2]], [1 - warm, 1 - warm])
        held += others
        self.assertEqual([sum(w == i for _, w in held) for i in range(2)], [5, 5])
        self.assertEqual(client.server.app[ROUTER].active, [5, 5])
        await self.drain([r for r, _ in held])
        self.assertEqual(client.server.app[ROUTER].active, [0, 0])

    async def test_locality_does_not_record_failures_or_cancellations(self):
        client = await self.start_router("locality")
        router = client.server.app[ROUTER]
        response = await client.post("/v1/completions", data=chat("p", fail="boom"))
        self.assertEqual(response.status, 500)
        response = await client.post("/v1/completions", data=chat("q", fail="drop"))
        with self.assertRaises(aiohttp.ClientError):
            await response.read()
        cancelled, _ = await self.hold(client, chat("r"))
        cancelled.close()
        for _ in range(100):
            if router.active == [0, 0]:
                break
            await asyncio.sleep(0.01)
        self.assertEqual(router.active, [0, 0])
        self.assertEqual(len(router.affinity), 0)
        # A worker error on a warm prefix drops its entry instead of keeping it.
        warm = await self.complete(client, chat("p"))
        self.assertEqual(list(router.affinity.values()), [warm])
        response = await client.post("/v1/completions", data=chat("p", fail="boom"))
        self.assertEqual((response.status, self.calls[-1][0]), (500, warm))
        self.assertEqual(len(router.affinity), 0)
        self.release.set()

    def test_affinity_is_bounded_and_ignores_empty_prefix(self):
        router = Router(["a", "b"], "locality", affinity_entries=2)
        for n in range(3):
            worker, key = router.choose({"prompt": f"p{n}"})
            router.remember(key, n % 2)
        self.assertEqual(len(router.affinity), 2)
        self.assertEqual(router.choose({"messages": [{"role": "system", "content": "s"}]})[1], None)
        self.assertEqual(router.choose({"prompt": ""})[1], None)
