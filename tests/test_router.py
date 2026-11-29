import asyncio
import unittest

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from scripts.router import application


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
        self.client = TestClient(TestServer(application(self.origins)))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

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
