"""Two local replicas sharing one OpenAI endpoint. No response-body buffering."""
import asyncio
import hashlib
import json
import os
from collections import OrderedDict

import aiohttp
from aiohttp import web


DEFAULT_POLICY = "count-plus-tiehash"
POLICIES = (DEFAULT_POLICY, "locality")
# Locality: a warm worker is kept while its outstanding count exceeds the least
# busy worker's by at most this many requests, so the gap after assignment is
# at most LOCALITY_SLACK + 1.
LOCALITY_SLACK = 1
AFFINITY_ENTRIES = 4096
ROUTER = web.AppKey("router", object)


class Router:
    def __init__(self, origins, policy=None, affinity_entries=AFFINITY_ENTRIES):
        self.origins = origins
        self.active = [0] * len(origins)
        self.policy = policy or os.environ.get("ROUTING_POLICY") or DEFAULT_POLICY
        if self.policy not in POLICIES:
            raise ValueError(f"ROUTING_POLICY must be one of {POLICIES}, got {self.policy!r}")
        # Prefix digest -> worker that last completed a request with that first
        # turn. Insertion-ordered, oldest evicted. Only the locality policy uses it.
        self.affinity = OrderedDict()
        self.affinity_entries = affinity_entries

    async def session(self, app):
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=3)
        async with aiohttp.ClientSession(
            timeout=timeout, auto_decompress=False, trust_env=False,
            connector=aiohttp.TCPConnector(limit=0),
        ) as self.http:
            yield

    async def health(self, request):
        async def probe(origin):
            async with self.http.get(origin + "/health", timeout=3) as response:
                return response.status == 200
        statuses = await asyncio.gather(*(probe(o) for o in self.origins), return_exceptions=True)
        return web.Response(status=200 if all(s is True for s in statuses) else 503)

    @staticmethod
    def prefix(body):
        messages = body.get("messages")
        prefix = body.get("prompt", "")
        if isinstance(messages, list):
            prefix = next((m.get("content") for m in messages
                           if isinstance(m, dict) and m.get("role") == "user"), "")
        return str(prefix)[:512]

    def choose(self, body):
        # Keep the first user turn of a conversation on the same card on ties.
        # Once one card is busier, send the next request to the less busy card.
        prefix = self.prefix(body)
        digest = hashlib.blake2b(prefix.encode(), digest_size=4).digest()
        preferred = int.from_bytes(digest, "big") % len(self.origins)
        least = min(range(len(self.origins)), key=lambda i: (self.active[i], i != preferred))
        if self.policy != "locality":
            return least, None
        # An empty first turn carries no locality, so unrelated requests without
        # one never share an affinity entry.
        key = digest if prefix else None
        warm = self.affinity.get(key)
        if warm is not None and self.active[warm] - self.active[least] <= LOCALITY_SLACK:
            return warm, key
        return least, key

    def remember(self, key, worker):
        if key is None:
            return
        self.affinity[key] = worker
        self.affinity.move_to_end(key)
        while len(self.affinity) > self.affinity_entries:
            self.affinity.popitem(last=False)

    def forget(self, key, worker):
        if key is not None and self.affinity.get(key) == worker:
            del self.affinity[key]

    async def forward(self, request):
        raw = await request.read()
        if request.method == "POST":
            try:
                body = json.loads(raw)
                if not isinstance(body, dict):
                    raise ValueError
            except (ValueError, UnicodeError):
                raise web.HTTPBadRequest(text="Expected a JSON object")
            worker, key = self.choose(body)
        else:
            worker, key = 0, None
        self.active[worker] += 1
        out = None
        try:
            headers = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
            async with self.http.request(request.method, self.origins[worker] + request.path,
                                         data=raw or None, headers=headers) as source:
                headers = {k: source.headers[k] for k in ("Content-Type", "Retry-After", "Content-Encoding")
                           if k in source.headers}
                out = web.StreamResponse(status=source.status, headers=headers)
                await out.prepare(request)
                async for chunk in source.content.iter_any():
                    await out.write(chunk)
                await out.write_eof()
                # Record only fully delivered 2xx responses. Cancelled or failed
                # calls never add an entry; a 5xx or transport error from this
                # worker removes an entry that points at it.
                if 200 <= source.status < 300:
                    self.remember(key, worker)
                elif source.status >= 500:
                    self.forget(key, worker)
                return out
        except (aiohttp.ClientError, TimeoutError):
            self.forget(key, worker)
            if out is not None and out.prepared:
                if request.transport:
                    request.transport.close()
                raise
            raise web.HTTPBadGateway(text="Inference worker unavailable")
        finally:
            self.active[worker] -= 1


def application(origins, policy=None):
    router = Router(origins, policy)
    app = web.Application(client_max_size=32 * 1024**2)
    app[ROUTER] = router
    app.cleanup_ctx.append(router.session)
    app.router.add_get("/health", router.health)
    app.router.add_get("/v1/models", router.forward)
    for path in ("/v1/completions", "/v1/chat/completions"):
        app.router.add_post(path, router.forward)
    return app


if __name__ == "__main__":
    web.run_app(application(["http://127.0.0.1:8100", "http://127.0.0.1:8101"]),
                host="127.0.0.1", port=8000, access_log=None, handler_cancellation=True)
