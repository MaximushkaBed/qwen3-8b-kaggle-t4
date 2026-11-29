"""Two local replicas sharing one OpenAI endpoint. No response-body buffering."""
import asyncio
import hashlib
import json

import aiohttp
from aiohttp import web


class Router:
    def __init__(self, origins):
        self.origins = origins
        self.active = [0] * len(origins)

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

    def choose(self, body):
        # Keep the first user turn of a conversation on the same card on ties.
        # Once one card is busier, send the next request to the less busy card.
        messages = body.get("messages")
        prefix = body.get("prompt", "")
        if isinstance(messages, list):
            prefix = next((m.get("content") for m in messages
                           if isinstance(m, dict) and m.get("role") == "user"), "")
        digest = hashlib.blake2b(str(prefix)[:512].encode(), digest_size=4).digest()
        preferred = int.from_bytes(digest, "big") % len(self.origins)
        return min(range(len(self.origins)), key=lambda i: (self.active[i], i != preferred))

    async def forward(self, request):
        raw = await request.read()
        if request.method == "POST":
            try:
                body = json.loads(raw)
                if not isinstance(body, dict):
                    raise ValueError
            except (ValueError, UnicodeError):
                raise web.HTTPBadRequest(text="Expected a JSON object")
            worker = self.choose(body)
        else:
            worker = 0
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
                return out
        except (aiohttp.ClientError, TimeoutError):
            if out is not None and out.prepared:
                if request.transport:
                    request.transport.close()
                raise
            raise web.HTTPBadGateway(text="Inference worker unavailable")
        finally:
            self.active[worker] -= 1


def application(origins):
    router = Router(origins)
    app = web.Application(client_max_size=32 * 1024**2)
    app.cleanup_ctx.append(router.session)
    app.router.add_get("/health", router.health)
    app.router.add_get("/v1/models", router.forward)
    for path in ("/v1/completions", "/v1/chat/completions"):
        app.router.add_post(path, router.forward)
    return app


if __name__ == "__main__":
    web.run_app(application(["http://127.0.0.1:8100", "http://127.0.0.1:8101"]),
                host="127.0.0.1", port=8000, access_log=None, handler_cancellation=True)
