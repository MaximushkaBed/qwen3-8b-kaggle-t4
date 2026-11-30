"""Probe the four API routes over loopback, including incremental SSE and final usage."""
import argparse
import json
import time
from urllib.request import Request, urlopen


def probe(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    return urlopen(Request("http://127.0.0.1:8000" + path, data=data,
                           headers={"Content-Type": "application/json"}), timeout=120)


def check_usage(usage, expected):
    assert usage["completion_tokens"] == expected, usage
    assert usage["prompt_tokens"] > 0 and usage["total_tokens"] == usage["prompt_tokens"] + expected, usage


def check(model="qwen3-8b"):
    with probe("/health") as r:
        assert r.status == 200
    with probe("/v1/models") as r:
        assert model in [m["id"] for m in json.load(r)["data"]]
    results = []
    prompt = "List the first twenty positive integers in order, separated by commas."
    for chat in (False, True):
        path = "/v1/chat/completions" if chat else "/v1/completions"
        base = {"messages": [{"role": "user", "content": prompt}],
                "chat_template_kwargs": {"enable_thinking": False}} if chat else {"prompt": prompt}
        base.update(model=model, max_tokens=32, temperature=0, ignore_eos=True)
        with probe(path, dict(base, stream=False)) as r:
            response = json.load(r)
        check_usage(response["usage"], 32)
        choice = response["choices"][0]
        message = choice["message"] if chat else {"content": choice["text"]}
        assert message["content"] and not message.get("reasoning") and not message.get("reasoning_content"), message
        assert "<think>" not in message["content"].lower(), message
        started = time.monotonic()
        stamps, text, usage, done = [], [], None, False
        with probe(path, dict(base, stream=True, stream_options={"include_usage": True})) as r:
            assert r.headers.get_content_type() == "text/event-stream"
            for line in r:
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    done = True
                    break
                chunk = json.loads(raw)
                assert usage is None, "usage must be in the final event before DONE"
                for choice in chunk["choices"]:
                    delta = choice.get("delta", {})
                    assert not delta.get("reasoning") and not delta.get("reasoning_content"), delta
                    piece = delta.get("content") if chat else choice.get("text")
                    if piece:
                        stamps.append(time.monotonic() - started)
                        text.append(piece)
                usage = chunk.get("usage")
        assert done and usage and len(stamps) >= 2, (done, usage, len(stamps))
        check_usage(usage, 32)
        assert "<think>" not in "".join(text).lower()
        results.append(dict(path=path, text_events=len(stamps), first_text_s=stamps[0],
                            last_text_s=stamps[-1], usage=usage))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3-8b")
    print(json.dumps(check(parser.parse_args().model), indent=2))
