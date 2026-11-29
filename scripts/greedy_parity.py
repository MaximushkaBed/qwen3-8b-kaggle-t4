"""Compare greedy token IDs from two runs of the same target and tokenizer."""
import argparse
import json
from pathlib import Path

from check_api import check_usage, probe


PROMPTS = (
    "Complete the sequence of weekday names starting with Tuesday:",
    "Write a Python expression that reverses the tuple (2, 5, 8).",
    "A shelf holds nine blue cups and four white cups. How many cups does it hold?",
    "Переведи на английский одним предложением: Утром над озером стоял туман.",
    "List three reasons someone might paint a wooden fence.",
    "Return a JSON array containing the words violet, amber and teal.",
)


def capture():
    samples = []
    for index, prompt in enumerate(PROMPTS):
        for endpoint in ("completions", "chat/completions"):
            body = dict(model="qwen3-8b", temperature=0, max_tokens=64,
                        stream=False, return_token_ids=True, ignore_eos=index % 2 == 0)
            if endpoint == "completions":
                body["prompt"] = prompt
            else:
                body["messages"] = [{"role": "user", "content": prompt}]
                body["chat_template_kwargs"] = {"enable_thinking": False}
            with probe("/v1/" + endpoint, body) as response:
                reply = json.load(response)
            choice = reply["choices"][0]
            tokens = choice["token_ids"]
            if (not isinstance(tokens, list) or not 0 < len(tokens) <= body["max_tokens"]
                    or not all(type(t) is int for t in tokens)):
                raise ValueError(f"Invalid generated token IDs for {endpoint}: {tokens}")
            if body["ignore_eos"] and len(tokens) != body["max_tokens"]:
                raise ValueError(f"Truncated fixed-length response for {endpoint}")
            usage = {key: reply["usage"][key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
            check_usage(usage, len(tokens))
            samples.append(dict(endpoint=endpoint, request=body, usage=usage,
                                token_ids=tokens, finish=choice["finish_reason"]))
    return samples


def compare(reference, candidate):
    if not reference or len(reference) != len(candidate):
        raise ValueError("The two captures must contain the same nonempty probe set")
    mismatches = []
    for index, (ref, observed) in enumerate(zip(reference, candidate)):
        if (ref["endpoint"], ref["request"]) != (observed["endpoint"], observed["request"]):
            raise ValueError(f"Different requests at probe {index}")
        if ref != observed:
            first = next((i for i, pair in enumerate(zip(ref["token_ids"], observed["token_ids"]))
                          if pair[0] != pair[1]), None)
            if first is None and len(ref["token_ids"]) != len(observed["token_ids"]):
                first = min(len(ref["token_ids"]), len(observed["token_ids"]))
            mismatches.append(dict(probe=index, endpoint=ref["endpoint"], first_different_token=first))
    return mismatches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    samples = capture()
    args.out.write_text(json.dumps(samples, ensure_ascii=False, indent=2) + "\n")
    if args.reference:
        differences = compare(json.loads(args.reference.read_text()), samples)
        print(json.dumps(dict(probes=len(samples), mismatches=differences)))
        raise SystemExit(bool(differences))
