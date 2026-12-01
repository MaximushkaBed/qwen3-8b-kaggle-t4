"""Compare greedy token IDs from two runs of the same target and tokenizer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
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


def long_prompts():
    # Distinct prefixes exercise the real prefill path after the measured workload.
    return (
        "The workshop register lists " + " ".join(
            f"drawer {i} holding {2 * i + 3} brass rings;" for i in range(1, 40))
        + " How many brass rings are in drawer 17?",
        "During a wildlife survey, " + " ".join(
            f"site {i} recorded {3 * i + 1} herons on Friday." for i in range(1, 90))
        + " How many herons were recorded at site 23?",
    )


def capture_one(index, prompt, endpoint, model):
    body = dict(model=model, temperature=0, max_tokens=64,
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
    if index >= len(PROMPTS) and usage["prompt_tokens"] < 65:
        raise ValueError("Long attention probe did not reach the 65-token threshold")
    prompt_ids = (reply if endpoint == "chat/completions" else choice)["prompt_token_ids"]
    if (not isinstance(prompt_ids, list) or len(prompt_ids) != usage["prompt_tokens"]
            or not all(type(t) is int for t in prompt_ids)):
        raise ValueError(f"Invalid input token IDs for {endpoint}")
    return dict(endpoint=endpoint, request=body, usage=usage, prompt_token_ids=prompt_ids,
                token_ids=tokens, finish=choice["finish_reason"])


def capture(include_long=False, model="qwen3-8b", clients=1):
    if clients < 1:
        raise ValueError("clients must be positive")
    prompts = PROMPTS + (long_prompts() if include_long else ())
    cases = [(index, prompt, endpoint, model) for index, prompt in enumerate(prompts)
             for endpoint in ("completions", "chat/completions")]
    if clients == 1:
        return [capture_one(*case) for case in cases]
    with ThreadPoolExecutor(max_workers=min(clients, len(cases))) as pool:
        futures = [pool.submit(capture_one, *case) for case in cases]
        return [future.result() for future in futures]


def completion_trace(samples):
    """Request the top two target alternatives at each greedy completion step."""
    rows = []
    for sample in samples:
        if sample["endpoint"] != "completions":
            continue
        request = dict(sample["request"], logprobs=2, return_tokens_as_token_ids=True)
        with probe("/v1/completions", request) as response:
            choice = json.load(response)["choices"][0]
        tokens = choice["token_ids"]
        scores = choice["logprobs"]["top_logprobs"]
        if not tokens or len(tokens) != len(scores):
            raise ValueError("Incomplete token probabilities from the completions endpoint")
        rows.append(dict(prompt=request["prompt"], token_ids=tokens, top_logprobs=scores,
                         same_as_uninstrumented=tokens == sample["token_ids"]))
    return rows


def target_prefix_trace(samples):
    """Score the recorded path in a plain-target prefill, including rendered chats."""
    traces = []
    for index, sample in enumerate(samples):
        prompt_ids = sample["prompt_token_ids"]
        tokens = sample["token_ids"]
        fixed = prompt_ids + tokens
        request = dict(model=sample["request"]["model"], prompt=fixed, max_tokens=1,
                       temperature=0, prompt_logprobs=8, return_token_ids=True,
                       add_special_tokens=False, stream=False)
        with probe("/v1/completions", request) as response:
            choice = json.load(response)["choices"][0]
        scores = choice["prompt_logprobs"]
        if choice["prompt_token_ids"] != fixed or len(scores) != len(fixed):
            raise ValueError(f"Target replay changed the input at probe {index}")
        rows = []
        for step, row in enumerate(scores[len(prompt_ids):]):
            if not row or str(tokens[step]) not in row:
                raise ValueError(f"Incomplete target replay at probe {index}, step {step}")
            values = {key: item["logprob"] for key, item in row.items()}
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError(f"Nonfinite target replay at probe {index}, step {step}")
            rows.append(values)
        traces.append(dict(endpoint=sample["endpoint"], prompt_token_ids=prompt_ids,
                           token_ids=tokens, step_logprobs=rows))
    return traces


def save_trace(path, collect, samples, optional):
    try:
        data = collect(samples)
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        if not optional:
            raise
        error = dict(trace=path.name, error=type(exc).__name__, detail=str(exc))
        path.with_suffix(".error.json").write_text(json.dumps(error) + "\n")
        print("Optional greedy trace unavailable: " + json.dumps(error), flush=True)
        return
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")
    path.with_suffix(".error.json").unlink(missing_ok=True)


def first_difference(left, right):
    for i, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return i
    return min(len(left), len(right)) if len(left) != len(right) else None


def compare(reference, candidate, traces=None):
    if not reference or len(reference) != len(candidate):
        raise ValueError("The two captures must contain the same nonempty probe set")
    if traces is not None and len(traces) != len(reference):
        raise ValueError("Incomplete target prefix trace")
    mismatches = []
    for index, (ref, observed) in enumerate(zip(reference, candidate)):
        if (ref["endpoint"], ref["request"]) != (observed["endpoint"], observed["request"]):
            raise ValueError(f"Different requests at probe {index}")
        a, b = ref["token_ids"], observed["token_ids"]
        first = first_difference(a, b)
        details = {}
        for field in ("finish", "usage"):
            if ref[field] != observed[field]:
                details[field] = [ref[field], observed[field]]
        same_input = ("prompt_token_ids" in ref and "prompt_token_ids" in observed
                      and ref["prompt_token_ids"] == observed["prompt_token_ids"])
        if "prompt_token_ids" in ref and "prompt_token_ids" in observed and not same_input:
            details["first_different_input"] = first_difference(ref["prompt_token_ids"], observed["prompt_token_ids"])
        if first is not None:
            left = a[first] if first < len(a) else None
            right = b[first] if first < len(b) else None
            details["generated_ids"] = [left, right]
            if traces is not None and same_input and left is not None and right is not None:
                trace = traces[index]
                if (trace["endpoint"] != ref["endpoint"] or trace["token_ids"] != a
                        or trace["prompt_token_ids"] != ref["prompt_token_ids"]):
                    raise ValueError(f"Wrong target prefix trace at probe {index}")
                row = trace["step_logprobs"][first]
                details["plain_prefill_logprobs"] = [row.get(str(left)), row.get(str(right))]
        if details:
            mismatches.append(dict(probe=index, endpoint=ref["endpoint"],
                                   first_different_token=first, **details))
    return mismatches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3-8b")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--completion-trace", type=Path, help="Capture top alternatives in a second pass")
    parser.add_argument("--save-prefix-trace", type=Path, help="Replay fixed IDs on the plain target after measurement")
    parser.add_argument("--reference-prefix-trace", type=Path, help="Plain target prefill probabilities")
    parser.add_argument("--optional-traces", action="store_true",
                        help="Record trace collection errors separately from the strict token comparison")
    parser.add_argument("--report-only", action="store_true", help="Record cross-kernel differences without failing on them")
    parser.add_argument("--long-prompts", action="store_true", help="Add original documents to both API probes")
    parser.add_argument("--clients", type=int, default=1, help="Maximum concurrent probe requests")
    args = parser.parse_args()
    samples = capture(args.long_prompts, args.model, args.clients)
    args.out.write_text(json.dumps(samples, ensure_ascii=False, indent=2) + "\n")
    differences = []
    if args.reference:
        traces = json.loads(args.reference_prefix_trace.read_text()) if args.reference_prefix_trace else None
        differences = compare(json.loads(args.reference.read_text()), samples, traces)
        print(json.dumps(dict(probes=len(samples), mismatches=differences)), flush=True)
    if args.save_prefix_trace:
        save_trace(args.save_prefix_trace, target_prefix_trace, samples, args.optional_traces)
    if args.completion_trace:
        save_trace(args.completion_trace, completion_trace, samples, args.optional_traces)
    raise SystemExit(bool(differences) and not args.report_only)
