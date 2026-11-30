"""Replay a suffix-copy/EAGLE3 first-proposal policy on authored, fixed prefixes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

from draft_probe_cases import PASSAGES

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"


def propose(history, minimum, maximum=8, count=1):
    """Next token after the longest earlier suffix match, choosing the most recent tie."""
    n = len(history)
    for width in range(min(maximum, n - 1), minimum - 1, -1):
        suffix = history[-width:]
        for i in range(n - width - 1, -1, -1):
            if history[i:i + width] == suffix:
                return history[i + width:i + width + count]
    return []


def replay(prefix, actual, target, draft, minimum):
    assert len(actual) == len(target) == len(draft)
    history = list(prefix)
    counts = Counter(positions=0, matches=0, lookup_used=0, lookup_correct=0,
                     rescued=0, lost=0, hybrid_correct=0)
    for observed, correct, eagle in zip(actual, target, draft):
        proposed = propose(history, minimum)
        token = proposed[0] if proposed else None
        counts["positions"] += 1
        counts["matches"] += eagle == correct
        counts["lookup_used"] += token is not None
        counts["lookup_correct"] += token == correct
        counts["rescued"] += token == correct and eagle != correct
        counts["lost"] += token is not None and token != correct and eagle == correct
        counts["hybrid_correct"] += (eagle if token is None else token) == correct
        history.append(observed)
    assert counts["hybrid_correct"] == counts["matches"] + counts["rescued"] - counts["lost"]
    return counts


def long_generation(samples, minimum):
    # Four original long-document probes already generated greedily by the plain target.
    counts = Counter(positions=0, opportunities=0, correct_first=0, correct_two=0, correct_three=0)
    for sample in samples:
        history = list(sample["prompt_token_ids"])
        target = sample["token_ids"]
        for position, observed in enumerate(target):
            candidates = propose(history, minimum, count=3)
            counts["positions"] += 1
            counts["opportunities"] += bool(candidates)
            for depth, name in enumerate(("correct_first", "correct_two", "correct_three"), 1):
                counts[name] += len(candidates) >= depth and candidates[:depth] == target[position:position + depth]
            history.append(observed)
    return counts


def evaluate(tokenizer_path):
    pinned = json.loads((ROOT / "scripts/fp16-files.json").read_text())["files"]["tokenizer.json"]
    assert hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() == pinned["sha256"]
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    historical = json.loads((EXP / "greedy-prefix-map.json").read_text())["probes"]
    archived = json.loads((EXP / "compact-draft-v1.json").read_text())["records"]
    extra = json.loads((EXP / "native-clean-v1/fp16-tp-tensor-attention/greedy-tokens.json").read_text())[len(historical):]
    totals = {}
    long_counts = {}
    for minimum in (2, 3, 4, 6, 8):
        split_totals = {}
        for row in archived:
            index, split = row["index"], row["split"]
            if split == "historical":
                prefix = historical[index]["prompt_ids"]
                actual = row["target"]
            else:
                prompt, passage = PASSAGES[index]
                prefix, actual = (tokenizer.encode(text, add_special_tokens=False).ids for text in (prompt, passage))
            counts = replay(prefix, actual, row["target"], row["proposals"]["32000x12288"], minimum)
            split_totals.setdefault(split, Counter()).update(counts)
        totals[minimum] = split_totals
        long_counts[minimum] = long_generation(extra, minimum)
    return dict(maximum_suffix=8, results=totals, long_greedy_lookup=long_counts,
                method="First proposal at each archived prefix. Copy the token following the longest previous suffix match; otherwise use the original EAGLE3 proposal. The independent set consists of teacher-forced passages with the plain model's argmax at each prefix.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = evaluate(args.tokenizer)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    for width, splits in result["results"].items():
        print(width, {s: (r["lookup_used"], r["rescued"], r["lost"], r["hybrid_correct"]) for s, r in splits.items()})
