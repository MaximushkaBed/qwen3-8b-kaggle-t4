"""Locate the first difference and look up CPU logits only for a matching historical prefix."""
import argparse
import json
from pathlib import Path

from greedy_parity import compare

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL = ROOT / "experiments/eagle-v1/fp16-tp-matched/greedy-tokens.json"


def inspect(reference, candidate, historical, cpu_map):
    differences = compare(reference, candidate)
    for difference in differences:
        i, step = difference["probe"], difference["first_different_token"]
        if step is None or None in difference["generated_ids"]:
            continue
        ref, obs = reference[i], candidate[i]
        if i >= len(historical) or i >= len(cpu_map["probes"]):
            continue
        old, trace = historical[i], cpu_map["probes"][i]
        path = [s["token"] for s in trace["steps"]]
        if (trace["probe"] != i or trace["endpoint"] != old["endpoint"]
                or path != old["token_ids"]):
            raise ValueError(f"CPU map does not correspond to historical capture at probe {i}")
        if (step >= len(path) or old["request"] != ref["request"]
                or old["endpoint"] != ref["endpoint"] or path[:step] != ref["token_ids"][:step]):
            continue
        if any(s["usage"]["prompt_tokens"] != len(trace["prompt_ids"]) or
               s.get("prompt_token_ids", trace["prompt_ids"]) != trace["prompt_ids"] for s in (ref, obs)):
            continue
        row = trace["steps"][step]
        scores = dict(zip(row["top_ids"], row["top_logits"], strict=True))
        scores[row["token"]] = row["reference_logit"]
        ids = difference["generated_ids"]
        values = [scores.get(t) for t in ids]
        difference["cpu_replay"] = dict(
            prompt_ids="captured" if all("prompt_token_ids" in s for s in (ref, obs)) else "reconstructed",
            top_ids=row["top_ids"][:2], logits=values,
            absolute_gap=abs(values[0] - values[1]) if None not in values else None)
    return dict(probes=len(reference), mismatches=differences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("cpu_map", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(*(json.loads(path.read_text()) for path in
                               (args.reference, args.candidate, HISTORICAL, args.cpu_map))), indent=2))
