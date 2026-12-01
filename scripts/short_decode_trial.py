"""Compare GPTQ8 speculative decoding with and without batched short-query native attention."""
import json
import os
import re
import subprocess
from pathlib import Path
import sys
import time

from greedy_parity import compare
from launch import STATE, WORK, start, stop
from paired import evaluate, run

HERE = Path(__file__).resolve().parent


def check_padded_replay():
    import torch
    from bench_decode_attention import capture, expected, inputs
    from bench_t4_tensor_attention import dispatch, testing

    # Use a fixed capture with room for 32 verify rows. Replay with different
    # query counts in the middle and empty requests at the end of the batch.
    case = inputs(8, 4, 257, "cuda")
    out = case["out"]
    args = testing.stock_kwargs(case, out)

    def unexpected(*args, **kwargs):
        raise RuntimeError("Short-query dispatch fell back to stock")

    os.environ["QWEN_T4_SHORT_DECODE"] = "1"
    wrapped = dispatch.make_wrapper(unexpected)
    graph = capture(lambda: wrapped(**args))
    reports = []
    for lengths in ([4]*8, [1, 4, 0, 3, 2, 1, 0, 0]):
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)
        case["cu_seqlens_q"].copy_(torch.tensor(offsets, device="cuda", dtype=torch.int32))
        # Move both live histories and page mappings while preserving valid KV slots.
        case["seqused_k"].sub_(1)
        case["block_table"][:, :2] = case["block_table"][:, [1, 0]]
        out.fill_(float("nan"))
        graph.replay()
        valid = offsets[-1]
        ref = expected(case)[:valid]
        torch.testing.assert_close(out[:valid].float(), ref, rtol=0.01, atol=0.004)
        assert torch.isnan(out[valid:]).all()
        reports.append(dict(lengths=lengths, valid_rows=valid,
                            max_abs=(out[:valid].float()-ref).abs().max().item()))
    return reports


def plain_probe(profile):
    start(profile, time.monotonic())
    try:
        folder = Path(json.loads(STATE.read_text())["folder"])
        run("greedy_parity.py", "--long-prompts", "--out", folder/"greedy-tokens.json",
            "--optional-traces", "--save-prefix-trace", folder/"target-prefix-logprobs.json")
        return folder
    finally:
        stop()


def main():
    baseline = evaluate("baseline")
    result = subprocess.check_output([sys.executable, HERE/"short_decode_trial.py", "--check-padding"], text=True)
    proof = json.loads(result.strip().splitlines()[-1])
    report = {"padded_replay": proof, "profiles": {}}
    output = WORK / "short-decode-study.json"
    output.write_text(json.dumps(report, indent=2))
    for extra in ("", "-short-decode"):
        plain = plain_probe("gptq8-tp"+extra+"-tensor-attention")
        profile = "gptq8-tp-eagle3"+extra+"-tensor-attention"
        candidate = evaluate(profile, baseline, capture_tokens=True, long_probes=True)
        read = lambda p: json.loads(p.read_text())
        trace = plain/"target-prefix-logprobs.json"
        diffs = compare(read(plain/"greedy-tokens.json"), read(candidate/"greedy-tokens.json"),
                        read(trace) if trace.is_file() else None)
        launches = [l for l in (candidate/"server.log").read_text(errors="replace").splitlines()
                    if "t4_short_decode: first native launch" in l]
        report["profiles"][profile] = dict(mismatches=diffs, short_launches=launches)
        output.write_text(json.dumps(report, indent=2))
        print(profile, report["profiles"][profile], flush=True)
        pids = {m.group(1) for line in launches if (m := re.search(r"first native launch pid=(\d+)", line))}
        if extra and len(pids) < 2:
            raise RuntimeError("Native short-query launches missing from the TP workers")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-padding"]:
        print(json.dumps(check_padded_replay()))
    else:
        main()
