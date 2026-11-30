"""Measure candidates against the organizers' baseline on one allocated T4 pair."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from launch import KIT, STATE, start, stop

HERE = Path(__file__).resolve().parent
TRIAL_ERRORS = (RuntimeError, TimeoutError, subprocess.CalledProcessError)


def run(script, *args):
    subprocess.run([sys.executable, HERE / script, *args], check=True)


def evaluate(profile, baseline=None, capture_tokens=False, token_reference=None, trace=False, long_probes=False):
    start(profile, time.monotonic())
    try:
        folder = Path(json.loads(STATE.read_text())["folder"])
        log_start = (folder / "server.log").stat().st_size
        if profile == "awq-single":
            # Preflight for AWQ before paying for a full dual-replica run.
            with (folder / "api.json").open("w") as f:
                subprocess.run([sys.executable, HERE / "check_api.py"], stdout=f, check=True)
            run("measure.py", "--quality-only")
        elif baseline is None:
            run("measure.py")
        else:
            run("measure.py", "--baseline", baseline)
        launch_marker = {
            "embedshared": "Sharing target input embedding with draft:",
            "embedexact": "Verified exact draft input embedding:",
            "embed4": "Packed draft input embedding: bits=4",
            "embed8": "Packed draft input embedding: bits=8",
            "tensor-attention": "t4_tensor_attention: first candidate launch",
            "prefill-tile": "SM75 prefill tile: first tuned 2D launch",
        }
        for suffix, marker in launch_marker.items():
            if ("-" + suffix + "-") in ("-" + profile + "-") and marker not in (folder / "server.log").read_text(errors="replace"):
                raise RuntimeError(f"{profile}: missing activation marker {marker!r} in server.log")
        if profile.endswith("tensor-attention"):
            snapshots = {}
            with (folder / "server.log").open("rb") as log:
                log.seek(log_start)
                for line in log:
                    if b"t4_long_dispatch {" in line:
                        row = json.JSONDecoder().raw_decode("{" + line.split(b"t4_long_dispatch {", 1)[1].decode())[0]
                        snapshots.setdefault(row["pid"], []).append(row)
            (folder / "attention-dispatch.json").write_text(json.dumps(snapshots, indent=2))
            if not any(len(rows) > 1 and rows[-1]["outcomes"].get("candidate", 0)
                       > rows[0]["outcomes"].get("candidate", 0) for rows in snapshots.values()):
                raise RuntimeError("No increase in native long-prefill calls observed during quality and load")
        if capture_tokens:
            args = ["--out", folder / "greedy-tokens.json"]
            if profile in ("fp16-tp-tensor-attention", "fp16-tp-prefill-tile", "gptq8-tp-tensor-attention"):
                # Cross-kernel rounding is measured separately from draft verification.
                args.append("--report-only")
            if long_probes:
                args.append("--long-prompts")
            if trace:
                args.extend(["--optional-traces", "--completion-trace", folder / "completion-trace.json"])
                if token_reference is None or profile in ("fp16-tp-tensor-attention", "gptq8-tp-tensor-attention"):
                    args.extend(["--save-prefix-trace", folder / "target-prefix-logprobs.json"])
            if token_reference:
                prefix_trace = token_reference.with_name("target-prefix-logprobs.json")
                if prefix_trace.is_file() and not prefix_trace.with_suffix(".error.json").exists():
                    args.extend(["--reference-prefix-trace", prefix_trace])
                args.extend(["--reference", token_reference])
            check = subprocess.run([sys.executable, HERE / "greedy_parity.py", *args],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            (folder / "greedy-check.log").write_text(check.stdout)
            if check.stdout:
                print(f"{profile} greedy check: {check.stdout.rstrip()}", flush=True)
            check.check_returncode()
        return folder
    finally:
        stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", nargs="*", default=["tp-batch", "awq-single", "awq-replicas"],
                        help="Each full trial uses the same hardware and reference")
    parser.add_argument("--trace-completions", action="store_true",
                        help="Capture top token alternatives after each matched greedy check")
    args = parser.parse_args()
    controls = {
        "awq-replicas-eagle3": "awq-replicas",
        "gptq8-replicas-eagle3": "gptq8-replicas",
        "gptq8-tp-tensor-attention": "gptq8-tp",
        "gptq8-tp-eagle3-tensor-attention": "gptq8-tp-tensor-attention",
        "w8a8-replicas-eagle3": "w8a8-replicas",
        "mlp-awq-tp-eagle3": "mlp-awq-tp",
        "mlp-awq-replicas-eagle3": "mlp-awq-replicas",
        "fp16-tp-dflash": "fp16-tp-matched",
        "fp16-tp-eagle3-feedback": "fp16-tp-matched",
        "fp16-tp-eagle3": "fp16-tp-matched",
        "fp16-tp-eagle3-cache-window": "fp16-tp-matched",
        "fp16-tp-eagle3-kv8": "fp16-tp-kv8",
        "fp16-tp-tensor-attention": "fp16-tp-matched",
        "fp16-tp-prefill-tile": "fp16-tp-matched",
        "fp16-tp-eagle3-tensor-attention": "fp16-tp-tensor-attention",
        "fp16-tp-eagle3-k2-tensor-attention": "fp16-tp-tensor-attention",
        "fp16-tp-eagle3-k5-tensor-attention": "fp16-tp-tensor-attention",
        "fp16-tp-eagle3-prefill-graphs": "fp16-tp-prefill-graphs",
        "fp16-tp-eagle3-prefill-tile": "fp16-tp-prefill-tile",
        "fp16-tp-eagle3-qk-rope": "fp16-tp-qk-rope",
        "fp16-tp-eagle3-sharded-sampling": "fp16-tp-sharded-sampling",
        "fp16-tp-eagle3-host-embeddings": "fp16-tp-host-embeddings",
        "fp16-tp-eagle3-local-argmax": "fp16-tp-matched",
        "fp16-tp-eagle3-embedshared-tensor-attention": "fp16-tp-tensor-attention",
        "fp16-tp-eagle3-embedexact-tensor-attention": "fp16-tp-tensor-attention",
        "fp16-tp-eagle3-embedshared": "fp16-tp-matched",
        "fp16-tp-eagle3-embedexact": "fp16-tp-matched",
        "fp16-tp-eagle3-embed4": "fp16-tp-matched",
        "fp16-tp-eagle3-embed8": "fp16-tp-matched",
        "fp16-tp-eagle3-k5": "fp16-tp-matched",
        "fp16-tp-eagle3-short-jobs": "fp16-tp-short-jobs",
        "fp16-tp-eagle3-dynamic": "fp16-tp-matched",
        "fp16-tp-eagle3-batch1024": "fp16-tp-batch1024",
    }
    long_probes = any(p.endswith(("tensor-attention", "prefill-tile")) for p in args.profiles)
    required_controls = {controls[p] for p in args.profiles if p in controls}
    for index, profile in enumerate(args.profiles):
        if profile in controls and controls[profile] not in args.profiles[:index]:
            parser.error(f"Place {controls[profile]} before {profile} for a matched greedy check")
    failures = []
    try:
        reference = evaluate("baseline")
    except TRIAL_ERRORS as exc:
        reference = None
        failures.append("baseline")
        print(f"Baseline failed: {exc}. Continuing with the published reference.", flush=True)
    single_failed = False
    token_files = {}
    for profile in args.profiles:
        if profile.startswith("awq-") and profile != "awq-single" and single_failed:
            print("Skipping replicas because the single-worker preflight failed", flush=True)
            continue
        try:
            print(f"Starting {profile} against {reference.name if reference else 'published baseline'}", flush=True)
            control = controls.get(profile)
            if control and control not in token_files:
                raise RuntimeError(f"The matched {control} target did not save its greedy tokens")
            capture_tokens = profile in required_controls or control is not None
            folder = evaluate(profile, reference, capture_tokens, token_files.get(control), args.trace_completions, long_probes)
            if profile in required_controls:
                token_files[profile] = folder / "greedy-tokens.json"
            if profile == "awq-single":
                margin = json.loads((KIT / "contest.json").read_text())["quality_margin"]
                if reference:
                    baseline_acc = json.loads((reference / "quality.json").read_text())["acc"]
                else:
                    baseline_acc = json.loads((KIT / "baseline.json").read_text())["quality_acc"]
                acc = json.loads((folder / "quality.json").read_text())["acc"]
                if acc < baseline_acc - margin:
                    raise RuntimeError(f"Single-worker accuracy {acc:.3%}, baseline {baseline_acc:.3%}, "
                                       f"allowed drop {margin:.1%}")
        except TRIAL_ERRORS as exc:
            print(f"{profile}: {exc}", flush=True)
            failures.append(profile)
            if profile == "awq-single":
                single_failed = True
    if failures:
        raise SystemExit(f"Failed profiles: {', '.join(failures)}")
