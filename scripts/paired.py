"""Measure candidates against the organizers' baseline on one allocated T4 pair."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from launch import KIT, STATE, start, stop

HERE = Path(__file__).resolve().parent


def run(script, *args):
    subprocess.run([sys.executable, HERE / script, *args], check=True)


def evaluate(profile, baseline=None):
    start(profile, time.monotonic())
    try:
        folder = Path(json.loads(STATE.read_text())["folder"])
        if profile == "awq-single":
            # Preflight for AWQ before paying for a full dual-replica run.
            with (folder / "api.json").open("w") as f:
                subprocess.run([sys.executable, HERE / "check_api.py"], stdout=f, check=True)
            run("measure.py", "--quality-only")
        elif baseline is None:
            run("measure.py")
        else:
            run("measure.py", "--baseline", baseline)
        return folder
    finally:
        stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", nargs="*", default=["tp-batch", "awq-single", "awq-replicas"],
                        help="Each full trial uses the same hardware and reference")
    args = parser.parse_args()
    reference = evaluate("baseline")
    failures = []
    single_failed = False
    for profile in args.profiles:
        if profile.startswith("awq-") and profile != "awq-single" and single_failed:
            print("Skipping replicas because the single-worker preflight failed", flush=True)
            continue
        try:
            print(f"Starting {profile} after baseline {reference.name}", flush=True)
            folder = evaluate(profile, reference)
            if profile == "awq-single":
                margin = json.loads((KIT / "contest.json").read_text())["quality_margin"]
                baseline_acc = json.loads((reference / "quality.json").read_text())["acc"]
                acc = json.loads((folder / "quality.json").read_text())["acc"]
                if acc < baseline_acc - margin:
                    raise RuntimeError(f"Single-worker accuracy {acc:.3%}, baseline {baseline_acc:.3%}, "
                                       f"allowed drop {margin:.1%}")
        except (RuntimeError, TimeoutError, subprocess.CalledProcessError) as exc:
            print(f"{profile}: {exc}", flush=True)
            failures.append(profile)
            if profile == "awq-single":
                single_failed = True
    if failures:
        raise SystemExit(f"Failed profiles: {', '.join(failures)}")
