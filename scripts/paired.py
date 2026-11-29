"""Measure candidates against the organizers' baseline on one allocated T4 pair."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from launch import STATE, start, stop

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
    for profile in args.profiles:
        try:
            print(f"Starting {profile} after baseline {reference.name}", flush=True)
            evaluate(profile, reference)
        except (RuntimeError, TimeoutError, subprocess.CalledProcessError) as exc:
            print(f"{profile}: {exc}", flush=True)
            failures.append(profile)
    if failures:
        raise SystemExit(f"Failed profiles: {', '.join(failures)}")
