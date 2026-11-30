"""Measure native 30B attention and the organizer's unchanged 30B reference on one T4 pair."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from greedy_parity import compare
from launch import KIT, STATE, WORK, start, stop

HERE = Path(__file__).resolve().parent
MODEL = "qwen3-30b-a3b"


def evaluate(profile, origin):
    start(profile, origin)
    try:
        folder = Path(json.loads(STATE.read_text())["folder"])
        with (folder / "api-check.json").open("w") as stream:
            subprocess.run([sys.executable, HERE / "check_api.py", "--model", MODEL], check=True, stdout=stream)
        subprocess.run([sys.executable, "-u", HERE / "measure.py"], check=True)
        subprocess.run([sys.executable, HERE / "greedy_parity.py", "--model", MODEL, "--long-prompts",
                        "--out", folder / "greedy-tokens.json"], check=True)
        return folder
    finally:
        stop()


def main(origin):
    errors = {}
    folders = {}
    for profile in ("bonus-native", "bonus-baseline"):
        try:
            folders[profile] = evaluate(profile, origin if profile == "bonus-native" else time.monotonic())
        except (RuntimeError, TimeoutError, subprocess.CalledProcessError) as exc:
            errors[profile] = str(exc)
    report = {"errors": errors}
    if len(folders) == 2:
        candidate, base = folders["bonus-native"], folders["bonus-baseline"]
        read = lambda path: json.loads(path.read_text())
        comparison = compare(read(base / "greedy-tokens.json"), read(candidate / "greedy-tokens.json"))
        report["greedy"] = {"probes": len(read(base / "greedy-tokens.json")), "mismatches": comparison}
        if "t4_tensor_attention: first candidate launch" not in (candidate / "server.log").read_text(errors="replace"):
            errors["dispatch"] = "Missing native attention launch"
        code = [sys.executable, str(KIT / "score.py"), "--run", candidate / "run.json",
                "--quality", candidate / "quality.json", "--baseline", base / "run.json",
                "--baseline-quality", base / "quality.json"]
        paired = subprocess.check_output(code, text=True)
        (candidate / "score-same-session.txt").write_text(paired)
        print(paired, flush=True)
        report["quality"] = {p: read(d / "quality.json")["acc"] for p, d in folders.items()}
    try:
        proof = subprocess.check_output([sys.executable, HERE / "check_bonus_attention.py", "--device", "cuda"], text=True)
        report["device_check"] = json.loads(proof)
    except (subprocess.CalledProcessError, ValueError) as exc:
        errors["device_check"] = str(exc)
    (WORK / "bonus-study.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
    if errors:
        raise RuntimeError("See bonus-study.json for failed checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", required=True, type=float)
    main(parser.parse_args().origin)
