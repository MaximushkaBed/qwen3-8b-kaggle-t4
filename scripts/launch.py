"""Start a server in its own process group, persist its configuration, and wait for readiness."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("CONTEST_WORK", "/kaggle/working"))
KIT = WORK / "contest-kit"
STATE = Path("/tmp/qwen3-contest-active.json")
DEADLINE_S = 900


def check_gpus():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=60)
    except FileNotFoundError:
        raise RuntimeError("nvidia-smi not found: no NVIDIA driver is visible. "
                           "Select the 'GPU T4 x2' accelerator.") from None
    except subprocess.TimeoutExpired:
        raise RuntimeError("nvidia-smi did not answer within 60 s; the GPU driver is unresponsive") from None
    if out.returncode:
        raise RuntimeError(f"nvidia-smi failed with exit code {out.returncode}: "
                           f"{(out.stderr or out.stdout).strip()}")
    names = [name.strip() for name in out.stdout.splitlines() if name.strip()]
    if len(names) != 2 or not all(name.split()[-1] == "T4" for name in names):
        raise RuntimeError(f"Expected two NVIDIA T4 GPUs, found {names or 'none'}. "
                           "Select the 'GPU T4 x2' accelerator.")


def copy_kit():
    matches = [p.parent for p in Path("/kaggle/input").rglob("serve_baseline.sh")
               if (p.parent / "contest.json").is_file()]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one attached contest kit (serve_baseline.sh with contest.json) "
                           f"under /kaggle/input, found {[str(m) for m in matches]}")
    shutil.copytree(matches[0], KIT, dirs_exist_ok=True)


def group_alive(pgid):
    # killpg(pgid, 0) also succeeds for zombies, including the supervisor this process
    # has not reaped yet, which turned every in-process stop into a 30-second wait.
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            state, _, group = stat.read_text().rsplit(")", 1)[1].split()[:3]
        except (OSError, IndexError, ValueError):
            continue
        if state != "Z" and int(group) == pgid:
            return True
    return False


def terminate(pid):
    for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            return
        for _ in range(wait):
            time.sleep(1)
            if not group_alive(pid):
                return
    print(f"Warning: process group {pid} survived SIGKILL; GPU memory may still be held", flush=True)


def stop():
    state = json.loads(STATE.read_text())
    terminate(state["pid"])
    STATE.unlink()


def start(profile, origin):
    if STATE.exists():
        raise RuntimeError("An experiment is already active. Use launch.py --stop first.")
    check_gpus()
    for port in (8000, 8100, 8101):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(f"Port {port} is already in use; stop the server listening on it first")
    copy_kit()
    # Collect metadata before starting a process that could outlive the launcher.
    commit = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    session = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    kit_sha256 = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in KIT.iterdir() if p.is_file()}
    folder = WORK / "results" / f"{time.strftime('%Y%m%d-%H%M%S')}-{profile}"
    folder.mkdir(parents=True)
    log_path = folder / "server.log"
    env = dict(os.environ, PROFILE=profile, KIT=str(KIT))
    with log_path.open("w") as log:
        proc = subprocess.Popen(["bash", str(ROOT / "scripts/serve.sh")], env=env,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    # The clean-start contest limit applies to the submission. Allow the
    # unchanged reference script extra time for its larger FP16 download.
    deadline = 1800 if profile in ("baseline", "bonus-baseline") else DEADLINE_S
    state = {"profile": profile, "folder": str(folder), "pid": proc.pid, "startup_budget_s": deadline,
             "commit": commit, "session": session, "kit_sha256": kit_sha256}
    def record():
        (folder / "launch.json").write_text(json.dumps(state, indent=2))
    try:
        STATE.write_text(json.dumps(state))
        record()
        while time.monotonic() - origin < deadline:
            if proc.poll() is not None:
                code = proc.returncode
                how = f"signal {-code} ({signal.strsignal(-code)})" if code < 0 else f"exit code {code}"
                raise RuntimeError(f"Server for {profile!r} stopped with {how} before becoming ready; "
                                   f"see {log_path}")
            try:
                with urlopen("http://127.0.0.1:8000/health", timeout=2) as response:
                    if response.status == 200:
                        state["ready_seconds"] = time.monotonic() - origin
                        record()
                        print(f"Ready in {state['ready_seconds']:.1f}s. Results: {folder}", flush=True)
                        return
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(2)
        raise TimeoutError(f"{profile!r} was not ready within the {deadline}-second budget; see {log_path}")
    except BaseException as exc:
        terminate(proc.pid)
        STATE.unlink(missing_ok=True)
        state["failure"] = f"{type(exc).__name__}: {exc}"
        record()
        print(log_path.read_text(errors="replace")[-16000:], flush=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", nargs="?", default="fp16-tp-eagle3")
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--origin", type=float, default=time.monotonic(), help="monotonic time at first notebook cell")
    args = parser.parse_args()
    if args.stop:
        if STATE.exists():
            stop()
        else:
            print("No active experiment to stop", flush=True)
    else:
        start(args.profile, args.origin)
