"""Start a server in its own process group, persist its configuration, and wait for readiness."""
import argparse
import hashlib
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


def copy_kit():
    matches = [p.parent for p in Path("/kaggle/input").rglob("serve_baseline.sh")
               if (p.parent / "contest.json").is_file()]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one attached contest kit, found {matches}")
    shutil.copytree(matches[0], KIT, dirs_exist_ok=True)


def terminate(pid):
    try:
        os.killpg(pid, signal.SIGTERM)
        for _ in range(30):
            time.sleep(1)
            os.killpg(pid, 0)
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def stop():
    state = json.loads(STATE.read_text())
    terminate(state["pid"])
    STATE.unlink()


def start(profile, origin):
    if STATE.exists():
        raise RuntimeError("An experiment is already active. Use launch.py --stop first.")
    for port in (8000, 8100, 8101):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(f"Port {port} is already in use")
    copy_kit()
    folder = WORK / "results" / f"{time.strftime('%Y%m%d-%H%M%S')}-{profile}"
    folder.mkdir(parents=True)
    env = dict(os.environ, PROFILE=profile, KIT=str(KIT))
    with (folder / "server.log").open("w") as log:
        proc = subprocess.Popen(["bash", str(ROOT / "scripts/serve.sh")], env=env,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    state = {"profile": profile, "folder": str(folder), "pid": proc.pid,
             "commit": subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip(),
             "session": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
             "kit_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in KIT.iterdir() if p.is_file()}}
    STATE.write_text(json.dumps(state))
    def record():
        (folder / "launch.json").write_text(json.dumps(state, indent=2))
    record()
    try:
        while time.monotonic() - origin < 900:
            if proc.poll() is not None:
                raise RuntimeError(f"Supervisor exited with {proc.returncode}")
            try:
                with urlopen("http://127.0.0.1:8000/health", timeout=2) as response:
                    if response.status == 200:
                        state["ready_seconds"] = time.monotonic() - origin
                        record()
                        print(f"Ready in {state['ready_seconds']:.1f}s. Results: {folder}", flush=True)
                        return
            except OSError:
                pass
            time.sleep(2)
        raise TimeoutError("Readiness deadline of 900 seconds expired")
    except BaseException:
        print((folder / "server.log").read_text(errors="replace")[-16000:], flush=True)
        stop()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", nargs="?", default="awq-replicas")
    parser.add_argument("--stop", action="store_true")
    parser.add_argument("--origin", type=float, default=time.monotonic(), help="monotonic time at first notebook cell")
    args = parser.parse_args()
    if args.stop:
        stop()
    else:
        start(args.profile, args.origin)
