import errno
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from scripts import launch


class LaunchTest(unittest.TestCase):
    def test_missing_driver_fails_before_copying_kit(self):
        with TemporaryDirectory() as path, patch.object(launch, "STATE", Path(path) / "active"), \
                patch.object(launch.subprocess, "run", side_effect=FileNotFoundError), \
                patch.object(launch, "copy_kit") as copy:
            with self.assertRaisesRegex(RuntimeError, "nvidia-smi not found"):
                launch.start("baseline", time.monotonic())
            copy.assert_not_called()

    def test_requires_exactly_two_t4_cards(self):
        for names, allowed in [(["Tesla T4", "Tesla T4"], True), (["Tesla T4"], False),
                               (["NVIDIA L4", "Tesla T4"], False), (["Tesla T4", "Tesla T4", "Tesla T4"], False)]:
            with self.subTest(names=names), patch.object(launch.subprocess, "run",
                    return_value=subprocess.CompletedProcess([], 0, "\n".join(names), "")):
                if allowed:
                    launch.check_gpus()
                else:
                    with self.assertRaisesRegex(RuntimeError, "Expected two"):
                        launch.check_gpus()

    def test_failed_server_leaves_log_and_no_active_entry(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            (root / "scripts/serve.sh").write_text("echo backend-initialization-failed; exit 13\n")
            work = root / "working"
            kit = root / "kit"
            state = root / "active.json"
            kit.mkdir()
            with patch.multiple(launch, ROOT=root, WORK=work, KIT=kit, STATE=state), \
                    patch.object(launch, "check_gpus"), patch.object(launch, "copy_kit"), \
                    patch.object(launch.socket.socket, "connect_ex", return_value=errno.ECONNREFUSED), \
                    patch.object(launch, "urlopen", side_effect=ConnectionRefusedError), \
                    patch.object(launch.subprocess, "check_output", return_value="revision"):
                with self.assertRaisesRegex(RuntimeError, "exit code 13"):
                    launch.start("trial", time.monotonic())
            self.assertFalse(state.exists())
            folder, = (work / "results").iterdir()
            self.assertIn("exit code 13", json.loads((folder / "launch.json").read_text())["failure"])
            self.assertIn("backend-initialization-failed", (folder / "server.log").read_text())
