import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare


class PrepareTest(unittest.TestCase):
    def test_install_overlaps_verification_then_downloads_missing_draft(self):
        verification_started = Event()
        installed = Event()

        def verify(name, revision):
            verification_started.set()
            self.assertTrue(installed.wait(3))
            return ("/mounted/target" if name == "target" else None), ["config.json"]

        def install(_):
            self.assertTrue(verification_started.wait(3))
            installed.set()

        with patch.object(prepare, "find_mirror", side_effect=verify), \
                patch.object(prepare, "install_runtime", side_effect=install), \
                patch.object(prepare, "download", return_value="/cached/draft") as fetch:
            paths = prepare.prepare(None, "target", "rev", "eagle3")
        self.assertEqual(paths, ["/mounted/target", "/cached/draft"])
        fetch.assert_called_once_with("RedHatAI/Qwen3-8B-speculator.eagle3",
                                      "08610ffa01dd9f16731fe8f627b85905b6aa51c4", ["config.json"])

    def test_mixed_target_precedes_mounted_draft(self):
        with patch.object(prepare, "find_mirror", return_value=("/eagle", [])), \
                patch.object(prepare, "install_runtime"), \
                patch.object(prepare, "resolve_attention_awq", return_value="/mixed"):
            self.assertEqual(prepare.prepare(None, "", "", "eagle3"), ["/mixed", "/eagle"])

    def test_install_failure_prevents_download(self):
        with patch.object(prepare, "find_mirror", return_value=(None, [])), \
                patch.object(prepare, "install_runtime", side_effect=RuntimeError("pip failed")), \
                patch.object(prepare, "download") as fetch:
            with self.assertRaisesRegex(RuntimeError, "pip failed"):
                prepare.prepare(None, "target", "rev", "")
            fetch.assert_not_called()

    def test_incompatible_verified_wheels_fall_back_to_public_index(self):
        with TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            manifest.write_bytes(b"{}")
            digest = prepare.hashlib.sha256(manifest.read_bytes()).hexdigest()
            with patch.object(prepare, "WHEEL_MANIFEST_SHA256", digest), \
                    patch.object(prepare.subprocess, "run",
                                 return_value=subprocess.CompletedProcess([], 1)) as run:
                prepare.install_runtime(manifest)
            local, public = run.call_args_list
            self.assertIn("--no-index", local.args[0])
            self.assertNotIn("--no-index", public.args[0])
            self.assertTrue(public.kwargs["check"])
