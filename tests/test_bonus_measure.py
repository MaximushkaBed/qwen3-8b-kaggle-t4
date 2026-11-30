import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import measure


class BonusMeasureTest(unittest.TestCase):
    def test_published_and_paired_use_their_own_bonus_baselines(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = root / "active.json"
            baseline = root / "reference"
            baseline.mkdir()
            metadata = {"profile": "bonus-native", "folder": str(root), "session": "test", "kit_sha256": {}}
            state.write_text(json.dumps(metadata))
            (baseline / "launch.json").write_text(json.dumps(dict(metadata, profile="bonus-baseline")))
            with patch.object(measure, "STATE", state), patch.object(measure, "sample"), \
                 patch.object(measure.subprocess, "run"), patch.object(measure.subprocess, "check_output", return_value=""), \
                 patch.object(measure, "run") as run:
                measure.measure(False, baseline, False)
            clients = [c.args[0] for c in run.call_args_list]
            for c in clients[:2]:
                self.assertEqual(c[c.index("--model") + 1], "qwen3-30b-a3b")
            self.assertEqual(clients[2][-2:], ["--baseline", "baseline_30b.json"])
            self.assertEqual(clients[3][-4:], ["--baseline", baseline / "run.json", "--baseline-quality", baseline / "quality.json"])
