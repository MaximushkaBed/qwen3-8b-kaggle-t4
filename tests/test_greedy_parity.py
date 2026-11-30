import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import greedy_parity as gp


def fixture():
    return dict(endpoint="chat/completions", request={"model": "qwen3-8b"},
                prompt_token_ids=[11, 12], token_ids=[30, 31], finish="length",
                usage={"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4})


class GreedyTraceTest(unittest.TestCase):
    def test_fixed_chat_path_and_first_divergence(self):
        ref = fixture()
        def mock_probe(path, body):
            self.assertEqual(path, "/v1/completions")
            self.assertEqual(body["prompt"], [11, 12, 30, 31])
            self.assertFalse(body["add_special_tokens"])
            rows = [None, {}, {"30": {"logprob": -.2}},
                    {"31": {"logprob": -.71}, "50": {"logprob": -.72}}]
            return io.StringIO(json.dumps({"choices": [dict(prompt_token_ids=body["prompt"], prompt_logprobs=rows)]}))
        with patch.object(gp, "probe", side_effect=mock_probe):
            traces = gp.target_prefix_trace([ref])
        diff, = gp.compare([ref], [dict(ref, token_ids=[30, 50])], traces)
        self.assertEqual(diff["first_different_token"], 1)
        self.assertEqual(diff["generated_ids"], [31, 50])
        self.assertEqual(diff["plain_prefill_logprobs"], [-.71, -.72])
        new = dict(ref, token_ids=[30, 50], prompt_token_ids=[13, 12])
        diff, = gp.compare([ref], [new], traces)
        self.assertEqual(diff["first_different_input"], 0)
        self.assertNotIn("plain_prefill_logprobs", diff)

    def test_legacy_and_length_only_and_metadata(self):
        ref = fixture()
        legacy = ref.copy()
        del legacy["prompt_token_ids"]
        self.assertEqual(gp.compare([legacy], [ref]), [])
        diff, = gp.compare([legacy], [dict(ref, token_ids=[30])])
        self.assertEqual(diff["generated_ids"], [31, None])
        diff, = gp.compare([legacy], [dict(ref, finish="stop")])
        self.assertIsNone(diff["first_different_token"])
        self.assertEqual(diff["finish"], ["length", "stop"])


class OfflineReplayTest(unittest.TestCase):
    def test_cpu_replay_requires_the_same_prefix(self):
        from inspect_greedy_capture import inspect

        old = fixture()
        trace = dict(probes=[dict(probe=0, endpoint=old["endpoint"], prompt_ids=[11, 12],
                                 steps=[dict(token=t, top_ids=[t, 50], top_logits=[3., 2.9],
                                             reference_logit=3.) for t in old["token_ids"]])])
        obs = dict(old, token_ids=[30, 50])
        row, = inspect([old], [obs], [old], trace)["mismatches"]
        self.assertAlmostEqual(row["cpu_replay"]["absolute_gap"], 0.1)
        ref = dict(old, token_ids=[37, 31])
        obs = dict(old, token_ids=[37, 50])
        row, = inspect([ref], [obs], [old], trace)["mismatches"]
        self.assertNotIn("cpu_replay", row)
        row, = inspect([old], [dict(old, token_ids=[30, 50], prompt_token_ids=[17, 18])], [old], trace)["mismatches"]
        self.assertNotIn("cpu_replay", row)


def test_optional_trace_error_preserves_capture_and_default_is_strict(tmp_path):
    import pytest

    def unsupported(_):
        raise ValueError("Incomplete target replay at probe 1")

    dest = tmp_path / "target-prefix-logprobs.json"
    gp.save_trace(dest, unsupported, [], optional=True)
    assert not dest.exists()
    assert json.loads(dest.with_suffix(".error.json").read_text())["error"] == "ValueError"
    with pytest.raises(ValueError, match="Incomplete target"):
        gp.save_trace(dest, unsupported, [], optional=False)
    gp.save_trace(dest, lambda _: [], [], optional=True)
    assert json.loads(dest.read_text()) == []
    assert not dest.with_suffix(".error.json").exists()
