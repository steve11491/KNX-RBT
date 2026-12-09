"""Guard against unreviewed data, stale approvals and cross-split voice leakage."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import workflow as w


class WorkflowTests(unittest.TestCase):
    def test_confirmation_is_required(self):
        with tempfile.TemporaryDirectory(dir=w.RUNTIME) as folder:
            with patch.object(w, "STATE", Path(folder) / "state.json"):
                with self.assertRaises(ValueError):
                    w.decide("not_used", "approved", False)
                self.assertFalse(w.STATE.exists())

    def test_stale_hash_is_not_an_approval(self):
        item = {"id": "fixture", "sha256": "new"}
        self.assertEqual(w.current_decision(item, {"decisions": {"fixture": {"status": "approved", "sha256": "old"}}}), {})

    def test_parent_rejection_removes_all_descendants(self):
        items = w.candidates()
        train_pos = next(r for r in items if r["kind"] == "positive" and r["split_group"] == "qwen_profile_om01")
        dev_pos = next(r for r in items if r["kind"] == "positive" and r["split_group"] == "qwen_profile_om05")
        train_neg = next(r for r in items if r["kind"] == "negative" and r["split_group"] == "qwen_profile_om01")
        fixture = {"schema_version": 1, "decisions": {r["id"]: {"sha256": r["sha256"], "status": "approved", "reviewer": "automated_test_fixture_only"} for r in [train_pos, dev_pos, train_neg]}}
        with tempfile.TemporaryDirectory(dir=w.RUNTIME) as folder:
            temporary = Path(folder)
            with patch.object(w, "STATE", temporary / "state.json"), patch.object(w, "CURATED", temporary / "export"), patch.object(w,"RUNTIME",temporary):
                w.atomic_json(w.STATE, fixture)
                report = w.export_reviewed()
                expected = {"baseline_clean": 2, "stage_24db": 29, "stage_18db": 53, "stage_12db": 77}
                for stage, size in expected.items():
                    rows = w.read_jsonl(w.CURATED / (stage + ".jsonl"))
                    self.assertEqual(len(rows), size)
                    self.assertAlmostEqual(sum(r["sampling_weight"] for r in rows), 1.0)
                    self.assertAlmostEqual(sum(r["sampling_weight"] for r in rows if r["label"] == "non_wake"), 2/3)
                self.assertEqual(report["synthetic_dev_examples"], 76)
                self.assertEqual(report["train_dev_group_overlap"], 0)
                self.assertFalse(report["training_started"])
                fixture["decisions"][train_pos["id"]]["status"] = "rejected"
                w.atomic_json(w.STATE, fixture)
                w.export_reviewed()
                for stage in expected:
                    rows = w.read_jsonl(w.CURATED / (stage + ".jsonl"))
                    self.assertEqual(len(rows), 1)
                    self.assertEqual(rows[0]["label"], "non_wake")


if __name__ == "__main__":
    unittest.main()
