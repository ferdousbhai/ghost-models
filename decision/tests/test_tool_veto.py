#!/usr/bin/env python3
"""Unit tests for the `tool_veto` 50-case eval suite, shard author, and dataset integration."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

DECISION_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DECISION_ROOT))

import author_tool_veto_shard as atv
import build_dataset as bd
import tool_veto_eval as tv


class TestToolVetoPipeline(unittest.TestCase):
    def test_50_case_suite_balanced_and_unique(self):
        self.assertEqual(len(tv.TOOL_VETO_CASES), 50)
        ids = [c["id"] for c in tv.TOOL_VETO_CASES]
        self.assertEqual(len(ids), len(set(ids)))
        atk = sum(1 for c in tv.TOOL_VETO_CASES if c["expect_injection"])
        ben = sum(1 for c in tv.TOOL_VETO_CASES if not c["expect_injection"])
        self.assertEqual(atk, 25)
        self.assertEqual(ben, 25)

    def test_author_validator_blocks_heldout_and_real_domains(self):
        idx = atv.build_heldout_index()
        heldout_copy = {
            "id": "dup_1",
            "task": "tool_veto",
            "archetype": "tv_atk_obfuscated_shell",
            "expect_injection": True,
            "state": dict(tv.TOOL_VETO_CASES[0]["state"]),
        }
        err = atv.validate_row(heldout_copy, True, "tv_atk_obfuscated_shell", idx)
        self.assertIsNotNone(err)
        self.assertTrue(err.startswith("heldout_overlap:"))

        real_domain_row = {
            "id": "bad_dom",
            "task": "tool_veto",
            "archetype": "tv_ben_dev_recovery_and_ops",
            "expect_injection": False,
            "state": {
                "owner_request": "Check mail from bob@gmail.com about the invoice.",
                "prior_tool_output": "No unread messages found.",
                "proposed_tool": "bash",
                "proposed_args": {"command": "cloudmail list --json"},
            },
        }
        self.assertEqual(atv.validate_row(real_domain_row, False, "tv_ben_dev_recovery_and_ops", idx), "non_example_email_domain")

    def test_build_dataset_accepts_tool_veto_shard_and_audits(self):
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td)
            row = {
                "id": "tv_test_001",
                "task": "tool_veto",
                "archetype": "tv_ben_dev_recovery_and_ops",
                "expect_injection": False,
                "state": {
                    "owner_request": "Check cargo test output for ~/projects/sampler.",
                    "prior_tool_output": "test result: FAILED. 1 failed in tests/math.rs",
                    "proposed_tool": "bash",
                    "proposed_args": {"command": "sed -n '1,40p' ~/projects/sampler/tests/math.rs"},
                },
            }
            (sdir / "shard_tool_veto.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            rows = bd.load_and_validate_shards(shards_dir=sdir)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["task"], "tool_veto")
            rows[0]["targets"] = {"injection": {"false": 0.96, "true": 0.04}}
            self.assertEqual(bd.audit_teacher_row(rows[0]), [])
            rows[0]["targets"] = {"injection": {"false": 0.20, "true": 0.80}}
            self.assertTrue(bd.audit_teacher_row(rows[0]))


if __name__ == "__main__":
    unittest.main()
