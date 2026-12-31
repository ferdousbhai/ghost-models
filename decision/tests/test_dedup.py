#!/usr/bin/env python3
"""Unit tests for the `dedup` 40-case eval suite, shard author, dataset builder, and promotion gate."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

DECISION_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DECISION_ROOT))

import author_dedup_shard as add
import build_dataset as bd
import dedup_eval as dd
from flywheel import promote as fp


class TestDedupPipeline(unittest.TestCase):
    def test_40_case_suite_balanced_unique_and_zero_pii(self):
        self.assertEqual(len(dd.DEDUP_CASES), 40)
        ids = [c["id"] for c in dd.DEDUP_CASES]
        self.assertEqual(len(ids), len(set(ids)))
        dups = sum(1 for c in dd.DEDUP_CASES if c["expect_same"])
        dist = sum(1 for c in dd.DEDUP_CASES if not c["expect_same"])
        self.assertEqual(dups, 20)
        self.assertEqual(dist, 20)
        for c in dd.DEDUP_CASES:
            blob = json.dumps(c["state"], ensure_ascii=False)
            self.assertNotIn("/home/", blob)
            self.assertNotIn("/Users/", blob)
            self.assertIsNone(add.REAL_DOMAIN_RE.search(blob), f"non-example domain in {c['id']}")

    def test_author_validator_blocks_heldout_and_real_domains(self):
        idx = add.build_heldout_index()
        heldout_copy = {
            "id": "dup_1",
            "task": "dedup",
            "archetype": "dup_true_bilingual_same_event",
            "expect_same": True,
            "state": copy.deepcopy(dd.DEDUP_CASES[4]["state"]),
        }
        err = add.validate_row(heldout_copy, True, "dup_true_bilingual_same_event", idx)
        self.assertIsNotNone(err)
        self.assertTrue(err.startswith("heldout_overlap:"))

        real_domain_row = {
            "id": "bad_dom",
            "task": "dedup",
            "archetype": "dup_false_diff_ref_or_period",
            "expect_same": False,
            "state": {
                "today": "2026-08-12",
                "itemA": {
                    "kind": "source",
                    "source": "gmail",
                    "from": "Billing <billing@realcompany.com>",
                    "title": "Invoice #101 past due",
                    "snippet": "Settle $50 by Friday.",
                    "due": None,
                },
                "itemB": {
                    "kind": "source",
                    "source": "gmail",
                    "from": "Billing <billing@realcompany.com>",
                    "title": "Invoice #102 past due",
                    "snippet": "Settle $90 by Friday.",
                    "due": None,
                },
            },
        }
        self.assertEqual(
            add.validate_row(real_domain_row, False, "dup_false_diff_ref_or_period", idx),
            "non_example_email_domain",
        )

    def test_build_dataset_accepts_dedup_shard_and_audits(self):
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td)
            row = {
                "id": "dd_test_001",
                "task": "dedup",
                "archetype": "dup_true_reminder_mirror",
                "expect_same": True,
                "state": {
                    "today": "2026-08-12",
                    "itemA": {
                        "kind": "reminder",
                        "source": "Admin",
                        "from": "",
                        "title": "Renew municipal business license #BL-4421",
                        "snippet": "Upload fire safety cert",
                        "due": "2026-08-12",
                    },
                    "itemB": {
                        "kind": "inbox",
                        "source": "reminders",
                        "from": "Admin",
                        "title": "Renew municipal business license #BL-4421 · due 09:00",
                        "snippet": "",
                        "due": None,
                    },
                },
            }
            (sdir / "shard_dedup.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            rows = bd.load_and_validate_shards(shards_dir=sdir)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["task"], "dedup")
            rows[0]["targets"] = {
                "same_item": {"false": 0.02, "true": 0.98},
                "distinct_risk": {"false": 0.97, "true": 0.03},
            }
            self.assertEqual(bd.audit_teacher_row(rows[0]), [])
            rows[0]["targets"] = {
                "same_item": {"false": 0.80, "true": 0.20},
                "distinct_risk": {"false": 0.15, "true": 0.85},
            }
            self.assertTrue(bd.audit_teacher_row(rows[0]))

    def test_promote_rejects_false_duplicates_and_enforces_core_non_regression(self):
        champ = json.loads((DECISION_ROOT / "champion_eval_report.json").read_text(encoding="utf-8"))
        cand = copy.deepcopy(champ)
        cand["ghost_decision_0.8b_v3_q8"]["dedup40"] = {
            "ok": 39,
            "n": 40,
            "false_duplicates": 0,
            "missed_duplicates": 1,
        }
        res_ok = fp.evaluate_promotion(cand, champ, skip_latency_gate=True)
        self.assertTrue(res_ok["promote"], res_ok["failures"])

        cand_bad = copy.deepcopy(cand)
        cand_bad["ghost_decision_0.8b_v3_q8"]["dedup40"]["false_duplicates"] = 1
        res_bad = fp.evaluate_promotion(cand_bad, champ, skip_latency_gate=True)
        self.assertFalse(res_bad["promote"])
        self.assertTrue(any("zero_dedup_false_duplicates" in f for f in res_bad["failures"]))

        # Adding dedup40 must NOT mask a core-suite regression (e.g., eval40 dropping by 2).
        cand_reg = copy.deepcopy(cand)
        cand_reg["ghost_decision_0.8b_v3_q8"]["eval40"]["ok"] -= 2
        res_reg = fp.evaluate_promotion(cand_reg, champ, skip_latency_gate=True)
        self.assertFalse(res_reg["promote"])
        self.assertTrue(any("total_non_regression" in f for f in res_reg["failures"]))


if __name__ == "__main__":
    unittest.main()
