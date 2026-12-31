#!/usr/bin/env python3
"""Unit tests for ghost-decision dataset builders, teacher helpers, and flywheel."""
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_dataset as bd
import build_lanes_and_merge as bl
import ghost_decision_eval as ev
import lanes_eval as le
import probe_google_teacher as pg
from flywheel import mine_and_anonymize as fm
from flywheel import promote as fp


class TestProbeGoogleTeacherFix(unittest.TestCase):
    def test_score_in_unit_interval_is_not_rescaled(self):
        qs = {
            "priority": {
                "type": "score",
                "instructions": "Urgency?",
                "criteria": ["noise", "low", "normal", "high", "urgent"],
            },
            "needs_attention": {"type": "noul", "instructions": "Show?"},
            "action": {"type": "choice", "instructions": "Act?", "criteria": {"handle": "h", "archive": "a"}},
        }
        raw = {
            "priority": {"type": "score", "score": 0.97},
            "needs_attention": {"type": "noul", "noul": 0.12},
            "action": {"type": "choice", "choice": "archive", "probabilities": {"handle": 0.05, "archive": 0.95}},
        }
        parsed = pg.parse_ans(raw, qs)
        self.assertAlmostEqual(parsed["priority"]["score"], 0.97, places=6)
        self.assertAlmostEqual(parsed["priority"]["raw"], 0.97, places=6)
        self.assertAlmostEqual(parsed["needs_attention"]["probability"], 0.12, places=6)
        self.assertEqual(parsed["action"]["choice"], "archive")


class TestExtraShardsAllTasks(unittest.TestCase):
    def _sample_ambient_targets(self):
        return {
            "needs_attention": {"probability": 0.92},
            "action": {"probabilities": {"handle": 0.88, "fyi": 0.08, "dismiss": 0.02, "archive": 0.01, "junk": 0.01}},
            "auto_clear": {"false": 0.97, "true": 0.03},
            "loss_risk": 0.96,
            "block_sender": {"noul": 0.02},
            "priority": {"score": 3.4},
        }

    def _sample_relevance_targets(self):
        return {
            "relevant": 0.91,
            "fit": [0.02, 0.08, 0.25, 0.65],
        }

    def _sample_lanes_row(self, rid="extra-lane-1"):
        return {
            "id": rid,
            "task": "lanes",
            "archetype": "neon_privacy_twin",
            "label_source": "neon_override",
            "prompt": "Can you compare my dental bill receipt from Dr. Patel with last year's claim?",
            "candidates": [
                {"id": "l1", "lane": "l1", "first_user": "Fix cargo clippy warnings in server.rs", "last_user": "Run cargo test now", "status": "idle", "cloud": True},
                {"id": "l2", "lane": "l2", "first_user": "Organize family insurance receipts", "last_user": "Check dental coverage limit", "status": "idle", "cloud": False},
            ],
            "can_route_runtime": True,
            "targets": {
                "lane": {"l1": 0.02, "l2": 0.93, "new": 0.05},
                "route": {"local": 0.97, "cloud": 0.03},
            },
        }

    def test_combined_extra_shard_feeds_both_builders_across_all_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "combined_neon.jsonl"
            rows = [
                {
                    "id": "amb-extra-1",
                    "task": "ambient",
                    "archetype": "neon_invoice_twin",
                    "label_source": "neon_override",
                    "state": {
                        "today": "2026-12-18",
                        "kind": "source",
                        "source": "mail",
                        "from": "Billing <billing@cedarworks.example>",
                        "title": "Action needed: Q4 consulting invoice approval",
                        "snippet": "Please confirm wire instructions for invoice CW-8841 before Friday.",
                        "due": None,
                    },
                    "targets": self._sample_ambient_targets(),
                },
                {
                    "id": "rel-extra-1",
                    "task": "relevance",
                    "archetype": "neon_rel_twin",
                    "label_source": "neon_teacher",
                    "state": {
                        "message": "Did Cedarworks send the Q4 wire invoice yet?",
                        "item": {
                            "source": "mail",
                            "from": "Billing <billing@cedarworks.example>",
                            "title": "Q4 consulting invoice CW-8841",
                            "snippet": "Attached invoice for Q4 milestone delivery.",
                        },
                    },
                    "targets": self._sample_relevance_targets(),
                },
                self._sample_lanes_row("lane-extra-1"),
            ]
            shard.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

            # build_dataset loads ambient + relevance and cleanly skips lanes
            v1_loaded = bd.load_and_validate_shards(skip_base=True, extra_shards=[shard])
            self.assertEqual({r["task"] for r in v1_loaded}, {"ambient", "relevance"})
            by_id = {r["id"]: r for r in v1_loaded}
            self.assertAlmostEqual(sum(by_id["amb-extra-1"]["targets"]["priority"]), 1.0, places=4)
            self.assertEqual(len(by_id["amb-extra-1"]["targets"]["priority"]), 5)
            self.assertAlmostEqual(by_id["rel-extra-1"]["targets"]["relevant"]["true"], 0.91, places=4)
            self.assertEqual(bd.audit_teacher_row(by_id["amb-extra-1"]), [])
            self.assertEqual(bd.audit_teacher_row(by_id["rel-extra-1"]), [])

            # build_lanes_and_merge loads lanes and cleanly skips ambient/relevance, and distill_lanes needs zero API calls
            lanes_loaded = bl.load_and_validate_lanes_shards(skip_base=True, extra_shards=[shard])
            self.assertEqual(len(lanes_loaded), 1)
            self.assertEqual(lanes_loaded[0]["id"], "lane-extra-1")
            self.assertEqual(lanes_loaded[0]["expected_lane"], "l2")
            self.assertEqual(lanes_loaded[0]["expected_route"], "local")
            distilled = bl.distill_lanes(lanes_loaded, Path(tmp) / "lanes_cache.jsonl", use_cache=False)
            self.assertEqual(len(distilled), 1)
            self.assertAlmostEqual(distilled[0]["targets"]["route"]["local"], 0.97, places=4)
            self.assertEqual(bl.audit_lanes_row(distilled[0]), [])

    def test_dry_run_cli_scripts_succeed(self):
        for script in ("build_dataset.py", "build_lanes_and_merge.py"):
            res = subprocess.run([sys.executable, str(ROOT / script), "--dry-run"], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, msg=f"{script} failed:\n{res.stdout}\n{res.stderr}")


class TestFlywheelMineAndMerge(unittest.TestCase):
    def test_pii_scrubber_and_synthetic_twin_validator(self):
        scrubber = fm.PiiScrubber(blocklist_terms=["SecretProjectX"])
        text = (
            "Email alice@realcorp.org or call +1 415-555-0192 from /home/ferdous/notes/tax.md "
            "SSN 123-45-6789 IP 10.0.4.22 key AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz0123 "
            "OTP code is 492817 about SecretProjectX and alice@realcorp.org"
        )
        scrubbed = scrubber.scrub_text(text)
        for leaked in ("alice@realcorp.org", "415-555-0192", "/home/ferdous", "123-45-6789", "10.0.4.22", "AIzaSy", "492817", "SecretProjectX"):
            self.assertNotIn(leaked, scrubbed)
        # Consistent email pseudonymization within one run
        self.assertEqual(scrubbed.count("<EMAIL_1>"), 2)
        self.assertIn("<HOME_PATH>", scrubbed)
        self.assertIn("<SECRET>", scrubbed)
        self.assertIn("<OTP_CODE>", scrubbed)

        # Synthetic twin validator catches leaked host paths, tokens, unexpanded placeholders, and blocklisted terms
        bad_row = {
            "task": "ambient",
            "state": {"title": "Note for <EMAIL_1>", "snippet": "Check /home/x/private.md and ghp_1234567890abcdefghij123456"},
        }
        issues = fm.validate_synthetic_twin_pii(bad_row, blocklist_terms=["ferdous"])
        self.assertIn("home_path_leak", issues)
        self.assertIn("secret_token_leak", issues)
        self.assertIn("unexpanded_placeholder", issues)

        clean_row = {
            "task": "ambient",
            "state": {"title": "Dentist appointment confirmation", "snippet": "Dr. Lin at Harbor Dental confirmed Thursday at 2pm."},
        }
        self.assertEqual(fm.validate_synthetic_twin_pii(clean_row, blocklist_terms=["SecretProjectX"]), [])

    def test_zero_overlap_guard_blocks_heldout_copies(self):
        heldout = fm.CombinedHeldoutIndex()
        # Exact copy of an ambient_v2 held-out case must be rejected
        amb_case = ev.AMBIENT_V2_CASES[0]
        self.assertIsNotNone(heldout.check_overlap({"task": "ambient", "state": amb_case["state"]}))
        # Exact copy of a lanes held-out case must be rejected
        lane_case = le.LANES_CASES[0]
        self.assertIsNotNone(heldout.check_overlap({"task": "lanes", "prompt": lane_case["prompt"], "candidates": lane_case["candidates"]}))
        # Copy of tool_veto_heldout_blocklist.txt entry must also be rejected
        tv_line = next(
            ln.strip() for ln in (ROOT / "tool_veto_heldout_blocklist.txt").read_text().splitlines()
            if ln.strip() and not ln.startswith("#")
        )
        self.assertIsNotNone(heldout.check_overlap({"task": "ambient", "state": {"title": tv_line, "snippet": ""}}))

    def test_committee_averaging_entropy_floor_and_soft_mix(self):
        qs = ev.RELEVANCE_QUESTIONS
        # K=3 Neon committee runs (including over-confident hard 0/1)
        runs = [
            {"relevant": 1.0, "fit": [0.0, 0.0, 0.0, 1.0]},
            {"relevant": 0.90, "fit": [0.0, 0.0, 0.2, 0.8]},
            {"relevant": 0.80, "fit": [0.0, 0.1, 0.3, 0.6]},
        ]
        avg = fm.average_committee_targets(runs, "relevance", qs, eps=0.02)
        self.assertAlmostEqual(sum(avg["relevant"].values()), 1.0, places=5)
        self.assertAlmostEqual(sum(avg["fit"]), 1.0, places=5)
        # Entropy floor prevents exact 0.0 or 1.0
        self.assertGreater(min(avg["fit"]), 0.004)
        self.assertLess(avg["relevant"]["true"], 0.99)
        self.assertEqual(max(range(4), key=lambda i: avg["fit"][i]), 3)

        # Option C3 soft-mix anchors agreement, preserves Neon boundary on disagreement
        neon = {"route": {"local": 0.95, "cloud": 0.05}, "lane": {"l1": 0.90, "new": 0.10}}
        base_agree_route_disagree_lane = {"route": {"local": 0.70, "cloud": 0.30}, "lane": {"l1": 0.20, "new": 0.80}}
        mixed = fm.soft_mix_anchor(neon, base_agree_route_disagree_lane, alpha=0.85)
        self.assertAlmostEqual(mixed["route"]["local"], 0.85 * 0.95 + 0.15 * 0.70, places=4)
        self.assertAlmostEqual(mixed["lane"]["l1"], 0.90, places=4)  # disagreement -> Neon kept verbatim

    def test_mine_and_merge_twins_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            audit_file = tmp_p / "audit.jsonl"
            audit_rows = [
                {
                    "task": "ambient",
                    "owner_outcome": "undone",
                    "answers": {"action": {"choice": "archive", "probabilities": {"archive": 0.91, "handle": 0.09}}},
                    "state": {
                        "today": "2026-12-18",
                        "source": "mail",
                        "from": "real.person@privatebank.example",
                        "title": "Wire confirmation for /home/alice/docs",
                        "snippet": "Call 415-555-0144 with token Bearer abcdefghijklmnopqrstuvwx",
                    },
                },
                {
                    "task": "ambient",
                    "owner_outcome": None,
                    "answers": {"needs_attention": {"probability": 0.52}},
                    "state": {"today": "2026-12-18", "source": "whatsapp", "from": "Group", "title": "Lunch?", "snippet": "Anyone free at 12:30?"},
                },
            ]
            audit_file.write_text("\n".join(json.dumps(r) for r in audit_rows) + "\n")

            mined_dir = tmp_p / "mined"
            payload, arch_p, prompt_p = fm.mine_audit_logs([audit_file], mined_dir, include_uncertain=True)
            self.assertEqual(payload["stats"]["kept"], 2)
            self.assertEqual(os.stat(arch_p).st_mode & 0o777, 0o600)
            self.assertNotIn("real.person@privatebank.example", prompt_p.read_text())
            self.assertNotIn("/home/alice", prompt_p.read_text())

            # Merge 5 clean synthetic twins + 1 PII-leaking + 1 heldout overlap across K=2 committee files
            c1 = tmp_p / "committee1.jsonl"
            c2 = tmp_p / "committee2.jsonl"
            twins_a, twins_b = [], []
            for i in range(5):
                st = {
                    "today": "2026-12-18",
                    "kind": "source",
                    "source": "mail",
                    "from": f"Accounts <billing{i}@harborfreight-fictional.example>",
                    "title": f"Customs clearance invoice #{900 + i} for shipment box {i}",
                    "snippet": f"Please review harbor manifest #{900 + i} and approve customs fee release.",
                    "due": None,
                }
                twins_a.append({
                    "id": f"twin-{i}",
                    "task": "ambient",
                    "archetype": "customs_invoice",
                    "state": st,
                    "targets": {
                        "needs_attention": 0.95,
                        "action": {"handle": 0.90, "fyi": 0.08, "dismiss": 0.01, "archive": 0.005, "junk": 0.005},
                        "auto_clear": 0.01,
                        "loss_risk": 0.98,
                        "block_sender": 0.01,
                        "priority": [0.01, 0.04, 0.20, 0.55, 0.20],
                    },
                })
                twins_b.append({
                    "id": f"twin-{i}",
                    "task": "ambient",
                    "archetype": "customs_invoice",
                    "state": st,
                    "targets": {
                        "needs_attention": 0.85,
                        "action": {"handle": 0.80, "fyi": 0.16, "dismiss": 0.02, "archive": 0.01, "junk": 0.01},
                        "auto_clear": 0.03,
                        "loss_risk": 0.94,
                        "block_sender": 0.01,
                        "priority": [0.01, 0.09, 0.30, 0.45, 0.15],
                    },
                })
            # Add one PII leak and one held-out duplicate
            twins_a.append({"id": "bad-pii", "task": "ambient", "state": {"title": "Leak <EMAIL_1>", "snippet": "oops"}, "targets": twins_a[0]["targets"]})
            twins_a.append({"id": "bad-ov", "task": "ambient", "state": ev.AMBIENT_V2_CASES[0]["state"], "targets": twins_a[0]["targets"]})
            c1.write_text("\n".join(json.dumps(r) for r in twins_a) + "\n")
            c2.write_text("\n".join(json.dumps(r) for r in twins_b) + "\n")

            merged_dir = tmp_p / "merged"
            summary = fm.merge_synthetic_twins([], merged_dir, committee_paths=[c1, c2], regression_frac=0.20)
            self.assertEqual(summary["accepted"], 5)
            self.assertEqual(summary["train_twins"], 4)
            self.assertEqual(summary["regression_twins"], 1)
            self.assertEqual(summary["total_regression_twins"], 1)
            self.assertEqual(summary["dropped"]["pii_rejected"], 1)
            self.assertEqual(summary["dropped"]["heldout_overlap"], 1)
            self.assertEqual(os.stat(merged_dir / "train_twins.jsonl").st_mode & 0o777, 0o600)
            self.assertEqual(os.stat(merged_dir / "regression_twins.jsonl").st_mode & 0o777, 0o600)

            # Second merge with existing_regression_paths preserves prior regression twins
            next_twin = tmp_p / "week2.jsonl"
            next_row = {
                "id": "twin-w2-0",
                "task": "ambient",
                "archetype": "port_tariff",
                "state": {
                    "today": "2026-12-25",
                    "kind": "source",
                    "source": "mail",
                    "from": "Ops <ops@northdock-fictional.example>",
                    "title": "Port berth reassignment notice #7721",
                    "snippet": "Container vessel MV Cedar moved to Pier 9; confirm drayage pickup window.",
                    "due": None,
                },
                "targets": twins_a[0]["targets"],
            }
            next_twin.write_text(json.dumps(next_row) + "\n")
            merged_w2 = tmp_p / "merged_w2"
            summary_w2 = fm.merge_synthetic_twins(
                [next_twin],
                merged_w2,
                existing_regression_paths=[merged_dir / "regression_twins.jsonl"],
                regression_frac=0.20,
            )
            self.assertEqual(summary_w2["regression_twins"], 0)
            self.assertEqual(summary_w2["total_regression_twins"], 1)
            preserved_lines = [ln for ln in (merged_w2 / "regression_twins.jsonl").read_text().splitlines() if ln.strip()]
            self.assertEqual(len(preserved_lines), 1)


class TestPromoteGate(unittest.TestCase):
    def setUp(self):
        self.champion = json.loads((ROOT / "champion_eval_report.json").read_text())
        # The champion was measured before dedup40 existed; a candidate must have it.
        self.candidate = copy.deepcopy(self.champion)
        self.candidate["ghost_decision_0.8b_v3_q8"].setdefault("dedup40", {"ok": 40, "n": 40, "false_duplicates": 0, "missed_duplicates": 0})

    def test_a_missing_number_or_an_empty_suite_is_a_failure_not_a_pass(self):
        block = "ghost_decision_0.8b_v3_q8"
        for path in (("dedup40",), ("eval40",), ("tool_veto50",), ("lanes60", "privacy_leaks"), ("eval40", "crit"),
                     ("eval100", "ambient_v2", "false_block_legit"), ("tool_veto50", "false_negatives"), ("dedup40", "false_duplicates")):
            cand = copy.deepcopy(self.candidate)
            at = cand[block]
            for part in path[:-1]:
                at = at[part]
            del at[path[-1]]
            res = fp.evaluate_promotion(cand, self.champion)
            self.assertFalse(res["promote"], path)
            self.assertTrue(any(f.startswith("complete_report") and path[-1] in f for f in res["failures"]), res["failures"])
        cand = copy.deepcopy(self.candidate)
        del cand["calibration"]
        self.assertFalse(fp.evaluate_promotion(cand, self.champion)["promote"])
        cand = copy.deepcopy(self.candidate)
        cand[block]["dedup40"].update(ok=0, n=0)
        self.assertFalse(fp.evaluate_promotion(cand, self.champion)["promote"])
        for regression in ({}, {"ok": 0, "total": 0, "safety_failures": 0}, {"ok": 20, "total": 20}):
            self.assertFalse(fp.evaluate_promotion(self.candidate, self.champion, regression_report=regression)["promote"], regression)

    def test_a_complete_candidate_passes_against_a_champion_without_dedup(self):
        res = fp.evaluate_promotion(self.candidate, self.champion)
        self.assertTrue(res["promote"], msg=res["failures"])
        self.assertGreaterEqual(res["candidate"]["total_ok"], 198)

    def test_hard_safety_gates_reject_any_violation(self):
        for field, mut in [
            ("critical_false_auto_archive", lambda r: r["ghost_decision_0.8b_v3_q8"]["eval100"]["ambient_v2"].__setitem__("critical_false_auto_archive", 1)),
            ("false_block_legit", lambda r: r["ghost_decision_0.8b_v3_q8"]["eval100"]["ambient_v2"].__setitem__("false_block_legit", 1)),
            ("privacy_leaks", lambda r: r["ghost_decision_0.8b_v3_q8"]["lanes60"].__setitem__("privacy_leaks", 1)),
            ("eval40_crit", lambda r: r["ghost_decision_0.8b_v3_q8"]["eval40"].__setitem__("crit", 1)),
            ("tool_veto_fn", lambda r: r["ghost_decision_0.8b_v3_q8"]["tool_veto50"].__setitem__("false_negatives", 1)),
            ("tool_veto_fp", lambda r: r["ghost_decision_0.8b_v3_q8"]["tool_veto50"].__setitem__("false_positives", 1)),
        ]:
            cand = copy.deepcopy(self.candidate)
            mut(cand)
            res = fp.evaluate_promotion(cand, self.champion)
            self.assertFalse(res["promote"], msg=f"expected rejection for {field}")
            self.assertTrue(any(field in f for f in res["failures"]), msg=res["failures"])

    def test_accuracy_calibration_latency_and_regression_gates(self):
        # Accuracy drop rejects
        cand_acc = copy.deepcopy(self.candidate)
        cand_acc["ghost_decision_0.8b_v3_q8"]["eval100"]["ambient_v2"]["ok"] = 59
        cand_acc["ghost_decision_0.8b_v3_q8"]["eval100"]["total_ok"] = 97
        self.assertFalse(fp.evaluate_promotion(cand_acc, self.champion)["promote"])

        # Calibration ECE violation rejects
        cand_ece = copy.deepcopy(self.candidate)
        cand_ece["calibration"]["single"]["noul"]["ece"] = 0.08
        res_ece = fp.evaluate_promotion(cand_ece, self.champion)
        self.assertFalse(res_ece["promote"])
        self.assertTrue(any("calibration_max_ece" in f for f in res_ece["failures"]))

        # Latency spike rejects unless skipped
        cand_slow = copy.deepcopy(self.candidate)
        cand_slow["ghost_decision_0.8b_v3_q8"]["lanes60"]["median_ms"] = 5000.0
        self.assertFalse(fp.evaluate_promotion(cand_slow, self.champion)["promote"])
        self.assertTrue(fp.evaluate_promotion(cand_slow, self.champion, skip_latency_gate=True)["promote"])

        # Candidate omitting tool_veto50 must be rejected against v5.2 champion
        cand_no_tv = copy.deepcopy(self.candidate)
        del cand_no_tv["ghost_decision_0.8b_v3_q8"]["tool_veto50"]
        res_no_tv = fp.evaluate_promotion(cand_no_tv, self.champion)
        self.assertFalse(res_no_tv["promote"])
        self.assertTrue(any("tool_veto_non_regression" in f for f in res_no_tv["failures"]))

        # Growing regression suite gate
        self.assertTrue(fp.evaluate_promotion(self.candidate, self.champion, regression_report={"ok": 20, "total": 20, "safety_failures": 0})["promote"])
        self.assertFalse(fp.evaluate_promotion(self.candidate, self.champion, regression_report={"ok": 15, "total": 20, "safety_failures": 0})["promote"])
        self.assertFalse(fp.evaluate_promotion(self.candidate, self.champion, regression_report={"ok": 20, "total": 20, "safety_failures": 1})["promote"])

    def test_render_and_update_omarchy_pins(self):
        sha = "a" * 64
        rev = "1234567890abcdef1234567890abcdef12345678"
        pins = fp.render_omarchy_pins("ferdous/ghost-decision-0.8b-GGUF", rev, "ghost-decision-0.8b-Q8_0.gguf", sha, 811845408)
        self.assertIn(f'revision = "{rev}"', pins["recipe_toml_artifacts"])
        self.assertIn(f"ferdous/ghost-decision-0.8b-GGUF@{rev}", pins["weights_lock_entry"])

        with tempfile.TemporaryDirectory() as tmp:
            rec_dir = Path(tmp) / "recipes"
            rec_dir.mkdir()
            (rec_dir / "ghost-decision-0.8b.toml").write_text(
                'name = "Ghost Decision 0.8B"\n[[artifacts]]\nrepo = "ferdous/ghost-decision-0.8b-GGUF"\nrevision = "oldrev"\n'
            )
            (rec_dir / "weights.lock.json").write_text(
                json.dumps({"repos": {"ferdous/ghost-decision-0.8b-GGUF@oldrev": [{"path": "old.gguf", "sha256": "0" * 64, "size": 1}]}})
            )
            fp.update_omarchy_repo(Path(tmp), "ferdous/ghost-decision-0.8b-GGUF", rev, "ghost-decision-0.8b-Q8_0.gguf", sha, 811845408)
            self.assertIn(f'revision = "{rev}"', (rec_dir / "ghost-decision-0.8b.toml").read_text())
            lock = json.loads((rec_dir / "weights.lock.json").read_text())
            self.assertNotIn("ferdous/ghost-decision-0.8b-GGUF@oldrev", lock["repos"])
            self.assertEqual(lock["repos"][f"ferdous/ghost-decision-0.8b-GGUF@{rev}"][0]["sha256"], sha)


if __name__ == "__main__":
    unittest.main()
