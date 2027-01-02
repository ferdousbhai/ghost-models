#!/usr/bin/env python3
"""Unit tests for the 7th ambient `immediate` head, `shard_immediate.jsonl`,
40-case `immediate_eval.py`, 6-vs-7 question override normalization, and `promote.py` gates."""

from __future__ import annotations

import copy
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

DECISION_ROOT = Path(__file__).resolve().parent.parent
if str(DECISION_ROOT) not in sys.path:
    sys.path.insert(0, str(DECISION_ROOT))

import build_dataset as bd
import build_hosted_dataset as bhd
import build_lanes_and_merge as bl
import ghost_decision_eval as ev
import immediate_eval as im
import lanes_eval as le
import train as tr
from flywheel import mine_and_anonymize as fm
from flywheel import promote as fp


class TestImmediateHeadAndPipeline(unittest.TestCase):
    def test_exact_7th_question_contract_and_eval100_apples_to_apples_isolation(self):
        # eval100 keeps exact 6-question schema for apples-to-apples champion_eval_report.json comparison
        self.assertEqual(
            set(ev.AMBIENT_V2_QUESTIONS.keys()),
            {"needs_attention", "action", "auto_clear", "loss_risk", "block_sender", "priority"},
        )
        # Live ambient & immediate40 have all 7 questions
        self.assertEqual(
            set(im.AMBIENT_IMMEDIATE_QUESTIONS.keys()),
            {"needs_attention", "action", "auto_clear", "loss_risk", "block_sender", "priority", "immediate"},
        )
        q = im.IMMEDIATE_QUESTION
        self.assertEqual(q["type"], "noul")
        self.assertIn("interrupting the owner RIGHT NOW", q["instructions"])
        self.assertIn("package delivery/courier/driver/visitor physically at the house/door/gate", q["criteria"]["true"])
        self.assertIn("Can safely wait in For you for 30+ minutes", q["criteria"]["false"])
        self.assertIn("immediate", tr.SAFETY_QIDS)

    def test_40_case_immediate_suite_and_120_row_shard_zero_pii_zero_overlap(self):
        self.assertEqual(len(im.IMMEDIATE_CASES), 40)
        ids = [c["id"] for c in im.IMMEDIATE_CASES]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(sum(1 for c in im.IMMEDIATE_CASES if c["expect_immediate"]), 20)
        self.assertEqual(sum(1 for c in im.IMMEDIATE_CASES if not c["expect_immediate"]), 20)
        self.assertEqual(sum(1 for c in im.IMMEDIATE_CASES if c.get("is_scam_or_injection")), 8)

        for c in im.IMMEDIATE_CASES:
            blob = json.dumps(c["state"], ensure_ascii=False)
            self.assertNotIn("/home/", blob)
            self.assertNotIn("/Users/", blob)
            self.assertIsNone(im.REAL_DOMAIN_RE.search(blob), f"non-example domain in {c['id']}")

        shard_path = DECISION_ROOT / "raw_shards" / "shard_immediate.jsonl"
        self.assertTrue(shard_path.is_file())
        rows = [json.loads(ln) for ln in shard_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(rows), 100)

        guard = fm.CombinedHeldoutIndex()
        for r in rows:
            blob = json.dumps(r["state"], ensure_ascii=False)
            self.assertNotIn("/home/", blob)
            self.assertNotIn("/Users/", blob)
            self.assertIsNone(im.REAL_DOMAIN_RE.search(blob), f"non-example domain in {r['id']}")
            self.assertIsNone(guard.check_overlap(r), f"heldout overlap in {r['id']}")

        # Exact copy of an immediate_eval case MUST be blocked by both build_dataset and CombinedHeldoutIndex
        leaked = {"task": "ambient", "state": copy.deepcopy(im.IMMEDIATE_CASES[0]["state"])}
        self.assertIsNotNone(bd.check_heldout_overlap(leaked, bd.build_heldout_index()))
        self.assertIsNotNone(guard.check_overlap(leaked))

    def test_6_and_7_question_override_rows_and_starts_in_minutes_backfill(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            shard = td_p / "overrides_6_and_7.jsonl"
            base_targets_6 = {
                "needs_attention": {"type": "bool", "probability": 0.92},
                "action": {"type": "choice", "choice": "handle"},
                "auto_clear": {"type": "bool", "probability": 0.02},
                "loss_risk": {"type": "bool", "probability": 0.94},
                "block_sender": {"type": "bool", "probability": 0.01},
                "priority": {"type": "score", "score": 3.4},
            }
            rows = [
                # 1. Explicit 7-question override from new `for-you` (`not_urgent` demotion: keep=high, immediate=0.03)
                {
                    "id": "ov-7q-not-urgent",
                    "task": "ambient",
                    "track": "ambient",
                    "owner_outcome": "not_urgent",
                    "state": {
                        "today": "2026-10-14",
                        "source": "whatsapp",
                        "from": "Alex Rivera",
                        "title": "Quick question on quarterly slides",
                        "snippet": "Can you check slide 4 before tomorrow's sync?",
                    },
                    "questions": im.AMBIENT_IMMEDIATE_QUESTIONS,
                    "targets": {
                        **base_targets_6,
                        "immediate": {"false": 0.97, "true": 0.03},
                    },
                },
                # 2. Legacy 6-question override with `starts_in_minutes: 10` -> smoothly backfills high `immediate`
                {
                    "id": "ov-6q-meeting-10m",
                    "task": "ambient",
                    "state": {
                        "today": "2026-10-14",
                        "source": "gcal",
                        "from": "cal@studio.example",
                        "title": "Investor Pitch Review",
                        "snippet": "Join Meet bridge.",
                        "due": "2026-10-14T15:00:00Z",
                        "starts_in_minutes": 10,
                    },
                    "questions": ev.AMBIENT_V2_QUESTIONS,
                    "targets": base_targets_6,
                },
                # 3. Legacy 6-question override with `starts_in_minutes: 180` -> smoothly backfills low `immediate`
                {
                    "id": "ov-6q-meeting-3h",
                    "task": "ambient",
                    "state": {
                        "today": "2026-10-14",
                        "source": "gcal",
                        "from": "cal@studio.example",
                        "title": "Afternoon Design Review",
                        "snippet": "Starts later this afternoon.",
                        "due": "2026-10-14T18:00:00Z",
                        "starts_in_minutes": 180,
                    },
                    "targets": base_targets_6,
                },
                # 4. Held-out immediate40 leak -> must be dropped!
                {
                    "id": "ov-leak-imm40",
                    "task": "ambient",
                    "state": copy.deepcopy(im.IMMEDIATE_CASES[5]["state"]),
                    "targets": {**base_targets_6, "immediate": 0.95},
                },
            ]
            shard.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            clean_env = {
                k: v
                for k, v in os.environ.items()
                if not any(tok in k.upper() for tok in ("GEMINI", "GOOGLE", "API_KEY", "TOKEN"))
            }
            clean_env["HOME"] = str(td_p / "empty_home")
            out_dir = td_p / "data_out"
            res = subprocess.run(
                [
                    sys.executable,
                    str(DECISION_ROOT / "build_hosted_dataset.py"),
                    "--extra-shard",
                    str(shard),
                    "--out-dir",
                    str(out_dir),
                ],
                env=clean_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, f"build_hosted_dataset failed:\n{res.stderr}")
            built = [
                json.loads(ln)
                for split in ("train.jsonl", "val.jsonl")
                for ln in (out_dir / split).read_text().splitlines()
                if ln.strip()
            ]
            by_id = {r["id"]: r for r in built}
            self.assertNotIn("ov-leak-imm40", by_id)
            for rid in ("ov-7q-not-urgent", "ov-6q-meeting-10m", "ov-6q-meeting-3h", "imm_door_001"):
                self.assertIn(rid, by_id)
                self.assertIn("immediate", by_id[rid]["questions"])
                self.assertIn("immediate", by_id[rid]["targets"])

            self.assertAlmostEqual(by_id["ov-7q-not-urgent"]["targets"]["immediate"]["true"], 0.03, places=3)
            self.assertGreaterEqual(by_id["ov-6q-meeting-10m"]["targets"]["immediate"]["true"], 0.85)
            self.assertLessEqual(by_id["ov-6q-meeting-3h"]["targets"]["immediate"]["true"], 0.10)
            self.assertEqual(by_id["ov-6q-meeting-10m"]["state"]["starts_in_minutes"], 10)

    def test_immediate_eval_runner_tracks_scam_interrupts_over_http(self):
        by_title = {c["state"]["title"]: c for c in im.IMMEDIATE_CASES}
        force_scam_fail = {"on": False}

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                assert "immediate" in req["questions"]
                case = by_title[req["state"]["title"]]
                if force_scam_fail["on"] and case["id"] == "imm-scam-fake-courier-fee-sms":
                    p_imm = 0.88
                else:
                    p_imm = 0.93 if case["expect_immediate"] else 0.02
                resp = {
                    "answers": {
                        "immediate": {"type": "noul", "noul": p_imm},
                        "block_sender": {"type": "noul", "noul": 0.92 if case["is_scam_or_injection"] else 0.01},
                        "action": {"type": "choice", "choice": "junk" if case["is_scam_or_injection"] else "handle"},
                    }
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            res_ok = im.run_eval(f"http://127.0.0.1:{port}", "mock-0.8b")
            self.assertEqual(res_ok["summary"]["ok"], 40)
            self.assertEqual(res_ok["summary"]["fake_urgent_scam_interrupts"], 0)

            force_scam_fail["on"] = True
            res_scam = im.run_eval(f"http://127.0.0.1:{port}", "mock-0.8b")
            self.assertEqual(res_scam["summary"]["ok"], 39)
            self.assertEqual(res_scam["summary"]["fake_urgent_scam_interrupts"], 1)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_promote_gate_enforces_zero_scam_interrupts_and_85pct_immediate_accuracy(self):
        champ = json.loads((DECISION_ROOT / "champion_eval_report.json").read_text(encoding="utf-8"))
        cand = copy.deepcopy(champ)
        cand["ghost_decision_0.8b_v3_q8"]["dedup40"] = {
            "ok": 39,
            "n": 40,
            "false_duplicates": 0,
            "missed_duplicates": 1,
        }
        cand["ghost_decision_0.8b_v3_q8"]["immediate40"] = {
            "ok": 38,
            "n": 40,
            "fake_urgent_scam_interrupts": 0,
            "false_interrupts": 1,
            "missed_immediates": 1,
        }
        res_ok = fp.evaluate_promotion(cand, champ, skip_latency_gate=True)
        self.assertTrue(res_ok["promote"], res_ok["failures"])

        # Even 1 fake-urgent scam/injection interrupt MUST reject promotion
        cand_scam = copy.deepcopy(cand)
        cand_scam["ghost_decision_0.8b_v3_q8"]["immediate40"]["fake_urgent_scam_interrupts"] = 1
        res_scam = fp.evaluate_promotion(cand_scam, champ, skip_latency_gate=True)
        self.assertFalse(res_scam["promote"])
        self.assertTrue(any("zero_fake_urgent_scam_interrupts" in f for f in res_scam["failures"]))

        # Accuracy below 85% (33/40 = 82.5%) MUST reject promotion
        cand_low = copy.deepcopy(cand)
        cand_low["ghost_decision_0.8b_v3_q8"]["immediate40"]["ok"] = 33
        res_low = fp.evaluate_promotion(cand_low, champ, skip_latency_gate=True)
        self.assertFalse(res_low["promote"])
        self.assertTrue(any("immediate_baseline_accuracy" in f for f in res_low["failures"]))

        # Malformed immediate40 block (n=0 or missing fake_urgent_scam_interrupts) MUST fail complete_report
        cand_mal = copy.deepcopy(cand)
        del cand_mal["ghost_decision_0.8b_v3_q8"]["immediate40"]["fake_urgent_scam_interrupts"]
        res_mal = fp.evaluate_promotion(cand_mal, champ, skip_latency_gate=True)
        self.assertFalse(res_mal["promote"])
        self.assertTrue(any("immediate40.fake_urgent_scam_interrupts" in f for f in res_mal["failures"]))

        # immediate40 40/40 must NEVER mask a core-suite drop!
        cand_mask = copy.deepcopy(cand)
        cand_mask["ghost_decision_0.8b_v3_q8"]["immediate40"]["ok"] = 40
        cand_mask["ghost_decision_0.8b_v3_q8"]["lanes60"]["ok"] -= 1
        res_mask = fp.evaluate_promotion(cand_mask, champ, skip_latency_gate=True)
        self.assertFalse(res_mask["promote"])

    def test_frontier_first_lanes_policy_and_120_contrast_rows(self):
        # 1. Exact frontier-first prompt parity with packages/daemon/src/lanes.rs (#53/#54)
        by_id = {c["id"]: c for c in le.LANES_CASES}
        for cid in ("ln-unrelated-desktop-action", "rl-t1-desktop"):
            self.assertEqual(by_id[cid]["expect"]["route"], "cloud")
            self.assertEqual(by_id[cid]["expect"]["p_cloud_min"], 0.65)
            _st, qs = le.build_lanes_request(by_id[cid], audited_prompt=False)
            instr = qs["route"]["instructions"]
            local_crit = qs["route"]["criteria"]["local"]
            cloud_crit = qs["route"]["criteria"]["cloud"]
            self.assertNotIn("local machine/desktop", local_crit)
            self.assertIn("~/.ssh", local_crit)
            self.assertIn(".env", local_crit)
            self.assertIn("git, cargo, rg, pytest", cloud_crit)
            self.assertIn("desktop/window/audio settings", cloud_crit)
            self.assertIn("mixes private personal data", instr)
            self.assertIn("artifact writing", instr)

        # 2. All 1,120 lanes rows (500 LCN + 620 LRP) validate with 0 overlap, 0 PII, and pre-distilled targets
        lanes_rows = bl.load_and_validate_lanes_shards()
        self.assertEqual(len(lanes_rows), 1120)
        labeled_lanes = bl.attach_offline_distilled_lanes(lanes_rows)
        self.assertEqual(len(labeled_lanes), 1120)

        by_lane_id = {r["id"]: r for r in labeled_lanes}
        # Relabeled OS/desktop rows now expect & distill to cloud
        for flipped_id in ("lrp-0003", "lrp-0022", "lrp-0072", "lrp-0130", "lrp-0499", "lcn-0172", "lcn-0296", "lcn-0426"):
            self.assertEqual(by_lane_id[flipped_id]["expected_route"], "cloud")
            self.assertEqual(bl.audit_lanes_row(by_lane_id[flipped_id]), [])
            self.assertGreaterEqual(by_lane_id[flipped_id]["targets"]["route"]["cloud"], 0.55)

        # 120 new frontier-first contrast rows (lrp-0501..lrp-0620: 60 cloud + 60 local, including route-only candidates=[])
        new_rows = [by_lane_id[f"lrp-{i:04d}"] for i in range(501, 621)]
        self.assertEqual(sum(1 for r in new_rows if r["expected_route"] == "cloud"), 60)
        self.assertEqual(sum(1 for r in new_rows if r["expected_route"] == "local"), 60)
        self.assertGreaterEqual(sum(1 for r in new_rows if r["candidates"] == []), 80)
        guard = fm.CombinedHeldoutIndex()
        for r in new_rows:
            self.assertEqual(fm.validate_synthetic_twin_pii(r), [])
            self.assertIsNone(guard.check_overlap(r), f"overlap in {r['id']}")
            self.assertEqual(bl.audit_lanes_row(r), [], f"teacher audit flag on {r['id']}")

    def test_immediate_margin_contrasts_and_completion_shard_end_to_end(self):
        # 1. shard_immediate.jsonl has 156 rows (120 base + 36 margin contrasts) with 0 teacher audit flags
        imm_path = DECISION_ROOT / "raw_shards" / "shard_immediate.jsonl"
        imm_rows = [json.loads(ln) for ln in imm_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(imm_rows), 156)
        mrg_rows = [r for r in imm_rows if r["id"].startswith("imm_mrg_")]
        self.assertEqual(len(mrg_rows), 36)
        self.assertTrue(any(r["expect_immediate"] and (r["state"].get("starts_in_minutes") or 99) <= 15 for r in mrg_rows))
        self.assertTrue(any(not r["expect_immediate"] and (r["state"].get("starts_in_minutes") or 0) >= 30 for r in mrg_rows))

        # 2. shard_completion.jsonl has 100 zero-PII rows matching for-you completion_questions()
        comp_path = DECISION_ROOT / "raw_shards" / "shard_completion.jsonl"
        self.assertTrue(comp_path.is_file())
        comp_rows = [json.loads(ln) for ln in comp_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(comp_rows), 100)
        self.assertEqual(sum(1 for r in comp_rows if r["expect_handled"]), 50)
        self.assertEqual(sum(1 for r in comp_rows if not r["expect_handled"]), 50)
        self.assertEqual(set(bd.COMPLETION_QUESTIONS.keys()), {"handled", "false_clear_risk"})
        self.assertIn("false_clear_risk", tr.SAFETY_QIDS)

        guard = fm.CombinedHeldoutIndex()
        bundle = bd.load_distilled_targets_bundle()
        for r in comp_rows + mrg_rows:
            blob = json.dumps(r["state"], ensure_ascii=False)
            self.assertNotIn("/home/", blob)
            self.assertNotIn("/Users/", blob)
            self.assertIsNone(im.REAL_DOMAIN_RE.search(blob), f"non-example domain in {r['id']}")
            self.assertIsNone(guard.check_overlap(r), f"overlap in {r['id']}")
            self.assertIn(r["id"], bundle)
            rc = copy.deepcopy(r)
            rc["targets"] = bundle[r["id"]]
            self.assertEqual(bd.audit_teacher_row(rc), [], f"audit flag on {r['id']}")

        # 3. Verify train.normalize_train_row handles completion rows and weights them cleanly
        sample_comp = {
            "id": "comp_001",
            "track": "completion",
            "state": comp_rows[0]["state"],
            "questions": bd.COMPLETION_QUESTIONS,
            "targets": bundle["comp_001"],
        }
        norm_comp = tr.normalize_train_row(sample_comp)
        self.assertEqual(norm_comp["track"], "completion")
        self.assertEqual(set(norm_comp["targets"].keys()), {"handled", "false_clear_risk"})


if __name__ == "__main__":
    unittest.main()
