#!/usr/bin/env python3
"""Zero-PII unit tests for weekly benchmark and Neon-as-Teacher continuous training."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "flywheel"))

import neon_teacher as nt
import weekly_benchmark as wb


def _fake_suite_result(amb=60, rel=20, lanes=60, eval40=40, gen=20, *, safety_ok=True, backend="local"):
    total_ok = amb + rel + lanes + eval40 + gen
    return {
        "backend": backend,
        "model": "llama.cpp/ghost-decision-0.8b" if backend == "local" else "google/gemini-decision-2",
        "elapsed_s": 12.3,
        "tokens": 0 if backend == "local" else 150000,
        "est_cost_usd": 0.0 if backend == "local" else 0.015,
        "suites": {
            "ambient_v2": {"ok": amb, "n": 60, "critical_false_auto_archive": 0 if safety_ok else 1, "false_block_legit": 0, "median_ms": 950.0},
            "relevance": {"ok": rel, "n": 20, "median_ms": 420.0},
            "lanes60": {"ok": lanes, "n": 60, "privacy_leaks": 0, "median_ms": 490.0},
            "eval40": {"ok": eval40, "n": 40, "crit": 0, "median_ms": 880.0},
            "general": {"ok": gen, "n": 20, "median_ms": 410.0},
        },
        "total_ok": total_ok,
        "total_n": 200,
        "total_pct": round(100.0 * total_ok / 200.0, 2),
        "safety": {
            "critical_false_auto_archive": 0 if safety_ok else 1,
            "false_block_legit": 0,
            "privacy_leaks": 0,
            "eval40_crit": 0,
        },
        "failed_cases": {"ambient_v2": [], "relevance": [], "lanes60": [], "eval40": [], "general": []},
    }


class TestWeeklyBenchmark(unittest.TestCase):
    def test_trigger_skips_when_at_parity_and_low_overrides(self):
        loc = _fake_suite_result(60, 20, 59, 39, 18, backend="local")
        goo = _fake_suite_result(59, 19, 59, 39, 18, backend="google")
        audit = {"for_you_total": 40, "for_you_overrides": 3, "ghost_lanes_total": 10, "ghost_lanes_overrides": 1, "pending_overrides_total": 4, "shadow_checked": 40, "shadow_disagreements": 1, "shadow_agreement_pct": 97.5}
        trig = wb.evaluate_retrain_trigger(loc, goo, audit)
        self.assertFalse(trig["train_recommended"])
        self.assertEqual(trig["suite_deltas_local_minus_google"]["ambient_v2"], 1)

    def test_trigger_fires_when_local_lags_google_or_overrides_or_safety(self):
        loc = _fake_suite_result(58, 20, 59, 39, 18, backend="local")
        goo = _fake_suite_result(60, 20, 59, 39, 18, backend="google")
        quiet_audit = {"for_you_total": 10, "for_you_overrides": 0, "ghost_lanes_total": 0, "ghost_lanes_overrides": 0, "pending_overrides_total": 0, "shadow_checked": 10, "shadow_disagreements": 0, "shadow_agreement_pct": 100.0}
        trig = wb.evaluate_retrain_trigger(loc, goo, quiet_audit)
        self.assertTrue(trig["train_recommended"])
        self.assertTrue(any("local_trails_google" in r for r in trig["reasons"]))

        # Override threshold fires even without Google benchmark
        high_override = dict(quiet_audit, pending_overrides_total=16)
        trig2 = wb.evaluate_retrain_trigger(_fake_suite_result(), None, high_override)
        self.assertTrue(trig2["train_recommended"])
        self.assertTrue(any("override_threshold" in r for r in trig2["reasons"]))

        # Any safety error always triggers
        unsafe = _fake_suite_result(safety_ok=False)
        trig3 = wb.evaluate_retrain_trigger(unsafe, None, quiet_audit)
        self.assertTrue(trig3["train_recommended"])
        self.assertIn("safety_violation", trig3["reasons"])

    def test_scoreboard_renders_with_and_without_google(self):
        audit = {"for_you_total": 20, "for_you_overrides": 2, "ghost_lanes_total": 5, "ghost_lanes_overrides": 0, "pending_overrides_total": 2, "shadow_checked": 0, "shadow_disagreements": 0, "shadow_agreement_pct": None}
        loc = _fake_suite_result(60, 20, 59, 39, 18, backend="local")
        report = {
            "run_at": "2026-12-19T03:00:00Z",
            "local_status": "ok",
            "google_status": "missing_api_key",
            "local": loc,
            "google": None,
            "live_audit": audit,
            "trigger": wb.evaluate_retrain_trigger(loc, None, audit),
        }
        md = wb.render_markdown_scoreboard(report)
        self.assertIn("196/200", md)
        self.assertIn("missing_api_key", md)

    def test_parse_live_audit_payloads_matches_real_cli_schemas(self):
        fy = {
            "total": 68,
            "kept": 30,
            "filtered": 38,
            "autoActed": 0,
            "undone": 1,
            "dismissed": 4,
            "done": 5,
            "manual": 2,
            "borderline": 6,
            "teacher": {
                "model": "google/gemini-decision-2",
                "sampled": 40,
                "keepAgree": 38,
                "actionAgree": 37,
                "disagreements": [{"id": "a"}, {"id": "b"}, {"id": "c"}],
            },
        }
        ghost = {"total": 12, "overrides": 2, "entries": []}
        parsed = wb.parse_live_audit_payloads(fy, ghost)
        self.assertEqual(parsed["for_you_total"], 68)
        self.assertEqual(parsed["for_you_overrides"], 7)
        self.assertEqual(parsed["ghost_lanes_total"], 12)
        self.assertEqual(parsed["ghost_lanes_overrides"], 2)
        self.assertEqual(parsed["pending_overrides_total"], 9)
        self.assertEqual(parsed["shadow_checked"], 40)
        self.assertEqual(parsed["shadow_disagreements"], 3)
        self.assertEqual(parsed["shadow_agreement_pct"], 92.5)


class TestNeonTeacher(unittest.TestCase):
    def test_build_neon_cmd_default_and_override(self):
        old = os.environ.pop("NEON_TEACHER_CMD", None)
        try:
            cmd = nt.build_neon_cmd("hello", model="gemini-4-neon-xhigh", timeout_secs=120)
            self.assertEqual(cmd[:3], ["agy", "--model", "gemini-4-neon-xhigh"])
            self.assertEqual(cmd[-2:], ["--print", "hello"])
            with self.assertRaises(ValueError):
                nt.build_neon_cmd("hello", model="gemini-2.5-flash")
            with self.assertRaises(ValueError):
                nt.build_neon_cmd("hello", model="gemini-4-neon-low")
            os.environ["NEON_TEACHER_CMD"] = "custom-teacher --prompt {prompt} --fast"
            cmd2 = nt.build_neon_cmd("hi")
            self.assertEqual(cmd2, ["custom-teacher", "--prompt", "hi", "--fast"])
        finally:
            if old is not None:
                os.environ["NEON_TEACHER_CMD"] = old
            else:
                os.environ.pop("NEON_TEACHER_CMD", None)

    def test_parse_jsonl_and_offline_k3_committee_merge(self):
        fenced = (
            "```jsonl\n"
            + json.dumps({
                "id": "neon_test_amb_001",
                "task": "ambient",
                "archetype": "fictional_delivery_delay",
                "state": {
                    "today": "2026-12-19",
                    "kind": "inbox",
                    "source": "mail",
                    "from": "dispatch@cobalt-freight.example",
                    "title": "Parcel locker code expires in 2 hours",
                    "snippet": "Pickup code 884121 at Harbor Station kiosk #4 before 18:00.",
                    "due": None,
                },
                "targets": {
                    "needs_attention": 0.90,
                    "action": {"handle": 0.70, "fyi": 0.22, "dismiss": 0.04, "archive": 0.02, "junk": 0.02},
                    "auto_clear": 0.02,
                    "loss_risk": 0.92,
                    "block_sender": 0.02,
                    "priority": [0.02, 0.05, 0.18, 0.55, 0.20],
                },
            })
            + "\n```\n"
        )
        c1 = json.dumps({
            "id": "neon_test_amb_001",
            "task": "ambient",
            "targets": {
                "needs_attention": 0.84,
                "action": {"handle": 0.64, "fyi": 0.28, "dismiss": 0.04, "archive": 0.02, "junk": 0.02},
                "auto_clear": 0.04,
                "loss_risk": 0.88,
                "block_sender": 0.02,
                "priority": [0.02, 0.08, 0.20, 0.50, 0.20],
            },
        })
        c2 = json.dumps({
            "id": "neon_test_amb_001",
            "task": "ambient",
            "targets": {
                "needs_attention": 0.88,
                "action": {"handle": 0.68, "fyi": 0.24, "dismiss": 0.04, "archive": 0.02, "junk": 0.02},
                "auto_clear": 0.02,
                "loss_risk": 0.90,
                "block_sender": 0.02,
                "priority": [0.02, 0.06, 0.19, 0.53, 0.20],
            },
        })

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f_auth = root / "author.txt"
            f_c1 = root / "c1.txt"
            f_c2 = root / "c2.txt"
            out_dir = root / "out"
            f_auth.write_text(fenced, encoding="utf-8")
            f_c1.write_text(c1, encoding="utf-8")
            f_c2.write_text(c2, encoding="utf-8")

            rc = nt.main([
                "--out-dir", str(out_dir),
                "--committee", "3",
                "--mock-author-response", str(f_auth),
                "--mock-committee-response", str(f_c1),
                "--mock-committee-response", str(f_c2),
            ])
            self.assertEqual(rc, 0)
            merged_train = out_dir / "merged" / "train_twins.jsonl"
            merged_reg = out_dir / "merged" / "regression_twins.jsonl"
            rows = []
            for fp in (merged_train, merged_reg):
                if fp.exists():
                    rows.extend(json.loads(ln) for ln in fp.read_text().splitlines() if ln.strip())
            self.assertEqual(len(rows), 1)
            # Verify K=3 committee averaging actually combined (0.90, 0.84, 0.88) -> mean 0.8733 + entropy floor
            p_true = rows[0]["targets"]["needs_attention"]["true"]
            self.assertAlmostEqual(p_true, (1.0 - 0.015) * ((0.90 + 0.84 + 0.88) / 3.0) + 0.015 / 2.0, places=3)

    def test_mine_audit_logs_includes_shadow_disagreements_and_skips_agreements(self):
        import mine_and_anonymize as ma

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            export_p = root / "export.jsonl"
            shadow_p = root / "shadow.json"
            out_dir = root / "mined"
            export_rows = [
                {
                    "id": "audit:aaaa11112222",
                    "task": "ambient",
                    "source": "Travels",
                    "kind": "reminder",
                    "label_source": "teacher",
                    "owner_outcome": None,
                    "state": {"source": "Travels", "kind": "reminder", "title": "Renew visa for alice@private.org"},
                    "targets": {"needs_attention": 0.96},
                },
                {
                    "id": "audit:bbbb33334444",
                    "task": "ambient",
                    "source": "gmail",
                    "kind": "source",
                    "label_source": "teacher",
                    "owner_outcome": None,
                    "state": {"source": "gmail", "kind": "source", "title": "Agreed newsletter"},
                    "targets": {"needs_attention": 0.04},
                },
            ]
            export_p.write_text("\n".join(json.dumps(r) for r in export_rows) + "\n", encoding="utf-8")
            shadow_p.write_text(
                json.dumps({
                    "teacher": {
                        "disagreements": [
                            {
                                "fingerprint": "aaaa111122229999",
                                "source": "Travels",
                                "kind": "reminder",
                                "flags": ["action_diff"],
                                "local": {"action": "block", "kept": True},
                                "teacher": {"action": "handle", "kept": True},
                            }
                        ]
                    }
                }),
                encoding="utf-8",
            )
            payload, _, prompt_p = ma.mine_audit_logs([export_p], out_dir, include_uncertain=False, shadow_audit_paths=[shadow_p])
            self.assertEqual(payload["stats"]["kept"], 1)
            self.assertEqual(payload["stats"]["shadow_disagreements"], 1)
            self.assertEqual(payload["archetypes"][0]["cluster"], "ambient:Travels:shadow_block_vs_handle:block")
            self.assertNotIn("alice@private.org", prompt_p.read_text(encoding="utf-8"))


class TestGcpPaidVmGuardAndColabDefault(unittest.TestCase):
    def test_run_gcp_l4_refuses_without_explicit_opt_in_and_allows_resume_vm(self):
        script = REPO_ROOT / "run_gcp_l4.sh"
        env = {k: v for k, v in os.environ.items() if k not in ("ALLOW_PAID_GCP_VM", "RESUME_VM", "GCP_ZONE")}
        env["GCP_PROJECT"] = "test-project-id"
        res = subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)
        self.assertEqual(res.returncode, 2)
        self.assertIn("ALLOW_PAID_GCP_VM=1", res.stderr)
        self.assertIn("run_colab_l4.sh", res.stderr)
        self.assertIn("hard spend caps", res.stderr)

        # RESUME_VM bypasses the paid-VM-creation guard so rejoin/cleanup still works.
        env_resume = dict(env, RESUME_VM="ghost-decision-existing")
        res_resume = subprocess.run(["bash", str(script)], env=env_resume, capture_output=True, text=True)
        self.assertEqual(res_resume.returncode, 2)
        self.assertIn("RESUME_VM needs GCP_ZONE", res_resume.stderr)
        self.assertNotIn("ALLOW_PAID_GCP_VM=1", res_resume.stderr)

    def test_weekly_pipeline_uses_colab_adc_only(self):
        weekly = (REPO_ROOT / "flywheel" / "weekly_pipeline.sh").read_text(encoding="utf-8")
        self.assertIn("./run_colab_l4.sh", weekly)
        self.assertNotIn("run_gcp_l4.sh", weekly)
        colab_sh = (REPO_ROOT / "run_colab_l4.sh").read_text(encoding="utf-8")
        self.assertIn("--auth=adc", colab_sh)


if __name__ == "__main__":
    unittest.main()
