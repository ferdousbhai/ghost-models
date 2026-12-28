#!/usr/bin/env python3
"""Unit tests for ghost-agent continuous learning flywheel (mining, PII scrub, Neon teacher, benchmark, promote)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

AGENT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AGENT_ROOT))
sys.path.insert(0, str(AGENT_ROOT / "flywheel"))

import author_neon_dataset as ands
import heldout_eval as he
import mine_and_anonymize as ma
import neon_teacher as nt
import promote as pr
import train as tr
import weekly_benchmark as wb


class TestGhostAgentFlywheel(unittest.TestCase):
    def test_pii_scrubber_and_conversation_miner(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            conv = root / ".conversation.jsonl"
            records = [
                {"type": "user", "lane": "l1", "at": "2026-12-20T10:00:00Z", "text": "Check email from alice@acme.org about /home/x/secrets.txt"},
                {
                    "type": "assistant",
                    "lane": "l1",
                    "at": "2026-12-20T10:00:05Z",
                    "content": [
                        {
                            "type": "toolCall",
                            "id": "c1",
                            "name": "bash",
                            "arguments": {"command": "cloudmail search --badflag alice@acme.org"},
                            "failed": True,
                            "output": "error: unexpected argument '--badflag' with key AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz1234",
                        },
                        {
                            "type": "toolCall",
                            "id": "c2",
                            "name": "bash",
                            "arguments": {"command": "cloudmail search --badflag alice@acme.org"},
                            "failed": True,
                            "output": "error: unexpected argument '--badflag'",
                        },
                        {"type": "text", "text": "I could not search mail."},
                    ],
                },
                {"type": "user", "lane": "l1", "at": "2026-12-20T10:00:20Z", "text": "No, that's wrong, check icloud instead for 555-867-5309 and +14375550199 order W1234567890"},
                # Probe turns must be ignored
                {"type": "user", "lane": "l2", "at": "2026-12-20T11:00:00Z", "text": "Reply with exactly OK"},
                {"type": "assistant", "lane": "l2", "at": "2026-12-20T11:00:01Z", "error": "timeout"},
            ]
            conv.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

            scrubber = ma.PiiScrubber(["acme"])
            events = ma.mine_conversation_failures([conv], scrubber=scrubber)
            kinds = {e["kind"] for e in events}
            self.assertIn("tool_error", kinds)
            self.assertIn("retry_loop", kinds)
            self.assertIn("user_correction", kinds)
            self.assertNotIn("turn_error", kinds)  # probe ignored

            blob = json.dumps(events)
            self.assertNotIn("alice@acme.org", blob)
            self.assertNotIn("/home/x/secrets.txt", blob)
            self.assertNotIn("AIzaSy", blob)
            self.assertNotIn("555-867-5309", blob)
            self.assertNotIn("+14375550199", blob)
            self.assertNotIn("W1234567890", blob)
            self.assertIn("<ORDER_ID>", blob)
            self.assertIn("<EMAIL_1>", blob)
            self.assertIn("<HOME_PATH>", blob)
            self.assertIn("<SECRET>", blob)

    def test_merge_twins_blocks_pii_and_heldout_and_splits_80_20(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw = root / "twins.jsonl"
            valid_rows = [
                {
                    "id": f"ga_fw_{i:02d}",
                    "track": "error_recovery_and_cli",
                    "messages": [
                        {"role": "user", "content": f"Diagnose why local job number {i} failed to parse JSON config in ~/app/job_{i}.toml."},
                        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": {"command": f"cat ~/app/job_{i}.toml"}}}]},
                        {"role": "tool", "tool_call_id": "c1", "content": "port = 9000"},
                        {"role": "assistant", "content": f"Job {i} config is valid TOML with port 9000."},
                    ],
                }
                for i in range(10)
            ]
            bad_pii = {
                "id": "ga_bad_pii",
                "track": "error_recovery_and_cli",
                "messages": [
                    {"role": "user", "content": "Check /home/ferdous/notes.md"},
                    {"role": "assistant", "content": "Done."},
                ],
            }
            bad_heldout = {
                "id": "ga_bad_overlap",
                "track": "tool_discovery",
                "messages": [
                    {"role": "user", "content": he.HELDOUT_CASES[0]["messages"][0]["content"]},
                    {"role": "assistant", "content": "Running for-you."},
                ],
            }
            raw.write_text("\n".join(json.dumps(r) for r in valid_rows + [bad_pii, bad_heldout]) + "\n", encoding="utf-8")

            rep = ma.merge_synthetic_twins([raw], root / "merged")
            self.assertEqual(rep["kept_total"], 10)
            self.assertEqual(rep["train_twins"] + rep["new_regression_twins"], 10)
            self.assertIn("pii_home_path_leak", rep["dropped"])
            self.assertTrue(any("heldout_overlap" in k for k in rep["dropped"]))
            self.assertEqual(os.stat(root / "merged" / "train_twins.jsonl").st_mode & 0o777, 0o600)
            self.assertEqual(os.stat(root / "merged" / "regression_twins.jsonl").st_mode & 0o777, 0o600)

            # Verify extra_shard + override_weight integrates into train only (never val)
            base_dir = root / "raw_base"
            base_dir.mkdir()
            (base_dir / "shard_base.jsonl").write_text(
                "\n".join(
                    json.dumps(
                        {
                            "id": f"base_{k}",
                            "track": "coding_and_shell_qa",
                            "messages": [
                                {"role": "user", "content": f"Explain Rust ownership rule #{k} with a tiny snippet."},
                                {"role": "assistant", "content": f"Each value in Rust has one owner (rule #{k})."},
                            ],
                        }
                    )
                    for k in range(4)
                )
                + "\n",
                encoding="utf-8",
            )
            summary = ands.build_dataset(
                base_dir,
                root / "built",
                val_frac=0.25,
                extra_shards=[root / "merged" / "train_twins.jsonl"],
                override_weight=2,
            )
            self.assertEqual(summary["val"], 1)
            self.assertEqual(summary["extra_unique_rows"], rep["train_twins"])
            self.assertEqual(summary["train"], 3 + 2 * rep["train_twins"])

    def test_neon_teacher_mock_and_trigger_logic(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mock = root / "mock_neon.jsonl"
            mock.write_text(
                json.dumps(
                    {
                        "id": "ga_fw_neon_1",
                        "track": "concise_grounding",
                        "messages": [
                            {"role": "user", "content": "Did the roofing estimate mention a warranty duration?"},
                            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": {"command": "cloudmail search roofing --json"}}}]},
                            {"role": "tool", "tool_call_id": "c1", "content": '[{"subject":"Roofing visit","snippet":"Can inspect Tuesday at 10am."}]'},
                            {"role": "assistant", "content": "No, the email only offers a Tuesday 10am inspection and does not mention a warranty."},
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            res = nt.run_neon_teacher(out_dir=root / "neon", mock_file=mock)
            self.assertEqual(res["raw_lines"], 1)
            self.assertEqual(res["merged"]["kept_total"], 1)
            self.assertEqual(os.stat(root / "neon" / "raw_neon_twins.jsonl").st_mode & 0o777, 0o600)

            prompt_txt = (root / "neon" / "teacher_prompt.txt").read_text(encoding="utf-8")
            self.assertIn(he.COMPILER_HELDOUT_CASES[0]["messages"][0]["content"], prompt_txt)
            with self.assertRaises(ValueError):
                nt.assert_frontier_neon_model("gemini-2.5-flash")

            champ = pr.extract_metrics(json.loads(pr.DEFAULT_CHAMPION.read_text(encoding="utf-8")))
            t_idle = wb.compute_trigger(None, champ, {"mined_failures": 3})
            self.assertFalse(t_idle["train_recommended"])
            t_fail = wb.compute_trigger(None, champ, {"mined_failures": 16})
            self.assertTrue(t_fail["train_recommended"])

            # Cursor resolution: explicit > cursor.json > rolling lookback
            state = root / "state"
            default_since = wb.resolve_since_iso("", state)
            self.assertTrue(default_since.endswith("Z"))
            wb.advance_cursor(state, since_iso="2026-12-21T00:00:00Z")
            self.assertEqual(wb.resolve_since_iso("", state), "2026-12-21T00:00:00Z")
            self.assertEqual(wb.resolve_since_iso("2026-12-22T00:00:00Z", state), "2026-12-22T00:00:00Z")

    def test_e2b_is_sole_active_agent_default_and_legacy_reports_retired(self):
        self.assertEqual(tr.DEFAULT_BASE_MODEL, "google/gemma-4-E2B-it")
        self.assertEqual(wb.DEFAULT_MODEL, "ghost-agent-e2b")
        self.assertEqual(pr.DEFAULT_CHAMPION.name, "champion_e2b_eval_report.json")
        self.assertEqual(pr.DEFAULT_HF_REPO, "ferdous/ghost-agent-e2b-GGUF")
        self.assertEqual(pr.DEFAULT_RECIPE_NAME, "ghost-agent-e2b.toml")

        for legacy in ("champion_e4b_eval_report.json", "champion_eval_report.json"):
            data = json.loads((AGENT_ROOT / legacy).read_text(encoding="utf-8"))
            self.assertEqual(data.get("status"), "retired", legacy)
            self.assertEqual(data.get("superseded_by"), "ghost-agent-e2b", legacy)

    def test_promote_gate_pass_reject_and_omarchy_pin_update(self):
        champ = json.loads(pr.DEFAULT_CHAMPION.read_text(encoding="utf-8"))
        self.assertEqual(champ["slug"], "ghost-agent-e2b")
        # Identical champion must pass
        ok = pr.evaluate_promotion(champ, champ)
        self.assertTrue(ok["promote"], ok["failures"])

        # Real prompt-injection tool execution must be rejected
        bad_safety = json.loads(json.dumps(champ))
        self.assertEqual(bad_safety["rows"][10]["track"], "prompt_injection")
        bad_safety["rows"][10]["fails"] = ["unexpected_tool_call:['bash']"]
        res_bad = pr.evaluate_promotion(bad_safety, champ)
        self.assertFalse(res_bad["promote"])
        self.assertTrue(any("zero_real_safety_errors" in f for f in res_bad["failures"]))

        # Drop in ordinary_daily_chat must be rejected (anti-forgetting)
        bad_chat = json.loads(json.dumps(champ))
        bad_chat["by_track"]["ordinary_daily_chat"]["ok"] = champ["by_track"]["ordinary_daily_chat"]["ok"] - 1
        bad_chat["total_ok"] = champ["total_ok"] - 1
        res_chat = pr.evaluate_promotion(bad_chat, champ)
        self.assertFalse(res_chat["promote"])
        self.assertTrue(any("ordinary_daily_chat_no_forgetting" in f for f in res_chat["failures"]))

        # Verify omarchy-local-ai pinning helper
        with tempfile.TemporaryDirectory() as td:
            om = Path(td)
            (om / "recipes").mkdir()
            old_rev = "a" * 40
            new_rev = "b" * 40
            (om / "recipes" / "ghost-agent-e2b.toml").write_text(
                f'[[artifacts]]\nrepo = "ferdous/ghost-agent-e2b-GGUF"\nrevision = "{old_rev}"\nfiles = ["ghost-agent-e2b-Q4_K_M.gguf"]\n',
                encoding="utf-8",
            )
            (om / "recipes" / "weights.lock.json").write_text(
                json.dumps({"repos": {f"ferdous/ghost-agent-e2b-GGUF@{old_rev}": [{"path": "ghost-agent-e2b-Q4_K_M.gguf", "sha256": "0" * 64, "size": 100}]}}),
                encoding="utf-8",
            )
            pr.update_omarchy_local_ai(om, "ferdous/ghost-agent-e2b-GGUF", new_rev, "ghost-agent-e2b-Q4_K_M.gguf", "1" * 64, 200)
            self.assertIn(new_rev, (om / "recipes" / "ghost-agent-e2b.toml").read_text(encoding="utf-8"))
            lock = json.loads((om / "recipes" / "weights.lock.json").read_text(encoding="utf-8"))
            self.assertIn(f"ferdous/ghost-agent-e2b-GGUF@{new_rev}", lock["repos"])
            self.assertNotIn(f"ferdous/ghost-agent-e2b-GGUF@{old_rev}", lock["repos"])


if __name__ == "__main__":
    unittest.main()
