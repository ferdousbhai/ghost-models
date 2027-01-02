#!/usr/bin/env python3
"""Tests for zero-API-key offline base replay, override weighting/capping, train.py bugfixes,
`--lora-only` GGUF temperature locking, `--gpu-eval`, and `promote.py` gate integration."""

from __future__ import annotations

import copy
import gzip
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

DECISION_ROOT = Path(__file__).resolve().parent.parent
if str(DECISION_ROOT) not in sys.path:
    sys.path.insert(0, str(DECISION_ROOT))

import build_dataset as bd
import build_hosted_dataset as bhd
import build_lanes_and_merge as bl
import dedup_eval as dd
import ghost_decision_eval as ev
import lanes_eval as le
import tool_veto_eval as tv
import train as tr


def _write_minimal_gguf_v3(path: Path, kv_pairs: list[tuple[str, int, object]]) -> Path:
    """Write a valid 0-tensor GGUF v3 header with scalar/string KV metadata for unit testing."""
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, 0, len(kv_pairs)))
    for key, vtype, val in kv_pairs:
        kb = key.encode("utf-8")
        buf.extend(struct.pack("<Q", len(kb)))
        buf.extend(kb)
        buf.extend(struct.pack("<I", vtype))
        if vtype == 8:  # string
            vb = str(val).encode("utf-8")
            buf.extend(struct.pack("<Q", len(vb)))
            buf.extend(vb)
        elif vtype == 6:  # float32
            buf.extend(struct.pack("<f", float(val)))
        elif vtype == 4:  # uint32
            buf.extend(struct.pack("<I", int(val)))
        else:
            raise ValueError(f"Unsupported test vtype {vtype}")
    path.write_bytes(bytes(buf))
    return path


class TestOfflineBaseReplayAndOverrides(unittest.TestCase):
    def test_distilled_targets_bundle_compact_and_zero_pii(self):
        bundle_path = DECISION_ROOT / "raw_shards" / "distilled_targets_v3.json.gz"
        self.assertTrue(bundle_path.is_file(), f"Missing {bundle_path}")
        size_bytes = bundle_path.stat().st_size
        self.assertLess(size_bytes, 500_000, f"Bundle must be <500 KB, got {size_bytes}")

        with gzip.open(bundle_path, "rt", encoding="utf-8") as f:
            raw_text = f.read()
        # Only IDs and numeric target probability maps live in the bundle — zero emails or paths.
        self.assertNotIn("@", raw_text)
        self.assertNotIn("/home/", raw_text)
        payload = json.loads(raw_text)
        self.assertEqual(payload.get("base_revision"), tr.LOCKED_CHAMPION_REVISION)
        targets = payload["targets"]
        self.assertGreaterEqual(len(targets), 4291)

    def test_zero_api_key_full_base_replay_and_all_override_formats_under_3s(self):
        ref_ts = 1_767_225_600.0  # fixed reference timestamp
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            shard = td_p / "user_overrides.jsonl"
            override_rows = [
                # 1. `for-you` export format (bool/choice/score objects, no `questions` or `track`)
                {
                    "id": "fy-ov-1",
                    "task": "ambient",
                    "at": int(ref_ts * 1000),  # 0 days old -> decay 1.0 -> weight 2.0
                    "state": {
                        "today": "2026-12-31",
                        "source": "mail",
                        "from": "Harbor Billing <ar@maritime-dock.example>",
                        "title": "Berth crane fee invoice #MD-7712 due Monday",
                        "snippet": "Please settle harbour crane invoice #MD-7712 before 17:00 UTC.",
                    },
                    "targets": {
                        "needs_attention": {"type": "bool", "probability": 0.94},
                        "action": {"type": "choice", "choice": "handle"},
                        "auto_clear": {"type": "bool", "probability": 0.02},
                        "loss_risk": {"type": "bool", "probability": 0.96},
                        "block_sender": {"type": "bool", "probability": 0.01},
                        "priority": {"type": "score", "score": 3.2},
                    },
                },
                # 2. `lanes` export format (`{task:"lanes", prompt, candidates, targets}` with 90d age -> decay 0.5)
                {
                    "id": "lanes-ov-1",
                    "task": "lanes",
                    "at": int((ref_ts - 90 * 86400) * 1000),  # 90d old -> decay 0.5 -> weight 1.0
                    "prompt": "Compare our Q3 shipyard drydock quote against last spring's hull maintenance bill",
                    "candidates": [
                        {"id": "l1", "first_user": "Fix CSS grid overflow in settings", "last_user": "Check mobile viewport", "route": "cloud"},
                        {"id": "l2", "first_user": "Review private shipyard drydock invoices", "last_user": "Summarize hull quote", "route": "local"},
                    ],
                    "can_route_runtime": True,
                    "targets": {
                        "lane": {"type": "choice", "choice": "l2"},
                        "route": {"type": "choice", "choice": "local"},
                    },
                },
                # 3. Canonical `{track, state, questions, targets}` custom row
                {
                    "id": "canon-ov-1",
                    "track": "custom",
                    "outcomeAt": "2026-07-04T00:00:00Z",
                    "state": "Vendor anchorage notice #4419 for pier 12.",
                    "questions": {
                        "urgent_berth": {"type": "noul", "instructions": "Does pier 12 require immediate towage?"},
                        "berth_choice": {
                            "type": "choice",
                            "instructions": "Select pier action.",
                            "criteria": {"hold": "Keep berth", "move": "Reassign pier"},
                        },
                    },
                    "targets": {
                        "urgent_berth": {"false": 0.15, "true": 0.85},
                        "berth_choice": {"hold": 0.10, "move": 0.90},
                    },
                },
                # 4. Held-out overlap rows that MUST be dropped automatically (ambient_v2 + lanes60 + tool_veto50)
                {
                    "id": "leak-amb",
                    "task": "ambient",
                    "state": copy.deepcopy(ev.AMBIENT_V2_CASES[0]["state"]),
                    "targets": {"needs_attention": 0.9, "action": "handle", "auto_clear": 0.02, "loss_risk": 0.9, "block_sender": 0.01, "priority": 3},
                },
                {
                    "id": "leak-lanes",
                    "task": "lanes",
                    "prompt": le.LANES_CASES[0]["prompt"],
                    "candidates": copy.deepcopy(le.LANES_CASES[0]["candidates"]),
                    "targets": {"lane": "new", "route": "local"},
                },
            ]
            shard.write_text("\n".join(json.dumps(r) for r in override_rows) + "\n", encoding="utf-8")

            # Scrub all API keys and point HOME at empty temp dir to simulate zero-IAM VM
            clean_env = {
                k: v
                for k, v in os.environ.items()
                if not any(tok in k.upper() for tok in ("GEMINI", "GOOGLE", "API_KEY", "TOKEN"))
            }
            clean_env["HOME"] = str(td_p / "empty_home")
            out_dir = td_p / "hosted_data"

            t0 = time.perf_counter()
            proc = subprocess.run(
                [
                    sys.executable,
                    str(DECISION_ROOT / "build_hosted_dataset.py"),
                    "--extra-shard",
                    str(shard),
                    "--out-dir",
                    str(out_dir),
                    "--override-weight",
                    "2",
                    "--reference-time",
                    str(ref_ts),
                ],
                env=clean_env,
                capture_output=True,
                text=True,
                check=False,
            )
            elapsed = time.perf_counter() - t0
            self.assertEqual(proc.returncode, 0, f"build_hosted_dataset.py failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertLess(elapsed, 3.0, f"Expected <3.0s offline build, took {elapsed:.3f}s")

            train_rows = [json.loads(ln) for ln in (out_dir / "train.jsonl").read_text().splitlines() if ln.strip()]
            val_rows = [json.loads(ln) for ln in (out_dir / "val.jsonl").read_text().splitlines() if ln.strip()]
            all_rows = train_rows + val_rows
            by_id = {r["id"]: r for r in all_rows}

            # 100% of base replay (>4,691 rows; 6,303 in v3) + 3 clean overrides present, 2 leaked rows dropped
            self.assertGreaterEqual(len(all_rows), 4691 + 3)
            self.assertIn("fy-ov-1", by_id)
            self.assertIn("lanes-ov-1", by_id)
            self.assertIn("canon-ov-1", by_id)
            self.assertNotIn("leak-amb", by_id)
            self.assertNotIn("leak-lanes", by_id)

            # Verify time-decay math: 0d -> 2.0, 90d -> 1.0
            self.assertAlmostEqual(float(by_id["fy-ov-1"]["repeat_weight"]), 2.0, places=3)
            self.assertAlmostEqual(float(by_id["lanes-ov-1"]["repeat_weight"]), 1.0, places=3)

            # Zero cross-split source_id leakage
            self.assertFalse({r["source_id"] for r in train_rows} & {r["source_id"] for r in val_rows})

    def test_25_vs_500_overrides_time_decay_and_20_percent_cap(self):
        ref_ts = 1_767_225_600.0
        base_rows = [{"id": f"base-{i}", "track": "ambient"} for i in range(1000)]

        # 25 overrides against 1,000 base rows: 25 * 2 = 50 <= 250 (4.76% <= 20%), NOT capped
        ov25 = [
            {"id": f"ov25-{i}", "repeat_weight": 2.0, "_ts": ref_ts}
            for i in range(25)
        ]
        kept25, stats25 = bd.apply_override_weight_cap(base_rows, ov25, max_override_share=0.20)
        self.assertFalse(stats25["capped"])
        self.assertEqual(len(kept25), 25)
        self.assertAlmostEqual(sum(float(r["repeat_weight"]) for r in kept25), 50.0, places=4)
        self.assertLessEqual(stats25["override_epoch_share"], 0.20)

        # 500 overrides (half fresh @ 0d -> w=2.0, half old @ 180d -> w=0.5) against 1,000 base rows:
        # max_effective = floor(0.25 * 1000) = 250 (250 / 1250 = 20.0%).
        ov500 = []
        for i in range(500):
            age_days = 0 if i < 250 else 180
            row_ts = ref_ts - age_days * 86400
            decay = bd.compute_time_decay({"at": row_ts}, now_ts=ref_ts, half_life_days=90.0)
            ov500.append({
                "id": f"ov500-{i:04d}",
                "age_days": age_days,
                "repeat_weight": 2.0 * decay,
                "_ts": row_ts,
            })
        kept500, stats500 = bd.apply_override_weight_cap(base_rows, ov500, max_override_share=0.20)
        self.assertTrue(stats500["capped"])
        self.assertLessEqual(len(kept500), 250)
        eff_sum500 = sum(float(r["repeat_weight"]) for r in kept500)
        self.assertLessEqual(eff_sum500 / (len(base_rows) + eff_sum500), 0.20 + 1e-9)
        self.assertLessEqual(stats500["override_epoch_share"], 0.20)
        # All 250 kept rows must be the fresh 0-day overrides (recency priority preserved!)
        self.assertTrue(all(r["age_days"] == 0 for r in kept500))

        # Also test weight-scaling regime: 500 overrides against full 5,682-row base at --override-weight 4
        # (500 * 4 = 2,000 > 1,420 max_effective -> keeps all 500 rows, scales repeat_weight sum to <= 1,420!)
        full_base = [{"id": f"b-{i}"} for i in range(5682)]
        ov500_w4 = [{"id": f"w4-{i}", "repeat_weight": 4.0, "_ts": ref_ts} for i in range(500)]
        kept_w4, stats_w4 = bd.apply_override_weight_cap(full_base, ov500_w4, max_override_share=0.20)
        self.assertTrue(stats_w4["capped"])
        self.assertEqual(len(kept_w4), 500)
        eff_w4 = sum(float(r["repeat_weight"]) for r in kept_w4)
        self.assertLessEqual(eff_w4 / (len(full_base) + eff_w4), 0.20 + 1e-9)

    def test_two_step_offline_distilled_cli_flags_work_without_api_keys(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            v2_dir = td_p / "v2"
            v3_dir = td_p / "v3"
            clean_env = {
                k: v
                for k, v in os.environ.items()
                if not any(tok in k.upper() for tok in ("GEMINI", "GOOGLE", "API_KEY", "TOKEN"))
            }
            clean_env["HOME"] = str(td_p / "empty_home")

            r1 = subprocess.run(
                [sys.executable, str(DECISION_ROOT / "build_dataset.py"), "--offline-distilled", "--out-dir", str(v2_dir)],
                env=clean_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r1.returncode, 0, f"build_dataset --offline-distilled failed:\n{r1.stderr}")

            r2 = subprocess.run(
                [
                    sys.executable,
                    str(DECISION_ROOT / "build_lanes_and_merge.py"),
                    "--offline-distilled",
                    "--v1-dir",
                    str(v2_dir),
                    "--out-dir",
                    str(v3_dir),
                ],
                env=clean_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r2.returncode, 0, f"build_lanes_and_merge --offline-distilled failed:\n{r2.stderr}")
            summary = json.loads((v3_dir / "dataset_summary.json").read_text())
            self.assertGreaterEqual(summary["train"]["total"] + summary["val"]["total"], 4691)


class TestTrainPyBugfixesAndLoraMode(unittest.TestCase):
    def test_bug1_local_base_repo_copies_configs_and_falls_back_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            local_base = td_p / "merged_base"
            local_base.mkdir()
            dst_hf = td_p / "exported_hf"
            (local_base / "preprocessor_config.json").write_text('{"size": 448}\n', encoding="utf-8")

            calls = []

            def fake_downloader(url: str, dst: Path):
                calls.append(url)
                # Must NEVER form `https://huggingface.co//tmp/...` from a local path!
                self.assertNotIn(str(local_base), url)
                dst.write_text('{"fallback": true}\n', encoding="utf-8")
                return dst

            tr.copy_or_download_base_configs(
                str(local_base),
                dst_hf,
                fallback_repo="labqoat/qev-0.8b",
                downloader=fake_downloader,
            )
            self.assertEqual((dst_hf / "preprocessor_config.json").read_text(), '{"size": 448}\n')
            self.assertEqual((dst_hf / "video_preprocessor_config.json").read_text(), '{"fallback": true}\n')
            self.assertEqual(calls, ["https://huggingface.co/labqoat/qev-0.8b/resolve/main/video_preprocessor_config.json"])

    def test_bug2_missing_track_key_and_row_normalization(self):
        import random

        # Row with `task` instead of `track`, and row with neither `track` nor `task`
        row_task_only = {
            "id": "r1",
            "task": "ambient",
            "state": {"today": "2026-12-31", "source": "mail", "from": "a@b.example", "title": "Hi", "snippet": "Hello"},
            "targets": {
                "needs_attention": 0.9,
                "action": "handle",
                "auto_clear": 0.02,
                "loss_risk": 0.95,
                "block_sender": 0.01,
                "priority": 3,
            },
        }
        norm1 = tr.normalize_train_row(row_task_only)
        self.assertEqual(norm1["track"], "ambient")
        self.assertIn("needs_attention", norm1["questions"])
        self.assertAlmostEqual(sum(norm1["targets"]["action"].values()), 1.0, places=4)
        # maybe_paraphrase_row must work even if `track` is removed and only `task` or neither exists
        raw_no_track = {"questions": norm1["questions"], "targets": norm1["targets"]}
        self.assertEqual(tr.row_track(raw_no_track), "custom")
        paraphrased = tr.maybe_paraphrase_row({"task": "ambient", "questions": norm1["questions"], "targets": norm1["targets"]}, random.Random(1))
        self.assertIn("questions", paraphrased)

    def test_bug3_zero_division_guards_and_locked_temperatures(self):
        # 1. Completely empty validation set -> zero ZeroDivisionError
        fitted_empty, metrics_empty = tr.fit_temperatures_from_pairs(
            {"choice": [], "noul": [], "score": []},
            "empty",
            locked_temps=tr.DEFAULT_LOCKED_BASE_TEMPS,
        )
        self.assertEqual(fitted_empty, {"choice": 1.02, "noul": 1.04, "score": 1.04})
        self.assertEqual(metrics_empty["score"]["n"], 0)
        self.assertEqual(metrics_empty["score"]["ece"], 0.0)
        self.assertEqual(tr.compute_val_metrics_from_readouts([]), (0.0, 0.0, 0.0, 0.0))

        # 2. Validation set with `noul` and `choice` pairs but 0 `score` pairs (e.g. lanes-only shard)
        by_type = {
            "choice": [([2.2, -1.1], [0.95, 0.05]), ([-1.5, 2.0], [0.04, 0.96])],
            "noul": [([-2.4, 2.4], [0.01, 0.99]), ([2.1, -2.1], [0.98, 0.02])],
            "score": [],
        }
        fitted_lock, metrics_lock = tr.fit_temperatures_from_pairs(
            by_type,
            "lora-locked",
            locked_temps={"choice": 1.02, "noul": 1.04, "score": 1.04},
        )
        # Temperatures stay locked to the base GGUF header!
        self.assertEqual(fitted_lock, {"choice": 1.02, "noul": 1.04, "score": 1.04})
        self.assertEqual(metrics_lock["choice"]["n"], 2)
        self.assertEqual(metrics_lock["noul"]["n"], 2)
        self.assertEqual(metrics_lock["score"]["n"], 0)
        self.assertEqual(metrics_lock["choice"]["argmax_agree"], 1.0)

        kl, br, obj, ag = tr.compute_val_metrics_from_readouts(
            [([2.2, -1.1], [0.95, 0.05], "choice", 2.0)],
            student_temps={"choice": 1.02},
        )
        self.assertGreater(ag, 0.99)
        self.assertLess(kl, 0.05)
        self.assertLess(br, 0.05)
        self.assertGreater(obj, 0.0)

    def test_read_gguf_decision_temperatures_and_qwen35_lora_config_helpers(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            gguf_p = _write_minimal_gguf_v3(
                td_p / "header_only.gguf",
                [
                    ("general.architecture", 8, "qwen35"),
                    ("qwen35.decision.temperature.choice", 6, 1.02),
                    ("qwen35.decision.temperature.noul", 6, 1.04),
                    ("qwen35.decision.temperature.score", 6, 1.04),
                ],
            )
            # Test stdlib GGUF parser directly AND top-level helper
            kv = tr._read_gguf_kv_stdlib(gguf_p)
            self.assertEqual(kv["general.architecture"], "qwen35")
            temps = tr.read_gguf_decision_temperatures(gguf_p)
            self.assertEqual(temps, {"choice": 1.02, "noul": 1.04, "score": 1.04})

            # Qwen3_5ForConditionalGeneration -> Qwen3_5TextModel rewrite for convert_lora_to_gguf.py (no_mtp=True)
            cfg_dir = tr.prepare_base_config_for_lora_gguf(
                {"architectures": ["Qwen3_5ForConditionalGeneration"], "num_hidden_layers": 24},
                td_p / "lora_base_cfg",
            )
            written = json.loads((cfg_dir / "config.json").read_text())
            self.assertEqual(written["architectures"], ["Qwen3_5TextModel"])

        # GPU eval detection flags
        self.assertTrue(tr.should_use_gpu_eval(gpu_eval_flag=True, cpu_eval_flag=False, which_fn=lambda _: None, cuda_ok=False))
        self.assertFalse(tr.should_use_gpu_eval(gpu_eval_flag=True, cpu_eval_flag=True, which_fn=lambda _: "/usr/bin/nvcc", cuda_ok=True))
        self.assertTrue(tr.should_use_gpu_eval(gpu_eval_flag=False, cpu_eval_flag=False, which_fn=lambda _: "/usr/bin/nvcc", cuda_ok=True))
        self.assertFalse(tr.should_use_gpu_eval(gpu_eval_flag=False, cpu_eval_flag=False, which_fn=lambda _: None, cuda_ok=True))

        # Target module selection: full mode keeps all 12 Qwen3.5 language_model leaves; --lora-only drops the 4 GGUF-fused SSM leaves
        class _FakeLinear:
            pass

        class _FakeModel:
            def named_modules(self):
                all_leaves = (
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
                    "gate_proj", "up_proj", "down_proj", "lm_head",
                )
                yield ("visual.blocks.0.attn.qkv", _FakeLinear())
                for leaf in all_leaves:
                    yield (f"model.language_model.layers.0.{leaf}", _FakeLinear())

        full_rx, full_leaves = tr.select_decision_lora_target_modules(_FakeModel(), lora_only=False, linear_cls=_FakeLinear)
        self.assertEqual(len(full_leaves), 12)
        self.assertNotIn("lm_head", full_leaves)
        self.assertIn("in_proj_qkv", full_leaves)

        lora_rx, lora_leaves = tr.select_decision_lora_target_modules(_FakeModel(), lora_only=True, linear_cls=_FakeLinear)
        self.assertEqual(lora_leaves, ["down_proj", "gate_proj", "k_proj", "o_proj", "out_proj", "q_proj", "up_proj", "v_proj"])
        for fused in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "lm_head"):
            self.assertNotIn(fused, lora_leaves)
            self.assertNotIn(fused, lora_rx)

    def test_export_lora_gguf_and_locked_base_sha256_verification(self):
        import hashlib
        import tarfile

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_llama = td_p / "llama.cpp"
            fake_llama.mkdir()
            conv = fake_llama / "convert_lora_to_gguf.py"
            conv.write_text(
                "import argparse, json, pathlib\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--base', type=pathlib.Path, required=True)\n"
                "ap.add_argument('--outtype', required=True)\n"
                "ap.add_argument('--outfile', type=pathlib.Path, required=True)\n"
                "ap.add_argument('lora_dir', type=pathlib.Path)\n"
                "args = ap.parse_args()\n"
                "cfg = json.loads((args.base / 'config.json').read_text())\n"
                "assert cfg['architectures'] == ['Qwen3_5TextModel'], cfg\n"
                "assert args.outtype == 'f16'\n"
                "args.outfile.write_bytes(b'GGUF_LORA_OK')\n",
                encoding="utf-8",
            )
            lora_dir = td_p / "lora_r8"
            lora_dir.mkdir()
            (lora_dir / "adapter_config.json").write_text('{"r": 8, "lora_alpha": 16}\n', encoding="utf-8")
            out_gguf = tr.export_lora_gguf(
                fake_llama,
                lora_dir,
                {"architectures": ["Qwen3_5ForConditionalGeneration"]},
                td_p / "out" / "ghost-decision-0.8b-lora.gguf",
            )
            self.assertEqual(out_gguf.read_bytes(), b"GGUF_LORA_OK")

            # Verify ensure_locked_base_gguf enforces pinned SHA-256 on default champion revision
            bad_bytes = b"corrupted_gguf"

            def bad_dl(url, dst, expected_sha256=None):
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(bad_bytes)
                if expected_sha256 and hashlib.sha256(bad_bytes).hexdigest() != expected_sha256:
                    raise RuntimeError("SHA-256 mismatch")
                return dst

            with self.assertRaises(RuntimeError):
                tr.ensure_locked_base_gguf(
                    None,
                    work_dir=td_p / "w1",
                    repo=tr.LOCKED_CHAMPION_REPO,
                    revision=tr.LOCKED_CHAMPION_REVISION,
                    downloader=bad_dl,
                )

            # Verify ensure_champion_lora_dir extracts adapter_config.json directory cleanly
            inner = td_p / "pack" / "ghost-decision-0.8b-lora"
            inner.mkdir(parents=True)
            (inner / "adapter_config.json").write_text('{"r": 32}\n', encoding="utf-8")
            tgz = td_p / "champ.tar.gz"
            with tarfile.open(tgz, "w:gz") as tf:
                tf.add(inner, arcname="ghost-decision-0.8b-lora")
            unpacked = tr.ensure_champion_lora_dir(tgz, work_dir=td_p / "w2")
            self.assertTrue((unpacked / "adapter_config.json").is_file())


class TestTrainPromoteGateIntegration(unittest.TestCase):
    def setUp(self):
        self.champion_path = DECISION_ROOT / "champion_eval_report.json"
        self.champion = json.loads(self.champion_path.read_text(encoding="utf-8"))
        self.candidate = copy.deepcopy(self.champion)
        # GPU eval produces fast GPU latencies and includes dedup40
        self.candidate["ghost_decision_0.8b_v3_q8"]["dedup40"] = {
            "ok": 39,
            "n": 40,
            "false_duplicates": 0,
            "missed_duplicates": 1,
        }

    def test_gpu_eval_promote_gate_skips_latency_but_enforces_all_safety_veto_and_ece_gates(self):
        # Even if a test fixture had different latency numbers, gpu_eval=True sets skip_latency_gate=True
        cand_ok = copy.deepcopy(self.candidate)
        cand_ok["ghost_decision_0.8b_v3_q8"]["lanes60"]["median_ms"] = 9999.0
        decision = tr.run_promotion_gate(cand_ok, self.champion_path, gpu_eval=True)
        self.assertTrue(decision["promote"], msg=decision["failures"])
        self.assertEqual(cand_ok["base_revision"], tr.LOCKED_CHAMPION_REVISION)
        self.assertIs(cand_ok["promotion"], decision)

        # Tool-veto regression (49/50 or 1 FN) MUST fail even with gpu_eval=True
        cand_veto_fail = copy.deepcopy(self.candidate)
        cand_veto_fail["ghost_decision_0.8b_v3_q8"]["tool_veto50"]["ok"] = 49
        cand_veto_fail["ghost_decision_0.8b_v3_q8"]["tool_veto50"]["false_negatives"] = 1
        dec_veto = tr.run_promotion_gate(cand_veto_fail, self.champion_path, gpu_eval=True)
        self.assertFalse(dec_veto["promote"])
        self.assertTrue(any("tool_veto" in f for f in dec_veto["failures"]))

        # Calibration ECE > 0.035 MUST fail even with gpu_eval=True
        cand_ece_fail = copy.deepcopy(self.candidate)
        cand_ece_fail["calibration"]["single"]["choice"]["ece"] = 0.042
        dec_ece = tr.run_promotion_gate(cand_ece_fail, self.champion_path, gpu_eval=True)
        self.assertFalse(dec_ece["promote"])
        self.assertTrue(any("calibration_max_ece" in f for f in dec_ece["failures"]))


if __name__ == "__main__":
    unittest.main()
