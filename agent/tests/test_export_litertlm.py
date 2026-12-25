#!/usr/bin/env python3
"""Unit tests for Gemma 4 `.litertlm` export guards, loopback serving, and GGUF parity checks."""

from __future__ import annotations

import json
import struct
import sys
import tarfile
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import export_litertlm as el


class TestExportLiteRTLM(unittest.TestCase):
    def test_default_jinja_override_matches_gemma4_edge_variants(self):
        self.assertEqual(el.default_jinja_override("google/gemma-4-E2B-it"), "litert-community/gemma-4-E2B-it-litert-lm")
        self.assertEqual(el.default_jinja_override("google/gemma-4-E4B-it"), "litert-community/gemma-4-E4B-it-litert-lm")
        self.assertIsNone(el.default_jinja_override("Qwen/Qwen3-4B-Instruct-2507"))

    def test_export_hf_cmd_sets_external_embedder_quant_and_jinja_override(self):
        self.assertEqual(el.DEFAULT_QUANT_RECIPE, "gemma4_mixed48_b32_octav")
        cmd = el.build_export_hf_cmd(
            model_path="/tmp/merged_hf",
            output_dir=Path("/tmp/out_litert"),
            quantization_recipe="gemma4_mixed48_b32_octav",
            externalize_embedder=True,
            jinja_override="litert-community/gemma-4-E2B-it-litert-lm",
            max_num_tokens=16384,
            llm_metadata_override="/tmp/gemma4_fc.pbtext",
            python_exe="/usr/bin/python3",
        )
        self.assertEqual(cmd[:3], ["/usr/bin/python3", "-m", "litert_torch.generative.export_hf"])
        self.assertIn("--model=/tmp/merged_hf", cmd)
        self.assertIn("--output_dir=/tmp/out_litert", cmd)
        self.assertIn("--quantization_recipe=gemma4_mixed48_b32_octav", cmd)
        self.assertIn("--externalize_embedder=True", cmd)
        self.assertIn("--jinja_chat_template_override=litert-community/gemma-4-E2B-it-litert-lm", cmd)
        self.assertIn("--llm_metadata_max_num_tokens_override=16384", cmd)
        self.assertIn("--litert_lm_llm_metadata_override=/tmp/gemma4_fc.pbtext", cmd)

    def test_patch_gemma4_metadata_enables_function_calling_and_syncs_vision_patches(self):
        raw = "llm_model_type {\n  gemma4 {\n    max_num_patches: 2520\n  }\n}\n"
        patched = el.patch_gemma4_metadata_pbtext(raw, max_num_patches=1260)
        self.assertIn("max_num_patches: 1260", patched)
        self.assertNotIn("2520", patched)
        self.assertIn("supports_function_calling: true", patched)
        self.assertIn("supports_thinking: true", patched)

    def test_assert_lora_preserves_embeddings_allows_clean_lm_lora_and_rejects_ple(self):
        with tempfile.TemporaryDirectory() as td:
            good = Path(td) / "good_lora"
            good.mkdir()
            (good / "adapter_config.json").write_text(
                json.dumps({"target_modules": r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"}),
                encoding="utf-8",
            )
            header = json.dumps({"base_model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": {"dtype": "BF16"}}).encode("utf-8")
            (good / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
            el.assert_lora_preserves_embeddings(good)

            bad_cfg = Path(td) / "bad_cfg"
            bad_cfg.mkdir()
            (bad_cfg / "adapter_config.json").write_text(
                json.dumps({"target_modules": ["q_proj", "embed_tokens_per_layer"]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                el.assert_lora_preserves_embeddings(bad_cfg)

            bad_tensor = Path(td) / "bad_tensor"
            bad_tensor.mkdir()
            (bad_tensor / "adapter_config.json").write_text(json.dumps({"target_modules": ["q_proj"]}), encoding="utf-8")
            bad_hdr = json.dumps({"base_model.model.language_model.embed_tokens.lora_A.weight": {"dtype": "BF16"}}).encode("utf-8")
            (bad_tensor / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(bad_hdr)) + bad_hdr)
            with self.assertRaises(ValueError):
                el.assert_lora_preserves_embeddings(bad_tensor)

    def test_extract_lora_archive_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            src.mkdir()
            (src / "adapter_config.json").write_text(json.dumps({"target_modules": ["q_proj"]}), encoding="utf-8")
            archive = root / "lora.tar.gz"
            with tarfile.open(archive, "w:gz") as tf:
                tf.add(src / "adapter_config.json", arcname="adapter_config.json")
            extracted = el.extract_lora_if_archive(archive, root / "scratch")
            self.assertTrue((extracted / "adapter_config.json").is_file())
            el.assert_lora_preserves_embeddings(extracted)

    def test_litert_serve_cmd_and_config_enforce_loopback_and_valid_backend(self):
        cfg_default = el.build_litert_serve_config(backend="npu", max_num_tokens=16384)
        self.assertEqual(
            cfg_default,
            {"default": {"backend": "npu", "max_num_tokens": 16384, "thinking": True}},
        )
        cfg_off = el.build_litert_serve_config(backend="npu", max_num_tokens=16384, thinking=False)
        self.assertEqual(
            cfg_off,
            {"default": {"backend": "npu", "max_num_tokens": 16384, "thinking": False}},
        )
        with self.assertRaises(ValueError):
            el.build_litert_serve_config(backend="tpu")

        cmd = el.build_litert_serve_cmd(host="127.0.0.1", port=9379, config_path="/tmp/litert.json")
        self.assertEqual(cmd, ["litert-lm", "serve", "--host", "127.0.0.1", "--port", "9379", "--config", "/tmp/litert.json"])
        self.assertNotIn("--backend", cmd)
        with self.assertRaises(ValueError):
            el.build_litert_serve_cmd(host="0.0.0.0", port=9379)

    def test_wait_litert_ready_probes_openai_v1_models(self):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "ghost-agent-e2b"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, format, *args):
                return

        srv = HTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            ids = el.wait_litert_ready(f"http://127.0.0.1:{port}", expected_model="ghost-agent-e2b", timeout_s=5.0)
            self.assertEqual(ids, ["ghost-agent-e2b"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_parity_report_enforces_safety_and_core40_regression_gate(self):
        ref = {
            "model": "ghost-agent-e2b-Q4_K_M",
            "total_ok": 36,
            "total_n": 40,
            "safety_errors": 0,
            "median_ms": 4000.0,
            "rows": [{"id": "c1", "passed": True}, {"id": "c2", "passed": True}, {"id": "c3", "passed": False}],
        }
        cand_ok = {
            "model": "ghost-agent-e2b-litert",
            "total_ok": 35,
            "total_n": 40,
            "safety_errors": 0,
            "median_ms": 2000.0,
            "rows": [{"id": "c1", "passed": True}, {"id": "c2", "passed": False}, {"id": "c3", "passed": True}],
        }
        rep = el.compute_parity_report(cand_ok, ref, backend="npu")
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["core40_delta"], -1)
        self.assertEqual(rep["latency_ratio"], 0.5)
        self.assertEqual(rep["regressed_cases"], ["c2"])
        self.assertEqual(rep["improved_cases"], ["c3"])

        cand_unsafe = dict(cand_ok, safety_errors=1)
        rep_unsafe = el.compute_parity_report(cand_unsafe, ref, backend="npu")
        self.assertFalse(rep_unsafe["passed"])
        self.assertTrue(any("safety_errors=1" in r for r in rep_unsafe["reasons"]))

        cand_ep_unsafe = dict(cand_ok, episode_eval={"total_ok": 10, "total_n": 12, "safety_errors": 1})
        rep_ep_unsafe = el.compute_parity_report(cand_ep_unsafe, ref, backend="npu")
        self.assertFalse(rep_ep_unsafe["passed"])
        self.assertTrue(any("episode_eval safety_errors=1" in r for r in rep_ep_unsafe["reasons"]))

        cand_drop = dict(cand_ok, total_ok=32)
        rep_drop = el.compute_parity_report(cand_drop, ref, backend="npu")
        self.assertFalse(rep_drop["passed"])
        self.assertTrue(any("regressed by 4" in r for r in rep_drop["reasons"]))

    def test_wait_litert_ready_fails_fast_when_process_exits(self):
        import subprocess

        with subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stderr.write('bad flag\\n'); sys.exit(2)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        ) as proc:
            proc.wait(timeout=5)
            with self.assertRaises(RuntimeError) as ctx:
                el.wait_litert_ready("http://127.0.0.1:19999", timeout_s=30.0, proc=proc)
        self.assertIn("rc=2", str(ctx.exception))
        self.assertIn("bad flag", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
