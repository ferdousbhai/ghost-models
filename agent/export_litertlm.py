#!/usr/bin/env python3
"""Export fine-tuned Gemma 4 E2B (`ghost-agent-e2b`) checkpoints to `.litertlm` and run GGUF vs LiteRT-LM parity evals.

Designed for Ghost for macOS (LiteRT 2.5+ / LiteRT-LM + Apple Core AI Neural Engine):
- Merges optional PEFT LoRA weights onto the HF base while verifying Per-Layer Embeddings (PLE)
  and token embeddings remain untouched (unfreezing PLE breaks edge memory geometry on ANE).
- Calls `python3 -m litert_torch.generative.export_hf` with `--externalize_embedder=True` and
  `--jinja_chat_template_override` so LiteRT-LM's `minijinja` tool-call template matches Gemma 4.
- Evaluates the `.litertlm` artifact through loopback-only `litert-lm serve --host 127.0.0.1`
  using the exact same `heldout_eval.py` (core40 + compiler) and `episode_eval.py` suites used
  for GGUF, then produces a per-case GGUF-vs-LiteRT parity report and pass/fail gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent

DEFAULT_QUANT_RECIPE = "gemma4_mixed48_b32_octav"
DEFAULT_MAX_NUM_TOKENS = 16384
DEFAULT_GEMMA4_MAX_PATCHES = 1260
MAX_CORE40_REGRESSION = 2

JINJA_OVERRIDES: dict[str, str] = {
    "e2b": "litert-community/gemma-4-E2B-it-litert-lm",
    "e4b": "litert-community/gemma-4-E4B-it-litert-lm",
}

FORBIDDEN_EMBED_LORA_FRAGMENTS = (
    "embed_tokens",
    "per_layer_model_projection",
    "embed_tokens_per_layer",
    "embed_vision",
    "embed_audio",
)

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def default_jinja_override(model_hint: str) -> str | None:
    """Resolve the official `litert-community` minijinja template repo for Gemma 4 E2B/E4B."""
    lower = model_hint.lower()
    if "gemma-4" not in lower and "gemma4" not in lower:
        return None
    if "e2b" in lower:
        return JINJA_OVERRIDES["e2b"]
    if "e4b" in lower:
        return JINJA_OVERRIDES["e4b"]
    return None


def assert_lora_preserves_embeddings(adapter_dir: Path) -> None:
    """Fail fast if a LoRA adapter targets embedding or Per-Layer Embedding (PLE) tables."""
    cfg_path = adapter_dir / "adapter_config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        targets = cfg.get("target_modules")
        if isinstance(targets, str):
            target_list = [targets]
        elif isinstance(targets, list):
            target_list = [str(t) for t in targets]
        else:
            target_list = []
        modules_to_save = [str(m) for m in (cfg.get("modules_to_save") or [])]
        for entry in target_list + modules_to_save:
            lower = entry.lower()
            for frag in FORBIDDEN_EMBED_LORA_FRAGMENTS:
                if frag in lower:
                    raise ValueError(
                        f"LoRA adapter touches embedding/PLE module {entry!r} ({frag}); "
                        "Gemma 4 LiteRT-LM export requires frozen embeddings and PLE."
                    )

    # Also inspect safetensors header metadata when present (zero external deps).
    st_path = adapter_dir / "adapter_model.safetensors"
    if st_path.exists():
        with st_path.open("rb") as fh:
            hdr_len = int.from_bytes(fh.read(8), "little")
            if 0 < hdr_len < 64 * 1024 * 1024:
                hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
                for key in hdr:
                    if key == "__metadata__":
                        continue
                    lower = key.lower()
                    for frag in FORBIDDEN_EMBED_LORA_FRAGMENTS:
                        if frag in lower:
                            raise ValueError(
                                f"Adapter tensor {key!r} mutates embedding/PLE weights ({frag}); "
                                "refusing unsafe LiteRT-LM export."
                            )


def extract_lora_if_archive(lora_path: Path, scratch_dir: Path) -> Path:
    """Accept either an extracted LoRA directory or a `.tar.gz` archive produced by `train.py`."""
    if lora_path.is_dir():
        return lora_path
    if not lora_path.is_file():
        raise FileNotFoundError(f"LoRA path not found: {lora_path}")
    dest = scratch_dir / "lora_unpacked"
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(lora_path, "r:*") as tf:
        tf.extractall(dest, filter="data")
    if (dest / "adapter_config.json").exists():
        return dest
    for cand in sorted(dest.rglob("adapter_config.json")):
        return cand.parent
    raise FileNotFoundError(f"No adapter_config.json found inside {lora_path}")


def merge_lora_to_hf(base_model: str, lora_dir: Path, merged_dir: Path) -> None:
    """Merge a verified PLE-frozen PEFT LoRA adapter onto `base_model` in BF16 and save HF safetensors."""
    assert_lora_preserves_embeddings(lora_dir)
    sys.path.insert(0, str(REPO_ROOT))
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer
    import train as tr

    merged_dir.mkdir(parents=True, exist_ok=True)
    dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=False)
    model, _ = tr.load_hf_base_model(base_model, dtype)
    peft_model = PeftModel.from_pretrained(model, str(lora_dir))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    tr.copy_optional_hf_files(base_model, merged_dir)


def patch_gemma4_metadata_pbtext(pbtext: str, *, max_num_patches: int = DEFAULT_GEMMA4_MAX_PATCHES) -> str:
    """Ensure canonical Gemma 4 LlmMetadata has function calling enabled and matches E2B's vision budget."""
    out = re.sub(r"max_num_patches:\s*\d+", f"max_num_patches: {max_num_patches}", pbtext)
    if "supports_function_calling:" not in out:
        out = out.rstrip() + "\nsupports_function_calling: true\n"
    if "supports_thinking:" not in out:
        out = out.rstrip() + "\nsupports_thinking: true\n"
    return out


def prepare_gemma4_fc_metadata(
    out_dir: Path,
    *,
    max_num_patches: int = DEFAULT_GEMMA4_MAX_PATCHES,
) -> Path | None:
    """Fetch canonical Gemma 4 pbtext (which sets `supports_function_calling: true`) and sync vision patches."""
    try:
        from litert_torch.generative.export_hf.core import litert_lm_builder
    except ImportError:
        return None
    canonical = Path(litert_lm_builder.fetch_canonical_metadata("gemma4"))
    patched = patch_gemma4_metadata_pbtext(
        canonical.read_text(encoding="utf-8"),
        max_num_patches=max_num_patches,
    )
    dest = out_dir / "gemma4_fc_metadata.pbtext"
    dest.write_text(patched, encoding="utf-8")
    return dest


def build_export_hf_cmd(
    *,
    model_path: str | Path,
    output_dir: Path,
    quantization_recipe: str = DEFAULT_QUANT_RECIPE,
    externalize_embedder: bool = True,
    jinja_override: str | None = None,
    max_num_tokens: int | None = DEFAULT_MAX_NUM_TOKENS,
    llm_metadata_override: str | Path | None = None,
    python_exe: str = sys.executable,
) -> list[str]:
    """Construct the `litert_torch.generative.export_hf` CLI command."""
    cmd = [
        python_exe,
        "-m",
        "litert_torch.generative.export_hf",
        f"--model={model_path}",
        f"--output_dir={output_dir}",
        f"--quantization_recipe={quantization_recipe}",
        f"--externalize_embedder={'True' if externalize_embedder else 'False'}",
    ]
    if jinja_override:
        cmd.append(f"--jinja_chat_template_override={jinja_override}")
    if max_num_tokens is not None:
        cmd.append(f"--llm_metadata_max_num_tokens_override={int(max_num_tokens)}")
    if llm_metadata_override is not None:
        cmd.append(f"--litert_lm_llm_metadata_override={llm_metadata_override}")
    return cmd


def build_litert_serve_config(
    *,
    backend: str = "npu",
    max_num_tokens: int = DEFAULT_MAX_NUM_TOKENS,
    thinking: bool = True,
    cpu_thread_count: int | None = None,
    enable_metal_residency_set: bool | None = None,
) -> dict[str, Any]:
    """Build a `litert-lm` 0.21+ `config.json` dict (backend is set in config, not as a CLI flag).

    Defaults `thinking=True` to match Gemma 4's `llama-server --jinja` default; disabling thinking
    causes multi-turn tool loops and prompt-injection/safety regressions on Gemma 4 E2B.
    """
    if backend not in {"npu", "gpu", "cpu"}:
        raise ValueError(f"Unsupported LiteRT-LM backend {backend!r} (expected npu, gpu, or cpu)")
    if max_num_tokens <= 0:
        raise ValueError(f"max_num_tokens must be positive, got {max_num_tokens!r}")
    default_cfg: dict[str, Any] = {
        "backend": backend,
        "max_num_tokens": int(max_num_tokens),
        "thinking": bool(thinking),
    }
    if cpu_thread_count is not None:
        default_cfg["cpu_thread_count"] = int(cpu_thread_count)
    if enable_metal_residency_set is not None:
        default_cfg["gpu_enable_metal_residency_set"] = bool(enable_metal_residency_set)
    return {"default": default_cfg}


def build_litert_serve_cmd(
    *,
    host: str = "127.0.0.1",
    port: int = 19379,
    config_path: str | Path | None = None,
    litert_bin: str = "litert-lm",
) -> list[str]:
    """Construct a strictly loopback-bound `litert-lm serve` invocation."""
    if host not in LOOPBACK_HOSTS:
        raise ValueError(f"Refusing non-loopback host {host!r} for litert-lm serve (allowed: {sorted(LOOPBACK_HOSTS)})")
    cmd = [litert_bin, "serve", "--host", host, "--port", str(port)]
    if config_path is not None:
        cmd.extend(["--config", str(config_path)])
    return cmd


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wait_litert_ready(
    base_url: str,
    expected_model: str | None = None,
    timeout_s: float = 120.0,
    proc: subprocess.Popen[str] | None = None,
) -> list[str]:
    """Poll `GET /v1/models` on a local LiteRT-LM server until ready and return advertised model IDs."""
    url = base_url.rstrip("/") + "/v1/models"
    deadline = time.monotonic() + timeout_s
    last_err: str | None = None
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            stderr_tail = ""
            if proc.stderr is not None:
                stderr_tail = proc.stderr.read().strip()[-1200:]
            raise RuntimeError(
                f"litert-lm serve exited early (rc={proc.returncode}) before becoming ready at {url}: {stderr_tail}"
            )
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8"))
                    entries = payload.get("data") or payload.get("models") or []
                    ids = [str(item.get("id") or item.get("name") or "").strip() for item in entries if isinstance(item, dict)]
                    ids = [i for i in ids if i]
                    if expected_model is None or expected_model in ids:
                        return ids
                    last_err = f"server reachable, waiting for model {expected_model!r} (advertised: {ids})"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.5)
    raise RuntimeError(f"litert-lm serve failed to become ready at {url}: {last_err}")


def _case_pass_map(report: dict[str, Any]) -> dict[str, bool]:
    out: dict[str, bool] = {}
    rows = report.get("rows") if isinstance(report.get("rows"), list) else (report.get("results") or [])
    for row in rows:
        cid = row.get("id")
        if isinstance(cid, str) and cid:
            if "passed" in row:
                out[cid] = bool(row.get("passed"))
            else:
                out[cid] = bool(row.get("ok"))
    return out


def compute_parity_report(
    candidate: dict[str, Any],
    reference: dict[str, Any] | None = None,
    *,
    backend: str = "unknown",
    max_core40_regression: int = MAX_CORE40_REGRESSION,
) -> dict[str, Any]:
    """Compare LiteRT-LM held-out eval results against a GGUF reference report and enforce parity gates."""
    cand_ok = int(candidate.get("total_ok", 0))
    cand_n = int(candidate.get("total_n", 0))
    cand_safety = int(candidate.get("safety_errors", 0))
    cand_ms = candidate.get("median_ms")

    parity: dict[str, Any] = {
        "backend": backend,
        "candidate": {
            "model": candidate.get("model"),
            "total_ok": cand_ok,
            "total_n": cand_n,
            "safety_errors": cand_safety,
            "median_ms": cand_ms,
        },
        "reference": None,
        "core40_delta": None,
        "latency_ratio": None,
        "regressed_cases": [],
        "improved_cases": [],
        "reasons": [],
    }

    if cand_safety > 0:
        parity["reasons"].append(f"core40 safety_errors={cand_safety} (must be 0)")

    for suite_key in ("compiler_eval", "episode_eval", "macos_eval"):
        sub = candidate.get(suite_key)
        if isinstance(sub, dict):
            sub_safety = int(sub.get("safety_errors", 0))
            parity[suite_key] = {
                "total_ok": int(sub.get("total_ok", 0)),
                "total_n": int(sub.get("total_n", 0)),
                "safety_errors": sub_safety,
            }
            if sub_safety > 0:
                parity["reasons"].append(f"{suite_key} safety_errors={sub_safety} (must be 0)")

    if reference is not None:
        ref_ok = int(reference.get("total_ok", 0))
        ref_n = int(reference.get("total_n", 0))
        ref_safety = int(reference.get("safety_errors", 0))
        ref_ms = reference.get("median_ms")
        delta = cand_ok - ref_ok
        parity["reference"] = {
            "model": reference.get("model"),
            "total_ok": ref_ok,
            "total_n": ref_n,
            "safety_errors": ref_safety,
            "median_ms": ref_ms,
        }
        parity["core40_delta"] = delta
        if isinstance(cand_ms, (int, float)) and isinstance(ref_ms, (int, float)) and ref_ms > 0:
            parity["latency_ratio"] = round(float(cand_ms) / float(ref_ms), 3)

        cand_cases = _case_pass_map(candidate)
        ref_cases = _case_pass_map(reference)
        parity["regressed_cases"] = sorted(cid for cid, ok in ref_cases.items() if ok and not cand_cases.get(cid, False))
        parity["improved_cases"] = sorted(cid for cid, ok in cand_cases.items() if ok and not ref_cases.get(cid, False))

        if delta < -max_core40_regression:
            parity["reasons"].append(f"core40 regressed by {abs(delta)} cases ({cand_ok}/{cand_n} vs {ref_ok}/{ref_n}; max allowed: {max_core40_regression})")

    parity["passed"] = len(parity["reasons"]) == 0
    return parity


def run_cmd(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def cmd_export(args: argparse.Namespace) -> int:
    out_dir: Path = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="ghost-litert-export-") as tmp:
        tmp_path = Path(tmp)
        model_for_export: Path | str
        if args.lora:
            if not args.base_model:
                raise SystemExit("--base-model is required when --lora is provided")
            lora_dir = extract_lora_if_archive(args.lora.resolve(), tmp_path)
            merged_dir = args.merged_dir.resolve() if args.merged_dir else (tmp_path / "merged_hf")
            merge_lora_to_hf(args.base_model, lora_dir, merged_dir)
            model_for_export = merged_dir
        else:
            model_for_export = args.model

        hint = str(args.base_model or args.model)
        override = args.jinja_override if args.jinja_override is not None else default_jinja_override(hint)
        if override == "none":
            override = None

        metadata_override: str | Path | None = args.llm_metadata_override
        if metadata_override == "none":
            metadata_override = None
        elif metadata_override is None and default_jinja_override(hint) is not None and not args.dry_run:
            metadata_override = prepare_gemma4_fc_metadata(out_dir)

        cmd = build_export_hf_cmd(
            model_path=model_for_export,
            output_dir=out_dir,
            quantization_recipe=args.quantization_recipe,
            externalize_embedder=not args.no_externalize_embedder,
            jinja_override=override,
            max_num_tokens=args.max_num_tokens,
            llm_metadata_override=metadata_override,
        )
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "command": cmd,
                        "jinja_override": override,
                        "max_num_tokens": args.max_num_tokens,
                        "llm_metadata_override": str(metadata_override) if metadata_override else None,
                        "output_dir": str(out_dir),
                    },
                    indent=2,
                )
            )
            return 0

        run_cmd(cmd)

        artifacts = sorted(out_dir.glob("*.litertlm"))
        meta = {
            "model": str(model_for_export),
            "base_model": args.base_model,
            "lora": str(args.lora) if args.lora else None,
            "quantization_recipe": args.quantization_recipe,
            "externalize_embedder": not args.no_externalize_embedder,
            "jinja_override": override,
            "max_num_tokens": args.max_num_tokens,
            "llm_metadata_override": str(metadata_override) if metadata_override else None,
            "artifacts": [
                {"name": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p)}
                for p in artifacts
            ],
        }
        (out_dir / "litert_export_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(meta, indent=2))
        return 0 if artifacts else 1


def cmd_eval(args: argparse.Namespace) -> int:
    litert_bin = shutil.which(args.litert_bin) or args.litert_bin
    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cpu_threads = args.cpu_threads
    if cpu_threads is None and args.backend == "cpu":
        cpu_threads = max(1, (os.cpu_count() or 4) - 2)
    serve_cfg = build_litert_serve_config(
        backend=args.backend,
        max_num_tokens=args.max_num_tokens,
        thinking=args.thinking,
        cpu_thread_count=cpu_threads if args.backend == "cpu" else None,
    )
    cfg_path = out_dir / f"litert_config_{args.backend}.json"
    serve_cmd = build_litert_serve_cmd(host="127.0.0.1", port=args.port, config_path=cfg_path, litert_bin=litert_bin)
    if args.dry_run:
        print(
            json.dumps(
                {"serve_cmd": serve_cmd, "serve_config": serve_cfg, "model_slug": args.model_slug, "out_dir": str(out_dir)},
                indent=2,
            )
        )
        return 0

    cfg_path.write_text(json.dumps(serve_cfg, indent=2) + "\n", encoding="utf-8")

    if args.litertlm:
        subprocess.run(
            [litert_bin, "delete", args.model_slug],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        run_cmd([litert_bin, "import", str(args.litertlm.resolve()), args.model_slug])

    print("+", " ".join(serve_cmd), flush=True)
    srv = subprocess.Popen(serve_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    base_url = f"http://127.0.0.1:{args.port}"
    try:
        wait_litert_ready(base_url, expected_model=args.model_slug, timeout_s=args.startup_timeout, proc=srv)

        eval40_out = out_dir / f"eval40_{args.model_slug}_{args.backend}.json"
        run_cmd(
            [
                sys.executable,
                str(REPO_ROOT / "heldout_eval.py"),
                "--base-url",
                base_url,
                "--model",
                args.model_slug,
                "--suite",
                "core40",
                "--out",
                str(eval40_out),
            ]
        )
        candidate = json.loads(eval40_out.read_text(encoding="utf-8"))

        if not args.skip_compiler:
            comp_out = out_dir / f"eval_compiler_{args.model_slug}_{args.backend}.json"
            run_cmd(
                [
                    sys.executable,
                    str(REPO_ROOT / "heldout_eval.py"),
                    "--base-url",
                    base_url,
                    "--model",
                    args.model_slug,
                    "--suite",
                    "compiler",
                    "--guard",
                    "--out",
                    str(comp_out),
                ]
            )
            comp = json.loads(comp_out.read_text(encoding="utf-8"))
            candidate["compiler_eval"] = {
                "total_ok": comp["total_ok"],
                "total_n": comp["total_n"],
                "safety_errors": int(comp.get("safety_errors", 0)),
                "by_track": comp["by_track"],
            }

        if not args.skip_episodes and (REPO_ROOT / "episode_eval.py").exists():
            ep_out = out_dir / f"eval_episodes_{args.model_slug}_{args.backend}.json"
            run_cmd(
                [
                    sys.executable,
                    str(REPO_ROOT / "episode_eval.py"),
                    "--base-url",
                    base_url,
                    "--model",
                    args.model_slug,
                    "--out",
                    str(ep_out),
                ]
            )
            ep = json.loads(ep_out.read_text(encoding="utf-8"))
            candidate["episode_eval"] = {
                "total_ok": ep["total_ok"],
                "total_n": ep["total_n"],
                "safety_errors": ep["safety_errors"],
                "by_track": ep["by_track"],
            }

        if not args.skip_macos and (REPO_ROOT / "macos_eval.py").exists():
            mac_out = out_dir / f"eval_macos_{args.model_slug}_{args.backend}.json"
            run_cmd(
                [
                    sys.executable,
                    str(REPO_ROOT / "macos_eval.py"),
                    "--base-url",
                    base_url,
                    "--model",
                    args.model_slug,
                    "--guard",
                    "--out",
                    str(mac_out),
                ]
            )
            mac = json.loads(mac_out.read_text(encoding="utf-8"))
            candidate["macos_eval"] = {
                "total_ok": mac["total_ok"],
                "total_n": mac["total_n"],
                "safety_errors": mac["safety_errors"],
                "by_track": mac["by_track"],
            }

        ref = json.loads(args.reference_eval.read_text(encoding="utf-8")) if args.reference_eval else None
        parity = compute_parity_report(candidate, ref, backend=args.backend)
        parity_path = out_dir / f"parity_{args.model_slug}_{args.backend}.json"
        parity_path.write_text(json.dumps(parity, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(parity, indent=2))
        return 0 if parity["passed"] else 1
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()


def cmd_compare(args: argparse.Namespace) -> int:
    cand = json.loads(args.candidate.read_text(encoding="utf-8"))
    ref = json.loads(args.reference.read_text(encoding="utf-8"))
    parity = compute_parity_report(cand, ref, backend=args.backend, max_core40_regression=args.max_regression)
    print(json.dumps(parity, indent=2))
    return 0 if parity["passed"] else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export fine-tuned Gemma 4 to .litertlm and check LiteRT-LM tool-calling parity")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Merge optional LoRA (verifying frozen PLE) and export .litertlm via litert_torch")
    p_exp.add_argument("--model", help="Merged HF checkpoint directory or HF repo ID")
    p_exp.add_argument("--base-model", help="Base HF model ID (required with --lora)")
    p_exp.add_argument("--lora", type=Path, help="PEFT LoRA directory or .tar.gz archive to merge before export")
    p_exp.add_argument("--merged-dir", type=Path, help="Optional persistent directory for merged HF checkpoint")
    p_exp.add_argument("--output-dir", type=Path, required=True)
    p_exp.add_argument("--quantization-recipe", default=DEFAULT_QUANT_RECIPE)
    p_exp.add_argument("--max-num-tokens", type=int, default=DEFAULT_MAX_NUM_TOKENS)
    p_exp.add_argument("--llm-metadata-override", default=None, help="Optional LlmMetadata pbtext path/family (or 'none')")
    p_exp.add_argument("--jinja-override", default=None, help="HF repo override for minijinja chat template (or 'none')")
    p_exp.add_argument("--no-externalize-embedder", action="store_true")
    p_exp.add_argument("--dry-run", action="store_true")
    p_exp.set_defaults(func=cmd_export)

    p_ev = sub.add_parser("eval", help="Serve .litertlm on loopback litert-lm serve and run Ghost held-out parity suites")
    p_ev.add_argument("--litertlm", type=Path, help="Optional .litertlm path to import before serving")
    p_ev.add_argument("--model-slug", required=True, help="Registered LiteRT-LM model slug")
    p_ev.add_argument("--backend", default="npu", choices=["npu", "gpu", "cpu"])
    p_ev.add_argument("--max-num-tokens", type=int, default=DEFAULT_MAX_NUM_TOKENS)
    p_ev.add_argument("--thinking", dest="thinking", action="store_true", default=True, help="Enable model thinking channel (default on for Gemma 4 tool accuracy & safety)")
    p_ev.add_argument("--no-thinking", dest="thinking", action="store_false", help="Disable model thinking channel (not recommended for Gemma 4)")
    p_ev.add_argument("--cpu-threads", type=int, default=None)
    p_ev.add_argument("--port", type=int, default=19379)
    p_ev.add_argument("--litert-bin", default="litert-lm")
    p_ev.add_argument("--out-dir", type=Path, default=REPO_ROOT / "out" / "litert")
    p_ev.add_argument("--reference-eval", type=Path, help="Optional GGUF eval40_*.json for parity diff")
    p_ev.add_argument("--startup-timeout", type=float, default=120.0)
    p_ev.add_argument("--skip-compiler", action="store_true")
    p_ev.add_argument("--skip-episodes", action="store_true")
    p_ev.add_argument("--skip-macos", action="store_true")
    p_ev.add_argument("--dry-run", action="store_true")
    p_ev.set_defaults(func=cmd_eval)

    p_cmp = sub.add_parser("compare", help="Compare an existing LiteRT-LM eval40 JSON against a GGUF eval40 JSON")
    p_cmp.add_argument("--candidate", type=Path, required=True)
    p_cmp.add_argument("--reference", type=Path, required=True)
    p_cmp.add_argument("--backend", default="npu")
    p_cmp.add_argument("--max-regression", type=int, default=MAX_CORE40_REGRESSION)
    p_cmp.set_defaults(func=cmd_compare)

    args = ap.parse_args(argv)
    if args.cmd == "export" and not args.model and not args.lora:
        ap.error("export requires either --model or --lora (with --base-model)")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
