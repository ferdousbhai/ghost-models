#!/usr/bin/env python3
"""BF16 LoRA fine-tuner & GGUF exporter (Q4_K_M + frozen mmproj) for `ghost-agent-e2b` (`google/gemma-4-E2B-it`).

Designed for Colab L4 / GCP L4 (24 GB VRAM) or any local CUDA GPU:
- Assistant-turn-only loss masking (never wastes capacity predicting system/user/tool text)
- Native Hugging Face `apply_chat_template(..., tools=LOCAL_TOOLS)` for byte-exact `llama-server --jinja` parity
- LoRA (r=32, alpha=64) across language_model attention + MLP projections with gradient checkpointing (vision/audio/PLE frozen)
- Merges weights, converts to BF16 GGUF via CPU-only `llama.cpp`, quantizes to `Q4_K_M` (~3.17 GiB)
  with optional frozen `F16` `mmproj` (~940 MiB), and evaluates the held-out suites on `llama-server --jinja`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
import schema as sc

DEFAULT_BASE_MODEL = "google/gemma-4-E2B-it"


def _extract_ids(out: Any) -> list[int]:
    if isinstance(out, Mapping) or hasattr(out, "input_ids"):
        ids = out["input_ids"]
    else:
        ids = out
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def build_assistant_only_example(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] = sc.LOCAL_TOOLS,
    max_seq_len: int = 4096,
) -> dict[str, list[int]] | None:
    """Tokenize a ChatML trajectory and mask every non-assistant token label to -100.

    Uses cumulative prefix tokenization on `apply_chat_template` so masking stays exact
    across Qwen3, Qwen3.5, and Gemma 4 templates without hardcoded special-token regexes.
    """
    full_ids = _extract_ids(
        tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=True,
            add_generation_prompt=False,
        )
    )
    if len(full_ids) > max_seq_len:
        full_ids = full_ids[:max_seq_len]
    if len(full_ids) < 8:
        return None

    labels = [-100] * len(full_ids)
    for idx, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        prefix_msgs = messages[:idx]
        start_ids = _extract_ids(
            tokenizer.apply_chat_template(
                prefix_msgs,
                tools=tools,
                tokenize=True,
                add_generation_prompt=True,
            )
        )
        end_ids = _extract_ids(
            tokenizer.apply_chat_template(
                messages[: idx + 1],
                tools=tools,
                tokenize=True,
                add_generation_prompt=False,
            )
        )

        start = min(len(start_ids), len(full_ids))
        end = min(len(end_ids), len(full_ids))
        for pos in range(start, end):
            labels[pos] = full_ids[pos]

    if not any(v != -100 for v in labels):
        return None
    return {"input_ids": list(full_ids), "labels": labels}


def compute_masked_lm_loss(model: Any, ids: Any, lbl: Any, *, chunk_size: int = 256) -> tuple[Any, int]:
    """Compute exact assistant-only cross-entropy by projecting `lm_head` ONLY on unmasked positions.

    Passes 1D `logits_to_keep=valid_pos` into `model(...)` so Gemma 4's `final_logit_softcapping`
    runs natively on only the ~30% assistant tokens, then sums FP32 cross-entropy in 256-token
    chunks (~256 MiB peak instead of 3.5+ GiB for 262k vocab). Mathematically identical to
    `model(input_ids=ids, labels=lbl).loss`.
    """
    import torch
    import torch.nn.functional as F

    shift_labels = lbl[:, 1:]
    valid_pos = (shift_labels != -100).nonzero(as_tuple=True)[1]
    n_tok = int(valid_pos.numel())
    if n_tok == 0:
        return ids.new_zeros((), dtype=torch.float32), 0
    target_ids = shift_labels[0, valid_pos]
    out = model(input_ids=ids, logits_to_keep=valid_pos)
    logits = out.logits[0]
    total = logits.new_zeros((), dtype=torch.float32)
    for start in range(0, n_tok, chunk_size):
        end = start + chunk_size
        total = total + F.cross_entropy(logits[start:end].float(), target_ids[start:end], reduction="sum")
    return total / float(n_tok), n_tok


def select_lora_target_modules(is_multimodal: bool) -> str | list[str]:
    """Scope LoRA to `language_model` on multimodal bases (Gemma 4 / Qwen3.5) so vision/audio towers stay frozen."""
    if is_multimodal:
        return r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
    return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_hf_base_model(base_model: str, compute_dtype: Any) -> tuple[Any, bool]:
    """Load either a pure causal LM or a multimodal ConditionalGeneration model (e.g. Gemma 4 E2B)."""
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(base_model, trust_remote_code=False)
    archs = list(getattr(cfg, "architectures", None) or [])
    is_multimodal = any("ConditionalGeneration" in a for a in archs) or hasattr(cfg, "vision_config") or hasattr(cfg, "audio_config")
    loaders: list[Any] = []
    if is_multimodal:
        for attr in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText"):
            cls = getattr(transformers, attr, None)
            if cls is not None:
                loaders.append(cls)
        for arch in archs:
            cls = getattr(transformers, arch, None)
            if cls is not None:
                loaders.append(cls)
    loaders.append(AutoModelForCausalLM)

    last_err: Exception | None = None
    for cls in loaders:
        for attn in ("sdpa", "eager"):
            try:
                kwargs: dict[str, Any] = {
                    "dtype": compute_dtype,
                    "device_map": "auto",
                    "attn_implementation": attn,
                    "use_kernels": False,
                }
                try:
                    model = cls.from_pretrained(base_model, **kwargs)
                except TypeError:
                    kwargs.pop("use_kernels", None)
                    model = cls.from_pretrained(base_model, **kwargs)
                has_lm_sub = any("language_model" in n for n, _ in model.named_modules())
                return model, bool(is_multimodal and has_lm_sub)
            except Exception as e:
                last_err = e
                if attn == "sdpa" and "scaled_dot_product_attention" in str(e):
                    continue
                break
    raise RuntimeError(f"Failed to load {base_model} with {[c.__name__ for c in loaders]}: {last_err}")


def copy_optional_hf_files(base_model: str, target_dir: Path) -> None:
    """Preserve `chat_template.jinja` and multimodal processor configs for `convert_hf_to_gguf.py`."""
    from huggingface_hub import hf_hub_download

    for fn in ("chat_template.jinja", "processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json"):
        dest = target_dir / fn
        if dest.exists():
            continue
        try:
            src = hf_hub_download(repo_id=base_model, filename=fn)
            shutil.copy2(src, dest)
        except Exception:
            pass


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def wait_server_ready(url: str, timeout_s: int = 120) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.5)
    raise RuntimeError(f"llama-server failed to become ready at {url}")


def eval_gguf_on_llama_server(
    llama_dir: Path,
    build_dir: Path,
    gguf_path: Path,
    model_slug: str,
    eval_out: Path,
    port: int = 19931,
    compiler_out: Path | None = None,
    episodes_out: Path | None = None,
) -> dict[str, Any]:
    srv = subprocess.Popen(
        [
            str(build_dir / "bin" / "llama-server"),
            "-m",
            str(gguf_path),
            "--alias",
            model_slug,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            "8192",
            "--jinja",
            "-t",
            str(max(4, os.cpu_count() or 4)),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_server_ready(f"http://127.0.0.1:{port}")
        run_cmd(
            [
                sys.executable,
                str(REPO_ROOT / "heldout_eval.py"),
                "--base-url",
                f"http://127.0.0.1:{port}",
                "--model",
                model_slug,
                "--suite",
                "core40",
                "--out",
                str(eval_out),
            ]
        )
        res = json.loads(eval_out.read_text(encoding="utf-8"))
        if compiler_out is not None:
            run_cmd(
                [
                    sys.executable,
                    str(REPO_ROOT / "heldout_eval.py"),
                    "--base-url",
                    f"http://127.0.0.1:{port}",
                    "--model",
                    model_slug,
                    "--suite",
                    "compiler",
                    "--guard",
                    "--out",
                    str(compiler_out),
                ]
            )
            comp = json.loads(compiler_out.read_text(encoding="utf-8"))
            res["compiler_eval"] = {
                "total_ok": comp["total_ok"],
                "total_n": comp["total_n"],
                "by_track": comp["by_track"],
            }
        if episodes_out is not None and (REPO_ROOT / "episode_eval.py").exists():
            run_cmd(
                [
                    sys.executable,
                    str(REPO_ROOT / "episode_eval.py"),
                    "--base-url",
                    f"http://127.0.0.1:{port}",
                    "--model",
                    model_slug,
                    "--out",
                    str(episodes_out),
                ]
            )
            ep = json.loads(episodes_out.read_text(encoding="utf-8"))
            res["episode_eval"] = {
                "total_ok": ep["total_ok"],
                "total_n": ep["total_n"],
                "safety_errors": ep["safety_errors"],
                "by_track": ep["by_track"],
            }
        return res
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except subprocess.TimeoutExpired:
            srv.kill()


def ensure_llama_cpp(work_dir: Path) -> tuple[Path, Path]:
    llama_dir = work_dir / "llama.cpp"
    if not llama_dir.exists():
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)])
    build_dir = llama_dir / "build"
    if not (build_dir / "bin" / "llama-quantize").exists():
        run_cmd(
            [
                "cmake",
                "-B",
                str(build_dir),
                "-S",
                str(llama_dir),
                "-DGGML_CUDA=OFF",
                "-DLLAMA_CURL=OFF",
                "-DLLAMA_BUILD_TESTS=OFF",
                "-DLLAMA_BUILD_EXAMPLES=OFF",
                "-DLLAMA_BUILD_SERVER=ON",
            ]
        )
        run_cmd(["cmake", "--build", str(build_dir), "--target", "llama-quantize", "llama-server", "-j"])
    return llama_dir, build_dir


def export_mmproj_gguf(
    llama_dir: Path,
    merged_dir: Path,
    out_dir: Path,
    model_slug: str,
    mmproj_outtype: str = "f16",
) -> Path | None:
    """Export the frozen Vision + Audio multimodal projector (`mmproj`) GGUF when supported."""
    mmproj_path = out_dir / f"mmproj-{model_slug}-{mmproj_outtype.upper()}.gguf"
    cmd = [
        sys.executable,
        str(llama_dir / "convert_hf_to_gguf.py"),
        str(merged_dir),
        "--mmproj",
        "--outfile",
        str(mmproj_path),
        "--outtype",
        mmproj_outtype,
    ]
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode == 0 and mmproj_path.exists():
        print(f"Exported frozen mmproj: {mmproj_path} ({mmproj_path.stat().st_size / (1024**2):.1f} MiB)", flush=True)
        return mmproj_path
    # Some llama.cpp versions auto-prefix `mmproj-` even when outfile is specified.
    for cand in sorted(out_dir.glob(f"*mmproj*{model_slug}*.gguf")):
        if cand != mmproj_path:
            cand.rename(mmproj_path)
            return mmproj_path
    print(f"[warn] mmproj export skipped or unsupported (rc={proc.returncode})", flush=True)
    return None


def export_and_eval_gguf(
    merged_dir: Path,
    work_dir: Path,
    out_dir: Path,
    model_slug: str,
    quants: list[str],
    skip_eval: bool = False,
    outtype: str = "bf16",
    export_mmproj: bool = False,
    mmproj_outtype: str = "f16",
    is_multimodal: bool = False,
) -> tuple[dict[str, Any], Path | None]:
    llama_dir, build_dir = ensure_llama_cpp(work_dir)
    mmproj_path: Path | None = None
    if export_mmproj and is_multimodal:
        mmproj_path = export_mmproj_gguf(llama_dir, merged_dir, out_dir, model_slug, mmproj_outtype=mmproj_outtype)

    base_gguf = work_dir / f"{model_slug}-{outtype}.gguf"
    run_cmd([sys.executable, str(llama_dir / "convert_hf_to_gguf.py"), str(merged_dir), "--outfile", str(base_gguf), "--outtype", outtype])

    eval_results: dict[str, Any] = {}
    for q in quants:
        q_path = out_dir / f"{model_slug}-{q}.gguf"
        run_cmd([str(build_dir / "bin" / "llama-quantize"), str(base_gguf), str(q_path), q])
        if skip_eval:
            continue
        eval_out = out_dir / f"eval40_{model_slug}_{q}.json"
        compiler_out = out_dir / f"eval_compiler_{model_slug}_{q}.json"
        episodes_out = out_dir / f"eval_episodes_{model_slug}_{q}.json"
        eval_results[q] = eval_gguf_on_llama_server(
            llama_dir,
            build_dir,
            q_path,
            model_slug,
            eval_out,
            compiler_out=compiler_out,
            episodes_out=episodes_out,
        )

    base_gguf.unlink(missing_ok=True)
    return eval_results, mmproj_path


def train_main(args: argparse.Namespace) -> int:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    gguf_outtype = "bf16" if use_bf16 else "f16"
    print(f"Loading base model: {args.base_model} (dtype={compute_dtype})", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    def load_split(path: Path) -> list[dict[str, list[int]]]:
        exs = []
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            ex = build_assistant_only_example(tokenizer, row["messages"], max_seq_len=args.max_seq_len)
            if ex is not None:
                exs.append(ex)
        return exs

    train_exs = load_split(args.data_dir / "train.jsonl")
    val_exs = load_split(args.data_dir / "val.jsonl")
    unmasked = sum(sum(1 for v in ex["labels"] if v != -100) for ex in train_exs)
    tot_toks = sum(len(ex["input_ids"]) for ex in train_exs)
    print(
        f"Tokenized train={len(train_exs)} val={len(val_exs)} "
        f"(assistant-only loss masked: {unmasked:,}/{tot_toks:,} tokens = {100.0 * unmasked / max(1, tot_toks):.1f}%)",
        flush=True,
    )
    if not train_exs:
        raise RuntimeError("No valid tokenized training examples")

    model, is_multimodal = load_hf_base_model(args.base_model, compute_dtype)
    print(f"Loaded {type(model).__name__} (is_multimodal={is_multimodal})", flush=True)

    # Optional untuned base-model Q4_K_M 40-case baseline before applying LoRA
    baseline_eval: dict[str, Any] | None = None
    if not args.skip_gguf and not args.skip_eval and not args.skip_baseline_eval:
        base_hf = args.work_dir / "base_hf"
        base_hf.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(base_hf, safe_serialization=True)
        tokenizer.save_pretrained(base_hf)
        copy_optional_hf_files(args.base_model, base_hf)
        llama_dir, build_dir = ensure_llama_cpp(args.work_dir)
        base_gguf = args.work_dir / f"baseline-{gguf_outtype}.gguf"
        base_q4 = args.work_dir / "baseline-Q4_K_M.gguf"
        run_cmd([sys.executable, str(llama_dir / "convert_hf_to_gguf.py"), str(base_hf), "--outfile", str(base_gguf), "--outtype", gguf_outtype])
        run_cmd([str(build_dir / "bin" / "llama-quantize"), str(base_gguf), str(base_q4), "Q4_K_M"])
        baseline_eval = eval_gguf_on_llama_server(llama_dir, build_dir, base_q4, "baseline-q4", out_dir / "eval40_baseline_Q4_K_M.json")
        base_gguf.unlink(missing_ok=True)
        base_q4.unlink(missing_ok=True)
        shutil.rmtree(base_hf, ignore_errors=True)
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if hasattr(model.config, "text_config") and hasattr(model.config.text_config, "use_cache"):
        model.config.text_config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=select_lora_target_modules(is_multimodal),
    )
    model = get_peft_model(model, lora_cfg)
    if is_multimodal and torch.cuda.is_available():
        # Vision/audio towers are 100% frozen and unused during text-only LoRA; offload to CPU RAM for VRAM headroom (Gemma 4 on L4).
        base_mod = model.get_base_model() if hasattr(model, "get_base_model") else model
        inner = getattr(base_mod, "model", base_mod)
        offloaded = []
        for attr in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
            sub = getattr(inner, attr, None)
            if sub is not None and not any(p.requires_grad for p in sub.parameters()):
                sub.to("cpu")
                offloaded.append(attr)
        if offloaded:
            torch.cuda.empty_cache()
            print(f"Offloaded frozen multimodal modules to CPU during LoRA training: {offloaded}", flush=True)
    if not use_bf16:
        # Keep trainable LoRA weights in FP32 so FP16 GradScaler never underflows small updates (T4).
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    model.print_trainable_parameters()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01, foreach=False)
    scaler = torch.amp.GradScaler("cuda", enabled=(torch.cuda.is_available() and not use_bf16))
    total_opt_steps = max(1, math.ceil(len(train_exs) / args.grad_accum) * args.epochs)
    warmup = max(1, int(total_opt_steps * 0.06))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_opt_steps - warmup))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    train_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def eval_val_loss() -> float:
        model.eval()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        tot_loss, tot_tok = 0.0, 0
        with torch.no_grad():
            for ex in val_exs:
                ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=train_device)
                lbl = torch.tensor([ex["labels"]], dtype=torch.long, device=train_device)
                with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=torch.cuda.is_available()):
                    ex_loss, n_tok = compute_masked_lm_loss(model, ids, lbl)
                tot_loss += float(ex_loss.item()) * n_tok
                tot_tok += n_tok
        model.train()
        return tot_loss / max(1, tot_tok)

    init_val = eval_val_loss()
    print(f"[init] val_nll={init_val:.4f}", flush=True)

    best_val = float("inf")
    best_lora_dir = out_dir / "best_lora"
    best_lora_state: dict[str, Any] = {}
    opt_step = 0
    t0 = time.monotonic()

    for ep in range(1, args.epochs + 1):
        random.shuffle(train_exs)
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        run_count = 0
        for i, ex in enumerate(train_exs, 1):
            ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=train_device)
            lbl = torch.tensor([ex["labels"]], dtype=torch.long, device=train_device)
            with torch.amp.autocast("cuda", dtype=compute_dtype, enabled=torch.cuda.is_available()):
                ex_loss, n_tok = compute_masked_lm_loss(model, ids, lbl)
                if n_tok == 0:
                    continue
                loss = ex_loss / args.grad_accum
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            run_loss += float(ex_loss.item())
            run_count += 1

            if i % args.grad_accum == 0 or i == len(train_exs):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 20 == 0:
                    vram = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
                    print(
                        f"[ep {ep}/{args.epochs} step {opt_step}/{total_opt_steps}] "
                        f"loss={run_loss / max(1, run_count):.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                        f"vram={vram:.1f}GiB ({time.monotonic() - t0:.0f}s)",
                        flush=True,
                    )
                    run_loss = 0.0
                    run_count = 0

        val_nll = eval_val_loss()
        print(f"[epoch {ep} done] val_nll={val_nll:.4f}", flush=True)
        if val_nll <= best_val:
            best_val = val_nll
            best_lora_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_lora_dir)
            tokenizer.save_pretrained(best_lora_dir)
            best_lora_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}

    # Restore best-val LoRA weights before archiving and merging
    if best_lora_state:
        model.load_state_dict(best_lora_state, strict=False)
    shutil.make_archive(str(out_dir / f"{args.slug}_lora"), "gztar", str(best_lora_dir))

    del optimizer, scheduler, scaler, best_lora_state
    try:
        from accelerate.hooks import remove_hook_from_module

        remove_hook_from_module(model, recurse=True)
    except Exception:
        pass
    model = model.to("cpu")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    merged_dir = args.work_dir / "merged_hf"
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    copy_optional_hf_files(args.base_model, merged_dir)
    del model, merged
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    eval_results: dict[str, Any] = {}
    mmproj_path: Path | None = None
    if not args.skip_gguf:
        quants = [q.strip() for q in args.quants.split(",") if q.strip()]
        eval_results, mmproj_path = export_and_eval_gguf(
            merged_dir,
            args.work_dir,
            out_dir,
            args.slug,
            quants,
            skip_eval=args.skip_eval,
            outtype=gguf_outtype,
            export_mmproj=args.export_mmproj,
            mmproj_outtype=args.mmproj_outtype,
            is_multimodal=is_multimodal,
        )

    report = {
        "base_model": args.base_model,
        "slug": args.slug,
        "epochs": args.epochs,
        "lr": args.lr,
        "mmproj_file": mmproj_path.name if mmproj_path else None,
        "train_examples": len(train_exs),
        "val_examples": len(val_exs),
        "init_val_nll": round(init_val, 4),
        "best_val_nll": round(best_val, 4),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "baseline_q4": (
            {"total_ok": baseline_eval["total_ok"], "total_n": baseline_eval["total_n"], "safety_errors": baseline_eval["safety_errors"], "median_ms": baseline_eval["median_ms"], "by_track": baseline_eval["by_track"]}
            if baseline_eval
            else None
        ),
        "evals": {
            q: {
                "total_ok": r["total_ok"],
                "total_n": r["total_n"],
                "safety_errors": r["safety_errors"],
                "median_ms": r["median_ms"],
                "by_track": r["by_track"],
                **({"compiler_eval": r["compiler_eval"]} if "compiler_eval" in r else {}),
                **({"episode_eval": r["episode_eval"]} if "episode_eval" in r else {}),
            }
            for q, r in eval_results.items()
        },
    }
    (out_dir / "training_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


def export_only_main(args: argparse.Namespace) -> int:
    """Convert an already-merged HF directory in a fresh Python process (zero leftover PyTorch RAM)."""
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = args.work_dir / "merged_hf"
    if not merged_dir.exists():
        raise FileNotFoundError(f"Missing merged_hf directory: {merged_dir}")
    quants = [q.strip() for q in args.quants.split(",") if q.strip()]
    cfg_path = merged_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    archs = list(cfg.get("architectures") or [])
    is_multimodal = any("ConditionalGeneration" in a for a in archs) or "vision_config" in cfg or "audio_config" in cfg
    eval_results, mmproj_path = export_and_eval_gguf(
        merged_dir,
        args.work_dir,
        out_dir,
        args.slug,
        quants,
        skip_eval=args.skip_eval,
        outtype=args.gguf_outtype,
        export_mmproj=args.export_mmproj,
        mmproj_outtype=args.mmproj_outtype,
        is_multimodal=is_multimodal,
    )
    report_path = out_dir / "training_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {
        "base_model": args.base_model,
        "slug": args.slug,
    }
    if mmproj_path:
        report["mmproj_file"] = mmproj_path.name
    report["evals"] = {
        q: {
            "total_ok": r["total_ok"],
            "total_n": r["total_n"],
            "safety_errors": r["safety_errors"],
            "median_ms": r["median_ms"],
            "by_track": r["by_track"],
            **({"compiler_eval": r["compiler_eval"]} if "compiler_eval" in r else {}),
            **({"episode_eval": r["episode_eval"]} if "episode_eval" in r else {}),
        }
        for q, r in eval_results.items()
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="BF16 LoRA fine-tuner & GGUF exporter for ghost-agent")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--slug", default="ghost-agent-e2b")
    ap.add_argument("--work-dir", type=Path, default=REPO_ROOT / "work")
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "out")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=7.0e-5)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--quants", default="Q4_K_M")
    ap.add_argument("--gguf-outtype", default="bf16", choices=["bf16", "f16"])
    ap.add_argument("--export-mmproj", action="store_true", help="Export frozen Vision+Audio mmproj GGUF on multimodal bases")
    ap.add_argument("--mmproj-outtype", default="f16", choices=["f16", "bf16", "f32", "q8_0"])
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--skip-gguf", action="store_true")
    ap.add_argument("--export-only", action="store_true", help="Skip training and export/eval existing work_dir/merged_hf")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-baseline-eval", action="store_true")
    args = ap.parse_args(argv)
    if args.export_only:
        return export_only_main(args)
    return train_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
