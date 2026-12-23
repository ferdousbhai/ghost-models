#!/usr/bin/env python3
"""BF16 LoRA fine-tuner & GGUF exporter (Q4_K_M + Q8_0) for `ghost-agent` (2B-4B).

Designed for Colab L4 (24 GB VRAM) or any local CUDA GPU:
- Assistant-turn-only loss masking (never wastes capacity predicting system/user/tool text)
- Native Hugging Face `apply_chat_template(..., tools=LOCAL_TOOLS)` for byte-exact `llama-server --jinja` parity
- LoRA (r=32, alpha=64) across attention + MLP projections with gradient checkpointing
- Merges weights, converts to BF16 GGUF via CPU-only `llama.cpp`, quantizes to `Q4_K_M` (~2.5 GB)
  and `Q8_0` (~4.2 GB), and evaluates the 40-case `heldout_eval.py` suite on `llama-server --jinja`
"""

from __future__ import annotations

import argparse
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

DEFAULT_BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"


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
                "-DLLAMA_BUILD_TESTS=OFF",
                "-DLLAMA_BUILD_EXAMPLES=OFF",
                "-DLLAMA_BUILD_SERVER=ON",
            ]
        )
        run_cmd(["cmake", "--build", str(build_dir), "--target", "llama-quantize", "llama-server", "-j"])
    return llama_dir, build_dir


def export_and_eval_gguf(
    merged_dir: Path,
    work_dir: Path,
    out_dir: Path,
    model_slug: str,
    quants: list[str],
    skip_eval: bool = False,
) -> dict[str, Any]:
    llama_dir, build_dir = ensure_llama_cpp(work_dir)
    bf16_gguf = work_dir / f"{model_slug}-bf16.gguf"
    run_cmd([sys.executable, str(llama_dir / "convert_hf_to_gguf.py"), str(merged_dir), "--outfile", str(bf16_gguf), "--outtype", "bf16"])

    eval_results: dict[str, Any] = {}
    for q in quants:
        q_path = out_dir / f"{model_slug}-{q}.gguf"
        run_cmd([str(build_dir / "bin" / "llama-quantize"), str(bf16_gguf), str(q_path), q])
        if skip_eval:
            continue
        eval_out = out_dir / f"eval40_{model_slug}_{q}.json"
        compiler_out = out_dir / f"eval_compiler_{model_slug}_{q}.json"
        eval_results[q] = eval_gguf_on_llama_server(llama_dir, build_dir, q_path, model_slug, eval_out, compiler_out=compiler_out)

    bf16_gguf.unlink(missing_ok=True)
    return eval_results


def train_main(args: argparse.Namespace) -> int:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading base model: {args.base_model}", flush=True)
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

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )

    # Optional untuned base-model Q4_K_M 40-case baseline before applying LoRA
    baseline_eval: dict[str, Any] | None = None
    if not args.skip_gguf and not args.skip_eval and not args.skip_baseline_eval:
        base_hf = args.work_dir / "base_hf"
        base_hf.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(base_hf, safe_serialization=True)
        tokenizer.save_pretrained(base_hf)
        llama_dir, build_dir = ensure_llama_cpp(args.work_dir)
        base_bf16 = args.work_dir / "baseline-bf16.gguf"
        base_q4 = args.work_dir / "baseline-Q4_K_M.gguf"
        run_cmd([sys.executable, str(llama_dir / "convert_hf_to_gguf.py"), str(base_hf), "--outfile", str(base_bf16), "--outtype", "bf16"])
        run_cmd([str(build_dir / "bin" / "llama-quantize"), str(base_bf16), str(base_q4), "Q4_K_M"])
        baseline_eval = eval_gguf_on_llama_server(llama_dir, build_dir, base_q4, "baseline-q4", out_dir / "eval40_baseline_Q4_K_M.json")
        base_bf16.unlink(missing_ok=True)
        base_q4.unlink(missing_ok=True)
        shutil.rmtree(base_hf, ignore_errors=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_opt_steps = max(1, math.ceil(len(train_exs) / args.grad_accum) * args.epochs)
    warmup = max(1, int(total_opt_steps * 0.06))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_opt_steps - warmup))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def eval_val_loss() -> float:
        model.eval()
        tot_loss, tot_tok = 0.0, 0
        with torch.no_grad():
            for ex in val_exs:
                ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=model.device)
                lbl = torch.tensor([ex["labels"]], dtype=torch.long, device=model.device)
                out = model(input_ids=ids, labels=lbl)
                n_tok = int((lbl != -100).sum().item())
                tot_loss += float(out.loss.item()) * n_tok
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
        for i, ex in enumerate(train_exs, 1):
            ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device=model.device)
            lbl = torch.tensor([ex["labels"]], dtype=torch.long, device=model.device)
            out = model(input_ids=ids, labels=lbl)
            loss = out.loss / args.grad_accum
            loss.backward()
            run_loss += float(out.loss.item())

            if i % args.grad_accum == 0 or i == len(train_exs):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 20 == 0:
                    vram = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
                    print(
                        f"[ep {ep}/{args.epochs} step {opt_step}/{total_opt_steps}] "
                        f"loss={run_loss / max(1, args.grad_accum):.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                        f"vram={vram:.1f}GiB ({time.monotonic() - t0:.0f}s)",
                        flush=True,
                    )
                    run_loss = 0.0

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

    merged_dir = args.work_dir / "merged_hf"
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)

    eval_results: dict[str, Any] = {}
    if not args.skip_gguf:
        quants = [q.strip() for q in args.quants.split(",") if q.strip()]
        eval_results = export_and_eval_gguf(merged_dir, args.work_dir, out_dir, args.slug, quants, skip_eval=args.skip_eval)

    report = {
        "base_model": args.base_model,
        "slug": args.slug,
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
            }
            for q, r in eval_results.items()
        },
    }
    (out_dir / "training_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="BF16 LoRA fine-tuner & GGUF exporter for ghost-agent")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument("--slug", default="ghost-agent-4b")
    ap.add_argument("--work-dir", type=Path, default=REPO_ROOT / "work")
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "out")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--quants", default="Q4_K_M,Q8_0")
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--skip-gguf", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-baseline-eval", action="store_true")
    args = ap.parse_args(argv)
    return train_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
