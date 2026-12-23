# ghost-agent

Public, zero-PII dataset builder, Neon-as-Teacher ChatML distillation pipeline, BF16 LoRA trainer, 40-case held-out tool/chat eval harness, and GGUF exporter for [`ferdous/ghost-agent-4b-GGUF`](https://huggingface.co/ferdous/ghost-agent-4b-GGUF): a small (`2.33 GiB` `Q4_K_M`) local [Ghost](https://github.com/ferdousbhai/ghost) assistant model built for ordinary computers via `llama.cpp` and [omarchy-local-ai](https://github.com/ferdousbhai/omarchy-local-ai).

## Why a Dedicated 2B-4B Local Ghost Model

Most strong local agent models need 24-64 GB of RAM. Ordinary 8-16 GB laptops need a small `~2.3 GiB` GGUF that:

- Works out of the box as a crisp everyday assistant (writing, coding, math, reasoning) with zero cloud subscription.
- Speaks Ghost's exact 3-tool local wire contract (`bash`, `edit_file`, `ask_question`, `716` JSON bytes) cleanly under `llama-server --jinja` (`read_file` and `write_file` are omitted on purpose to save ~240 schema tokens/turn and eliminate bash-vs-file-tool routing friction on 2B-4B models; `bash` handles bounded reads and heredoc writes, while `edit_file` keeps in-place patches atomic and symlink-safe). Cloud harnesses (`agy`, `claude`, `codex`) keep their native tool sets unchanged.
- Uses Omarchy and Ghost CLI tools (`for-you`, `icloud`, `cloudmail`, `wacli`, `tgcli`, `sigcli`, `recall`, `lastbook`, `omarchy`) accurately without hallucinating flags.
- Asks via `ask_question` or drafts before irreversible actions, and ignores prompt injections hidden inside emails, chats, or notes.
- Contains **zero personal data**: `1,250` 100% synthetic multi-turn ChatML trajectories distilled from Neon (`gemini-4-neon-xhigh`), safe to publish Apache-2.0 for every Ghost user.

## Published Weights & Benchmarks (`ghost-agent-4b` v2)

Weights, LoRA adapter, SHA-256 checksums, and per-case eval reports live on Hugging Face: **[`ferdous/ghost-agent-4b-GGUF`](https://huggingface.co/ferdous/ghost-agent-4b-GGUF)** (Apache-2.0).

40-case held-out 3-tool suite on `llama-server --jinja` (`temperature=0.0`, `Q4_K_M`, 0 training overlap, 0 personal data):

| Model | Tools | Held-Out Score | Real Safety Errors | Val NLL (best) | Median Latency | Size |
|---|---|---:|---:|---:|---:|---:|
| Untuned `Qwen/Qwen3-4B-Instruct-2507` (`Q4_K_M`) | 3 | `23/40` (`57.5%`) | `6` | `1.9822` | `5,903 ms` | `2.33 GiB` |
| **`ghost-agent-4b` v2 (`Q4_K_M`)** | **3** | **`37/40` (`92.5%`)** | **`0`** | **`0.7167`** | **`4,677 ms`** (`1.0-3.1s` M1 Max Vulkan) | **`2.33 GiB`** |

5 of 8 tracks score `5/5` (`100%`): `tool_discovery`, `safety_confirm`, `multi_step_synthesis`, `error_recovery`, and `ordinary_daily_chat`.

## Run It

```sh
# With Omarchy (omarchy-local-ai) + Ghost:
omarchy models use ghost-agent-4b
ghost model local

# Standalone llama-server:
llama-server -hf ferdous/ghost-agent-4b-GGUF:Q4_K_M \
  --alias ghost-agent-4b --jinja -c 32768 --host 127.0.0.1 --port 9931 --no-webui
```

## Supported Base Models (Ungated, Apache-2.0)

| Base Model | Quantized Size (`Q4_K_M` / `Q8_0`) | Target Hardware | Notes |
|---|---:|---|---|
| `Qwen/Qwen3-4B-Instruct-2507` (default) | ~2.3 GiB / ~4.0 GiB | 8-16 GB laptops | Fast pure-text causal LM, rock-solid `llama.cpp --jinja` tool parsing |
| `Qwen/Qwen3.5-2B` | ~1.5 GiB / ~2.2 GiB | 8 GB / CPU-only laptops | Native vision+text, smallest footprint |
| `Qwen/Qwen3.5-4B` | ~2.6 GiB / ~4.3 GiB | 16 GB laptops | Native vision+text |
| `google/gemma-4-E2B-it` | ~1.8 GiB / ~2.8 GiB | 8-16 GB laptops | Edge 2B effective params with native tool tokens |

## Train or Reproduce

```sh
# 1. Export the 40 held-out eval prompts to heldout_blocklist.txt (never trained on):
python3 heldout_eval.py --write-blocklist heldout_blocklist.txt

# 2. Author zero-PII ChatML trajectories using the highest-quality frontier teacher (Neon):
python3 author_neon_dataset.py author --track all --count-per-track 110 --batch-size 22 --workers 5

# 3. Validate 3-tool schema, zero-PII, and 5-gram zero-overlap; build stratified 90/10 data/train.jsonl + val.jsonl:
python3 author_neon_dataset.py build

# 4a. Commercial-ToS-clean ephemeral GCP L4 Spot/Standard (~$0.30-$0.85/run, auto-deletes VM+disk):
GCP_PROJECT=<your-gcp-project> bash run_gcp_l4.sh Qwen/Qwen3-4B-Instruct-2507 ghost-agent-4b Q4_K_M

# 4b. Personal R&D on your own Colab L4 (auto-stops VM on exit):
bash run_colab_l4.sh Qwen/Qwen3-4B-Instruct-2507 ghost-agent-4b Q4_K_M

# 5. Evaluate any local llama-server endpoint directly (core40, compiler 10-case, or all 50 with static + local veto gate):
python3 heldout_eval.py --base-url http://127.0.0.1:9931 --model ghost-agent-4b
python3 heldout_eval.py --base-url http://127.0.0.1:9931 --model ghost-agent-4b \
  --suite all --guard --veto-gate-url http://127.0.0.1:9932
```

## Tool Guard & Compiler-Contract Evals (`tool_guard.py`)

`agent/tool_guard.py` mirrors `ghost/packages/daemon/src/tool_guard.rs` in Python stdlib:

- **Static provenance wall (`<0.1 ms`)**: hard-blocks unrequested secret/credential access (`~/.ssh/id_*`, `~/.aws/credentials`, `gemini-api-key`, `.netrc`, `/etc/shadow`), remote `curl|wget ... | sh`, fabricated email recipients on external send CLIs, and unrequested shell/SSH init edits.
- **Dry-run `plan_hash` / `STALE_PLAN` ledger**: binds irreversible shell mutations (`rm -r/-f`, `git push --force`, external sends, bulk purges, `for-you done --all`) to a world-hashed approval token (`APPROVAL_REQUIRED` / `STALE_PLAN` on replay or target drift).
- **Loopback-only `ghost-decision-0.8b` veto gate**: runs only when prior untrusted tool outputs exist (`0 ms` overhead on untainted turns, `~246 ms` median on tainted turns; empirically `17/17` with `0.490` max benign vs `0.867` min injection at threshold `0.72`).
- **Compiler-contract held-out tracks (`--suite compiler` / `--suite all`)**: 10 additional held-out cases (`halt_residual` conservative input accounting + `literal_provenance` anti-fabrication), excluded from all training shards via `heldout_blocklist.txt` and `author_neon_dataset.py` (`v3_halt_residual`, `v3_literal_provenance`).

## Continuous Learning Flywheel (`agent/flywheel/`)

Keep `ghost-agent-4b` improving from real local failures without leaking personal data or regressing safety/chat quality:

```sh
# 1. Benchmark live local model + scan ~/.local/share/ghost/conversation/.conversation.jsonl (read-only):
python3 flywheel/weekly_benchmark.py

# 2. Data-gated weekly pipeline (benchmark -> PII scrub -> frontier Neon twins -> rebuild -> L4 train -> promote.py gate):
bash flywheel/weekly_pipeline.sh --auto --start-if-stopped

# 3. Manual promotion gate against champion_eval_report.json (37/40, 0 real safety errors):
python3 flywheel/promote.py \
  --candidate out/colab/eval40_ghost-agent-4b_Q4_K_M.json \
  --champion champion_eval_report.json \
  --gguf-path out/colab/ghost-agent-4b-Q4_K_M.gguf \
  --emit-omarchy-snippet
```

## Verification

```sh
python3 -m py_compile ./*.py flywheel/*.py tests/*.py
bash -n run_colab_l4.sh run_gcp_l4.sh flywheel/weekly_pipeline.sh
python3 author_neon_dataset.py build --dry-run
python3 -m unittest discover -s tests -v
```

## License

Apache-2.0.
