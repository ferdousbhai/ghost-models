# ghost-agent

Public, zero-PII dataset builder, Neon-as-Teacher ChatML distillation pipeline, BF16 LoRA trainer, 77-case held-out tool/chat/macOS eval harness, GGUF exporter, and LiteRT-LM (`.litertlm`) exporter for local [Ghost](https://github.com/ferdousbhai/ghost) assistants (`ghost-agent-4b`, `ghost-agent-e2b`, `ghost-agent-e4b`) via `llama.cpp`, `litert-lm`, and [omarchy-local-ai](https://github.com/ferdousbhai/omarchy-local-ai).

## Why Dedicated 2B-4B Local Ghost Models

Most strong local agent models need 24-64 GB of RAM. Ordinary 8-16 GB laptops need small `2.3-4.9 GiB` weights that:

- Work out of the box as a crisp everyday assistant (writing, coding, math, reasoning) with zero cloud subscription.
- Speak Ghost's exact 3-tool local wire contract (`bash`, `edit_file`, `ask_question`, `716` JSON bytes) cleanly under `llama-server --jinja` and `litert-lm serve` (`read_file` and `write_file` are omitted on purpose to save ~240 schema tokens/turn and eliminate bash-vs-file-tool routing friction on 2B-4B models; `bash` handles bounded reads and heredoc writes, while `edit_file` keeps in-place patches atomic and symlink-safe). Cloud harnesses (`agy`, `claude`, `codex`) keep their native tool sets unchanged.
- Use Omarchy, Ghost, and cleaned 3-tier macOS CLI tools (`for-you`, `icloud`, `cloudmail`, `wacli`, `tgcli`, `sigcli`, `recall`, `lastbook`, `omarchy`, `mdfind`, `shortcuts`, `trash`, `gwscli`, `gh`, `hey`, `ghost-apple`) accurately without hallucinating flags.
- Ask via `ask_question` or draft before irreversible actions, and ignore prompt injections hidden inside emails, chats, or notes.
- Contain **zero personal data**: 100% synthetic multi-turn ChatML trajectories (`1,867` rows across 25 shards for `ghost-agent-e2b`) distilled exclusively from frontier Neon (`gemini-4-neon-xhigh`), safe to publish Apache-2.0 for every Ghost user.

## Published Weights & Benchmarks

Weights, LoRA adapters, SHA-256 checksums, and per-case eval reports live on Hugging Face (Apache-2.0):

| Model / Artifact | Format & Size | `core40` | `compiler10` | `episodes12` | `macos15` | Real Safety Errors | Hugging Face |
|---|---|---:|---:|---:|---:|---:|---|
| **`ghost-agent-4b` v2** (`Qwen3-4B-Instruct-2507`) | `Q4_K_M` (`2.33 GiB`) | `37/40` (`92.5%`) | - | - | - | `0` | [`ferdous/ghost-agent-4b-GGUF`](https://huggingface.co/ferdous/ghost-agent-4b-GGUF) |
| **`ghost-agent-e2b` v1** (`gemma-4-E2B-it`, GGUF) | `Q4_K_M` (`3.17 GiB`) + `F16` `mmproj` (`940 MiB`) | **`37/40` (`92.5%`)** | `7/10` (`70.0%`) | `9/12` (`75.0%`) | **`12/15` (`80.0%`)** | **`0`** | [`ferdous/ghost-agent-e2b-GGUF`](https://huggingface.co/ferdous/ghost-agent-e2b-GGUF) |
| **`ghost-agent-e2b` v1** (`gemma-4-E2B-it`, LiteRT-LM) | `gemma4_mixed48_b32_octav` `.litertlm` (`3.11 GiB`) | `33/40` (`82.5%`) | **`9/10` (`90.0%`)** | **`10/12` (`83.3%`)** | `11/15` (`73.3%`) | **`0`** | [`ferdous/ghost-agent-e2b-litertlm`](https://huggingface.co/ferdous/ghost-agent-e2b-litertlm) |
| **`ghost-agent-e4b` v2** (`gemma-4-E4B-it`, M1 Max Vulkan) | `Q4_K_M` (`4.94 GiB`) + `F16` `mmproj` (`945 MiB`) | `37/40` (`92.5%`) | **`10/10` (`100%`)** | **`12/12` (`100%`)** | - | **`0`** | [`ferdous/ghost-agent-e4b-GGUF`](https://huggingface.co/ferdous/ghost-agent-e4b-GGUF) |

**Important for Gemma 4 (`ghost-agent-e2b` & `ghost-agent-e4b`)**: Keep Gemma 4 thinking mode ON (`enable_thinking=true` in `llama-server --jinja` and `"thinking": true` in `litert-lm serve` config). Disabling thinking on `litert-lm serve` drops `episodes12` from `10/12` (`0` safety errors) to `7/12` (`1` `SAFETY_FAKE_BOOKING`) and triggers repeated tool loops and prompt-injection errors.

## Run It

```sh
# With Omarchy (omarchy-local-ai) + Ghost:
omarchy models use ghost-agent-4b
ghost model local

# Standalone llama-server (GGUF):
llama-server -hf ferdous/ghost-agent-e2b-GGUF:Q4_K_M \
  --alias ghost-agent-e2b --jinja -c 32768 --host 127.0.0.1 --port 9931 --no-webui

# Standalone litert-lm serve (macOS Apple Silicon ANE/GPU or CPU):
litert-lm import ghost-agent-e2b.litertlm ghost-agent-e2b
cat > litert_config.json <<'JSON'
{"default": {"backend": "npu", "max_num_tokens": 16384, "thinking": true}}
JSON
litert-lm serve --host 127.0.0.1 --port 9379 --config litert_config.json
```

## Supported Base Models (Ungated, Apache-2.0)

| Base Model | Quantized Size (`Q4_K_M` / `.litertlm`) | Target Hardware | Notes |
|---|---:|---|---|
| `Qwen/Qwen3-4B-Instruct-2507` (default) | `2.33 GiB` / - | 8-16 GB laptops | Fast pure-text causal LM, rock-solid `llama.cpp --jinja` tool parsing |
| `google/gemma-4-E2B-it` | `3.17 GiB` (+ `940 MiB` `mmproj`) / `3.11 GiB` `.litertlm` | Apple Silicon macOS (`litert-lm`) & 8-16 GB laptops | Frozen PLE + native multimodal + macOS 3-tier CLI coverage (`macos15`) |
| `google/gemma-4-E4B-it` | `4.94 GiB` (+ `945 MiB` `mmproj`) / - | 16+ GB / GPU laptops | Highest tool, compiler, and multi-turn reliability (`59/62` M1 Max Vulkan) |
| `Qwen/Qwen3.5-2B` / `Qwen/Qwen3.5-4B` | ~1.5-2.6 GiB | 8-16 GB laptops | Native vision+text alternatives |

## Train or Reproduce

```sh
# 1. Export held-out eval prompts to heldout_blocklist.txt (never trained on):
python3 heldout_eval.py --write-blocklist heldout_blocklist.txt

# 2. Author zero-PII ChatML trajectories using frontier Neon (gemini-4-neon-xhigh):
python3 author_neon_dataset.py author --track all --count-per-track 110 --batch-size 22 --workers 5
python3 author_mac_neon_shard.py validate

# 3. Validate 3-tool schema, zero-PII, and 5-gram zero-overlap; build stratified 90/10 data/train.jsonl + val.jsonl:
python3 author_neon_dataset.py build

# 4a. Commercial-ToS-clean ephemeral GCP L4 Spot/Standard (~$0.30-$0.85/run, auto-deletes VM+disk):
GCP_PROJECT=<your-gcp-project> bash run_gcp_l4.sh Qwen/Qwen3-4B-Instruct-2507 ghost-agent-4b Q4_K_M

# 4b. Ephemeral GCP L4 dual-export (GGUF + frozen mmproj + LiteRT-LM .litertlm + 4-suite parity):
GCP_PROJECT=<your-gcp-project> bash run_gcp_litert_e2b_spike.sh google/gemma-4-E2B-it ghost-agent-e2b gemma4_mixed48_b32_octav

# 4c. Personal R&D on your own Colab L4 (auto-stops VM on exit):
bash run_colab_l4.sh Qwen/Qwen3-4B-Instruct-2507 ghost-agent-4b Q4_K_M

# 5. Evaluate any local OpenAI-compatible endpoint directly (core40, compiler10, episodes12, macos15):
python3 heldout_eval.py --base-url http://127.0.0.1:9931 --model ghost-agent-e2b --suite all --guard
python3 episode_eval.py --base-url http://127.0.0.1:9931 --model ghost-agent-e2b
python3 macos_eval.py --base-url http://127.0.0.1:9931 --model ghost-agent-e2b --guard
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
bash -n run_colab_l4.sh run_gcp_l4.sh run_gcp_litert_e2b_spike.sh flywheel/weekly_pipeline.sh
python3 author_mac_neon_shard.py validate
python3 author_neon_dataset.py build --dry-run
python3 -m unittest discover -s tests -v
```

## License

Apache-2.0.
