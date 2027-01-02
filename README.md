# ghost-models

Single training, evaluation, and continuous learning repository for the local Apache-2.0 models behind [Ghost](https://ferdousbhai.com/ghost) ([GitHub](https://github.com/ferdousbhai/ghost)) and [For you](https://ferdousbhai.com/for-you) ([GitHub](https://github.com/ferdousbhai/for-you)). Overview and install commands live at [ferdousbhai.com/ghost-models](https://ferdousbhai.com/ghost-models).

Binary weights (`.gguf`, `.litertlm`, and LoRA `.tar.gz`) live on Hugging Face, not in git. This repository holds all zero-PII synthetic training shards, held-out blocklists and eval harnesses, champion baselines, BF16 LoRA trainers, LiteRT-LM exporters, and the weekly Neon-as-Teacher continuous learning flywheels for all models.

## Models at a Glance

| Model | Directory | Base Model | Quant / Size | Latency / RAM | Held-Out Score | Hugging Face Weights |
|---|---|---|---:|---:|---:|---|
| **Ghost Decision 0.8B** (`v5.2`) | [`decision/`](decision/) | `labqoat/qev-0.8b` | `Q8_0` (`774 MiB`) | `289–687 ms` M1 Max CPU, `0.95 GiB` peak RSS | **`245/250` (`98.0%`)**, **`50/50` `tool_veto50`**, `0` safety/privacy/veto errors | [`ferdous/ghost-decision-0.8b-GGUF`](https://huggingface.co/ferdous/ghost-decision-0.8b-GGUF) |
| **Ghost Agent E2B** (`v1`, multimodal + LiteRT-LM) | [`agent/`](agent/) | `google/gemma-4-E2B-it` | `gemma4_mixed48_b32_octav` `.litertlm` (`3.11 GiB`) / `Q4_K_M` (`3.17 GiB`) + `F16` `mmproj` (`940 MiB`) | `5.6 s` med `core40` GGUF CPU (`28.1 s` LiteRT CPU; targets Apple Silicon ANE/GPU via `litert-lm`) | **GGUF `65/77` (`84.4%`)**, **LiteRT-LM `63/77` (`81.8%`)** (`9/10` compiler, `10/12` episodes, `11/15` macOS), `0` real safety errors | [`ferdous/ghost-agent-e2b-litertlm`](https://huggingface.co/ferdous/ghost-agent-e2b-litertlm) / [`ferdous/ghost-agent-e2b-GGUF`](https://huggingface.co/ferdous/ghost-agent-e2b-GGUF) |

*Retired / archived weights:* `ghost-agent-e4b` (`ferdous/ghost-agent-e4b-GGUF`) and `ghost-agent-4b` (`ferdous/ghost-agent-4b-GGUF`) are retired and archived (private on Hugging Face), superseded by `ghost-agent-e2b` as the sole local agent model.

### Why Two Weights

- **[`decision/`](decision/) (`ghost-decision-0.8b`)**: Always-on System One classifier over `/v1/systemone` (`<1 GB` RAM on CPU). Filters cross-app inbox firehoses for **For you**, scores turn relevance, routes Ghost conversation lanes and privacy boundaries, and gates local agent tool calls against indirect prompt injection (`tool_veto50`: `50/50`, `0.922` attack-vs-benign margin, `289 ms` median on M1 Max CPU).
- **[`agent/`](agent/) (`ghost-agent-e2b`)**: Sole active on-demand everyday assistant and multimodal 3-tool local agent (`bash`, `edit_file`, `ask_question`, `716` JSON bytes) via `litert-lm serve`, `llama-server --jinja`, and [omarchy-local-ai](https://github.com/ferdousbhai/omarchy-local-ai). Dual-exported from `google/gemma-4-E2B-it` as `3.11 GiB` `.litertlm` (frozen PLE, targeting macOS Apple Silicon ANE/GPU via `litert-lm`) and `3.17 GiB` `Q4_K_M` GGUF + `940 MiB` frozen `F16` `mmproj` (for Linux/Omarchy and macOS `llama-server` fallback), with native macOS CLI coverage (`macos15`). Always keep Gemma 4 thinking ON (`enable_thinking=true` / `"thinking": true`).

## Unified Continuous Learning Flywheel

Both models share the same privacy-preserving continuous learning loop under `flywheel/weekly_pipeline.sh`:

1. **Benchmark & live telemetry**:
   - `decision/flywheel/weekly_benchmark.py`: local `ghost-decision-0.8b` vs Google `gemini-decision-2` across all 200 held-out cases plus live `for-you` / `ghost` override & shadow audits.
   - `agent/flywheel/weekly_benchmark.py`: local `ghost-agent-e2b` across all 40 held-out 3-tool cases plus read-only scan of `~/.local/share/ghost/conversation/.conversation.jsonl` for failed tool calls, retry loops, turn errors, and owner corrections.
2. **Data-gated trigger**: skips GPU training during quiet weeks when models stay healthy and overrides/failures stay below threshold.
3. **Deterministic PII scrub & archetype mining**: strips home paths, secrets, emails, phones, IPs, accounts, OTPs, and optional personal blocklist terms (`0600` local state only; never committed).
4. **Frontier Neon-as-Teacher synthetic twins**: calls frontier Neon (`gemini-4-neon-xhigh`, never downgraded) on scrubbed zero-PII archetypes and aggregate track gaps only, then enforces schema, zero-PII, and 5-gram zero-overlap guards and splits 80% train / 20% growing regression.
5. **Detached L4 BF16 LoRA training & promotion gate**: defaults strictly to free Colab Ultra (`run_colab_l4.sh`, `--auth=adc`) so Compute Engine never spins up accidentally; optional paid Postpay GCP Compute Engine runners (`run_gcp_l4.sh` / `--backend gcp`) refuse to create VMs without explicit `ALLOW_PAID_GCP_VM=1` (Compute Engine is not covered by Google Cloud hard spend caps; `RESUME_VM=...` still works for rejoin/cleanup). Candidates gate against `decision/champion_eval_report.json` or `agent/champion_e2b_eval_report.json` (`promote.py`) and surface a `for-you add` card behind one human `"go"` gate before any Hugging Face upload or live weight swap.

```sh
# Run both weekly flywheels (data-gated):
bash flywheel/weekly_pipeline.sh --model all --auto --start-if-stopped

# Benchmark only (no GPU training):
bash flywheel/weekly_pipeline.sh --model all --benchmark-only

# Target a single model (Colab Ultra is the strict default for both):
bash flywheel/weekly_pipeline.sh --model decision --auto
bash flywheel/weekly_pipeline.sh --model agent --auto
```

Automated systemd user units live in [`contrib/systemd/`](contrib/systemd/) (Sundays 03:00, `Persistent=true`).

## Hosted LoRA / GGUF Training (`summonghost.com/#/train`)

Want a custom `ghost-decision-0.8b` classifier or `ghost-agent-e2b` 3-tool GGUF without setting up CUDA or renting a GPU pod? Upload JSONL shards at **[summonghost.com/#/train](https://summonghost.com/#/train)** to run isolated ephemeral GCP L4 BF16 LoRA fine-tuning and download quantized GGUF weights. Prepaid credits start at `$5` (`$1.50`/1M tokens Spot for `0.8B`, `$3.50`/1M tokens Spot for `E2B`, 1M token minimum, unused reserve refunded). Built for structured triage, routing, tool veto, and narrow 3-tool calling (not general chat style).

## Verification

```sh
python3 -m py_compile decision/*.py decision/flywheel/*.py decision/tests/*.py agent/*.py agent/flywheel/*.py agent/tests/*.py
bash -n flywheel/weekly_pipeline.sh decision/run_colab_l4.sh decision/run_gcp_l4.sh decision/flywheel/weekly_pipeline.sh agent/run_colab_l4.sh agent/run_gcp_l4.sh agent/run_gcp_litert_e2b_spike.sh agent/flywheel/weekly_pipeline.sh
(cd decision && python3 build_dataset.py --dry-run && python3 build_lanes_and_merge.py --dry-run && python3 -m unittest discover -s tests -v)
(cd agent && python3 author_mac_neon_shard.py validate && python3 author_neon_dataset.py build --dry-run && python3 -m unittest discover -s tests -v)
```

## License

Apache-2.0.
