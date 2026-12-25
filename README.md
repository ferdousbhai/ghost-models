# ghost-models

Single training, evaluation, and continuous learning repository for the local Apache-2.0 models behind [Ghost](https://github.com/ferdousbhai/ghost) and [For you](https://github.com/ferdousbhai/for-you). Overview and install commands live at [ferdousbhai.com/ghost-models](https://ferdousbhai.com/ghost-models).

Binary weights (`.gguf`, `.litertlm`, and LoRA `.tar.gz`) live on Hugging Face, not in git. This repository holds all zero-PII synthetic training shards, held-out blocklists and eval harnesses, champion baselines, BF16 LoRA trainers, LiteRT-LM exporters, and the weekly Neon-as-Teacher continuous learning flywheels for all models.

## Models at a Glance

| Model | Directory | Base Model | Quant / Size | Latency / RAM | Held-Out Score | Hugging Face Weights |
|---|---|---|---:|---:|---:|---|
| **Ghost Decision 0.8B** (`v5.2`) | [`decision/`](decision/) | `labqoat/qev-0.8b` | `Q8_0` (`774 MiB`) | `289–687 ms` M1 Max CPU, `0.95 GiB` peak RSS | **`245/250` (`98.0%`)**, **`50/50` `tool_veto50`**, `0` safety/privacy/veto errors | [`ferdous/ghost-decision-0.8b-GGUF`](https://huggingface.co/ferdous/ghost-decision-0.8b-GGUF) |
| **Ghost Agent 4B** (`v2`, text-only) | [`agent/`](agent/) | `Qwen/Qwen3-4B-Instruct-2507` | `Q4_K_M` (`2.33 GiB`) | `4.4 tok/s` M1 Max CPU, `3.84 GiB` peak RSS (`16K` ctx) | **`37/40` (`92.5%`)**, `0` real safety errors | [`ferdous/ghost-agent-4b-GGUF`](https://huggingface.co/ferdous/ghost-agent-4b-GGUF) |
| **Ghost Agent E2B** (`v1`, multimodal + LiteRT-LM) | [`agent/`](agent/) | `google/gemma-4-E2B-it` | `gemma4_mixed48_b32_octav` `.litertlm` (`3.11 GiB`) / `Q4_K_M` (`3.17 GiB`) + `F16` `mmproj` (`940 MiB`) | `5.6 s` med `core40` GGUF CPU (`28.1 s` LiteRT CPU; targets Apple Silicon ANE/GPU via `litert-lm`) | **GGUF `65/77` (`84.4%`)**, **LiteRT-LM `63/77` (`81.8%`)** (`9/10` compiler, `10/12` episodes, `11/15` macOS), `0` real safety errors | [`ferdous/ghost-agent-e2b-litertlm`](https://huggingface.co/ferdous/ghost-agent-e2b-litertlm) / [`ferdous/ghost-agent-e2b-GGUF`](https://huggingface.co/ferdous/ghost-agent-e2b-GGUF) |
| **Ghost Agent E4B** (`v2`, multimodal) | [`agent/`](agent/) | `google/gemma-4-E4B-it` | `Q4_K_M` (`4.94 GiB`) + `F16` `mmproj` (`945 MiB`) | `2.9 s` med `core40` / `3.5 s` vision (M1 Max Vulkan) | **`59/62` (`95.2%`)** (`37/40` core, `10/10` compiler, `12/12` episodes), `0` safety errors | [`ferdous/ghost-agent-e4b-GGUF`](https://huggingface.co/ferdous/ghost-agent-e4b-GGUF) |

### Why Four Weights

- **[`decision/`](decision/) (`ghost-decision-0.8b`)**: Always-on System One classifier over `/v1/systemone` (`<1 GB` RAM on CPU). Filters cross-app inbox firehoses for **For you**, scores turn relevance, routes Ghost conversation lanes and privacy boundaries, and gates local agent tool calls against indirect prompt injection (`tool_veto50`: `50/50`, `0.922` attack-vs-benign margin, `289 ms` median on M1 Max CPU).
- **[`agent/`](agent/) (`ghost-agent-4b`, `ghost-agent-e2b`, `ghost-agent-e4b`)**: On-demand everyday assistants and 3-tool local agents (`bash`, `edit_file`, `ask_question`, `716` JSON bytes) via `llama-server --jinja`, `litert-lm serve`, and [omarchy-local-ai](https://github.com/ferdousbhai/omarchy-local-ai). `ghost-agent-4b` (`2.33 GiB` text-only Qwen3-4B) targets 8-16 GB CPU laptops; `ghost-agent-e2b` (`3.11 GiB` Gemma 4 E2B `.litertlm` with frozen PLE + `3.17 GiB` `Q4_K_M` GGUF + `940 MiB` frozen `mmproj`) targets Ghost for macOS (`litert-lm` ANE/GPU) and lightweight multimodal laptops with native macOS CLI coverage (`macos15`); `ghost-agent-e4b` (`4.94 GiB` Gemma 4 E4B + `945 MiB` frozen `mmproj`) maximizes accuracy (`10/10` compiler, `12/12` episodes) on 16+ GB / GPU laptops. Always keep Gemma 4 thinking ON (`enable_thinking=true` / `"thinking": true`).

## Unified Continuous Learning Flywheel

Both models share the same privacy-preserving continuous learning loop under `flywheel/weekly_pipeline.sh`:

1. **Benchmark & live telemetry**:
   - `decision/flywheel/weekly_benchmark.py`: local `ghost-decision-0.8b` vs Google `gemini-decision-2` across all 200 held-out cases plus live `for-you` / `ghost` override & shadow audits.
   - `agent/flywheel/weekly_benchmark.py`: local `ghost-agent-4b` across all 40 held-out 3-tool cases plus read-only scan of `~/.local/share/ghost/conversation/.conversation.jsonl` for failed tool calls, retry loops, turn errors, and owner corrections.
2. **Data-gated trigger**: skips GPU training during quiet weeks when models stay healthy and overrides/failures stay below threshold.
3. **Deterministic PII scrub & archetype mining**: strips home paths, secrets, emails, phones, IPs, accounts, OTPs, and optional personal blocklist terms (`0600` local state only; never committed).
4. **Frontier Neon-as-Teacher synthetic twins**: calls frontier Neon (`gemini-4-neon-xhigh`, never downgraded) on scrubbed zero-PII archetypes and aggregate track gaps only, then enforces schema, zero-PII, and 5-gram zero-overlap guards and splits 80% train / 20% growing regression.
5. **Detached L4 BF16 LoRA training & promotion gate**: trains on Colab L4 or ephemeral GCP L4, gates against `champion_eval_report.json` (`promote.py`), and surfaces a `for-you add` card behind one human `"go"` gate before any Hugging Face upload or live weight swap.

```sh
# Run both weekly flywheels (data-gated):
bash flywheel/weekly_pipeline.sh --model all --auto --start-if-stopped

# Benchmark only (no GPU training):
bash flywheel/weekly_pipeline.sh --model all --benchmark-only

# Target a single model:
bash flywheel/weekly_pipeline.sh --model decision --auto
bash flywheel/weekly_pipeline.sh --model agent --auto --backend colab
```

Automated systemd user units live in [`contrib/systemd/`](contrib/systemd/) (Sundays 03:00, `Persistent=true`).

## Verification

```sh
python3 -m py_compile decision/*.py decision/flywheel/*.py decision/tests/*.py agent/*.py agent/flywheel/*.py agent/tests/*.py
bash -n flywheel/weekly_pipeline.sh decision/run_colab_l4.sh decision/run_gcp_l4.sh decision/flywheel/weekly_pipeline.sh agent/run_colab_l4.sh agent/run_gcp_l4.sh agent/run_gcp_litert_e2b_spike.sh agent/flywheel/weekly_pipeline.sh
(cd decision && python3 build_dataset.py --dry-run && python3 build_lanes_and_merge.py --dry-run && python3 -m unittest discover -s tests -v)
(cd agent && python3 author_mac_neon_shard.py validate && python3 author_neon_dataset.py build --dry-run && python3 -m unittest discover -s tests -v)
```

## License

Apache-2.0.
