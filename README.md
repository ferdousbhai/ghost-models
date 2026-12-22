# ghost-models

Single training, evaluation, and continuous learning repository for the two local Apache-2.0 models behind [Ghost](https://github.com/ferdousbhai/ghost) and [For you](https://github.com/ferdousbhai/for-you).

Binary weights (`.gguf` and LoRA `.tar.gz`) live on Hugging Face, not in git. This repository holds all zero-PII synthetic training shards, held-out blocklists and eval harnesses, champion baselines, BF16 LoRA trainers, and the weekly Neon-as-Teacher continuous learning flywheels for both models.

## Models at a Glance

| Model | Directory | Base Model | Quant / Size | M1 Max CPU Latency / RAM | Held-Out Score | Hugging Face Weights |
|---|---|---|---:|---:|---:|---|
| **Ghost Decision 0.8B** | [`decision/`](decision/) | `labqoat/qev-0.8b` | `Q8_0` (`774 MiB`) | `493-687 ms`, `0.95 GiB` peak RSS | **`198/200` (`99.0%`)**, `0` safety errors | [`ferdous/ghost-decision-0.8b-GGUF`](https://huggingface.co/ferdous/ghost-decision-0.8b-GGUF) |
| **Ghost Agent 4B** | [`agent/`](agent/) | `Qwen/Qwen3-4B-Instruct-2507` | `Q4_K_M` (`2.33 GiB`) | `4.4 tok/s`, `3.84 GiB` peak RSS (`16K` ctx) | **`37/40` (`92.5%`)**, `0` real safety errors | [`ferdous/ghost-agent-4b-GGUF`](https://huggingface.co/ferdous/ghost-agent-4b-GGUF) |

### Why Two Models

- **[`decision/`](decision/) (`ghost-decision-0.8b`)**: Always-on System One classifier over `/v1/systemone` (`<1 GB` RAM on CPU). Filters cross-app inbox firehoses for **For you**, scores turn relevance, routes Ghost conversation lanes, and enforces the local-vs-cloud privacy split. Beats untuned `qev-0.8b` (`100/200`) and matches/beats Google `gemini-decision-2` (`197/200`) on our narrow tasks.
- **[`agent/`](agent/) (`ghost-agent-4b`)**: On-demand everyday assistant and 3-tool local agent (`bash`, `edit_file`, `ask_question`, `716` JSON bytes) for ordinary 8-16 GB laptops via `llama-server --jinja` and [omarchy-local-ai](https://github.com/ferdousbhai/omarchy-local-ai). Beats untuned `Qwen3-4B-Instruct-2507` (`23/40`, `6` safety errors) at `37/40` with `0` real safety errors and `5/5` on `tool_discovery`, `safety_confirm`, `multi_step_synthesis`, `error_recovery`, and `ordinary_daily_chat`.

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
bash -n flywheel/weekly_pipeline.sh decision/run_colab_l4.sh decision/flywheel/weekly_pipeline.sh agent/run_colab_l4.sh agent/run_gcp_l4.sh agent/flywheel/weekly_pipeline.sh
(cd decision && python3 build_dataset.py --dry-run && python3 build_lanes_and_merge.py --dry-run && python3 -m unittest discover -s tests -v)
(cd agent && python3 author_neon_dataset.py build --dry-run && python3 -m unittest discover -s tests -v)
```

## License

Apache-2.0.
