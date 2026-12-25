# ghost-models

Single training, evaluation, and continuous learning repository for all local Ghost models:

- `decision/`: `ghost-decision-0.8b` (`ferdous/ghost-decision-0.8b-GGUF`, Apache-2.0, `774 MiB` `Q8_0` CPU classifier over `/v1/systemone`). See `decision/AGENTS.md` for full provenance, calibration details, and Colab L4 operational notes.
- `agent/`: `ghost-agent-4b` (`ferdous/ghost-agent-4b-GGUF`, Apache-2.0, `2.33 GiB` `Q4_K_M` text-only), `ghost-agent-e2b` (`ferdous/ghost-agent-e2b-litertlm` `3.11 GiB` `gemma4_mixed48_b32_octav` `.litertlm` + `ferdous/ghost-agent-e2b-GGUF` `3.17 GiB` `Q4_K_M` + `940 MiB` `F16` `mmproj`, Apache-2.0 multimodal Gemma 4 E2B for macOS LiteRT-LM & lightweight laptops), and `ghost-agent-e4b` (`ferdous/ghost-agent-e4b-GGUF`, Apache-2.0, `4.94 GiB` `Q4_K_M` + `945 MiB` `F16` `mmproj` multimodal Gemma 4 E4B) 3-tool local assistants over `llama-server --jinja` and `litert-lm serve`. See `agent/AGENTS.md` for 3-tool contract rationale and base-model specs.
- `flywheel/weekly_pipeline.sh`: unified weekly orchestrator running both `decision/flywheel/` and `agent/flywheel/`.
- `contrib/systemd/`: user systemd units (`ghost-models-weekly.{service,timer}`) running Sunday 03:00 data-gated benchmarks and Neon-teacher loops.

## Non-Negotiable Invariants

1. **Zero PII or binaries in git**: never commit raw audit exports, real `.conversation.jsonl` excerpts, `.gguf`, `.litertlm`, `.tar.gz`, `data/`, `data_v2/`, `data_v3/`, `out/`, or `flywheel/work/`. Keep all local state under `~/.local/state/` mode `0600` (dirs `0700`).
2. **Frontier teacher only**: generate synthetic training data and flywheel twins exclusively with the highest-quality frontier model (`gemini-4-neon-xhigh`, plus `google/gemini-decision-2` bulk soft vectors for `decision/`). Never downgrade synthetic authoring to smaller or cheaper models.
3. **Zero held-out leakage**: every synthetic row must pass deterministic PII + 5-gram Jaccard zero-overlap guards against held-out suites, blocklists, and growing regression twins.
4. **Strict promotion gates + one human `"go"`**: every retrain must pass `promote.py` (`0` safety regressions, held-out non-regression, anti-forgetting) and wait for explicit human approval before any public Hugging Face upload or `omarchy-local-ai` pin update.

## Canonical Checks

```sh
python3 -m py_compile decision/*.py decision/flywheel/*.py decision/tests/*.py agent/*.py agent/flywheel/*.py agent/tests/*.py
bash -n flywheel/weekly_pipeline.sh decision/run_colab_l4.sh decision/run_gcp_l4.sh decision/flywheel/weekly_pipeline.sh agent/run_colab_l4.sh agent/run_gcp_l4.sh agent/run_gcp_litert_e2b_spike.sh agent/flywheel/weekly_pipeline.sh
(cd decision && python3 build_dataset.py --dry-run && python3 build_lanes_and_merge.py --dry-run && python3 -m unittest discover -s tests -v)
(cd agent && python3 author_mac_neon_shard.py validate && python3 author_neon_dataset.py build --dry-run && python3 -m unittest discover -s tests -v)
```
