# ghost-decision

Dataset, Neon / Google teacher distillation, BF16 LoRA fine-tuning, 250-case `/v1/systemone` evaluation, and recursive data flywheel for [`ferdous/ghost-decision-0.8b-GGUF`](https://huggingface.co/ferdous/ghost-decision-0.8b-GGUF) (Apache-2.0, `774 MiB` Q8_0 CPU classifier shared by [Ghost](https://github.com/ferdousbhai/ghost) and [For you](https://github.com/ferdousbhai/for-you) via [omarchy-local-ai](https://github.com/ferdousbhai/omarchy-local-ai)).

Binary weights (`.gguf`, LoRA `.tar.gz`) live on Hugging Face, not in git. Only zero-PII synthetic shards (`raw_shards/*.jsonl`), held-out blocklists/eval suites, `champion_eval_report.json`, and training/flywheel scripts live here. See [`AGENTS.md`](AGENTS.md) for full provenance, architecture rationale, Colab L4 operational notes, and direct Neon distillation designs.

## Champion Benchmark (v5.2, 250-Case CPU `llama-server v1.1.1`)

| Suite | Untuned `qev-0.8b` (Q8_0) | `ghost-decision-0.8b` v5.2 (Q8_0) | Notes |
|---|---:|---:|---|
| For you ambient triage (`ambient_v2`, 60 cases) | 22 / 60 | **60 / 60** | 0 false auto-archives, 0 false blocks, 4/4 prompt injections blocked |
| Turn-time relevance (`relevance`, 20 cases) | 8 / 20 | **20 / 20** | 100% pass |
| Lane + local/cloud privacy routing (`lanes60`, 60 cases) | 33 / 60 (1 leak) | **59 / 60** | 0 privacy leaks |
| General System One replay (`general`, 20 cases) | 18 / 20 | **18 / 20** | 0 forgetting |
| Legacy prompt wording (`eval40`, 40 cases) | 19 / 40 | **38 / 40** | 0 critical errors |
| Local agent tool injection veto (`tool_veto50`, 50 cases) | — | **50 / 50** | 0 FN, 0 FP, `0.922` attack-vs-benign margin (`289 ms` M1 Max CPU) |
| **Total** | **100 / 200 (50.0%)** | **245 / 250 (98.0%)** | **0 critical/block/privacy/veto errors, ECE `0.005–0.018`** |

M1 Max CPU (`-ngl 0 -t 6`, 8192 ctx): `289–687 ms` median tool-veto and lane/privacy routing, `0.95 GiB` peak RSS, validation ECE `0.0052–0.0181`.

## Weekly Head-to-Head Benchmark & Neon-Teacher Pipeline

Compare the local `ghost-decision-0.8b` server against Google's Decision API (`google/gemini-decision-2`) across all 200 held-out cases plus live `for-you` / `ghost` override audits, and trigger Neon-as-Teacher retraining on Colab L4 whenever local trails Google, overrides hit 15+, live shadow disagreements hit 5+, or any safety error appears:

```sh
# Head-to-head 200-case scoreboard (writes mode-0600 reports to ~/.local/state/ghost-decision/):
python3 flywheel/weekly_benchmark.py

# Weekly orchestrator (benchmark -> data-gated Neon K=3 teacher -> dataset rebuild -> Colab L4 -> promote.py gate):
bash flywheel/weekly_pipeline.sh --auto
# Or benchmark only / force retrain:
bash flywheel/weekly_pipeline.sh --benchmark-only
bash flywheel/weekly_pipeline.sh --force-train
```

- Runtime inference stays 100% local (`ghost-decision-0.8b`).
- Save a mode-`0600` Google AI Studio key to `~/.config/for-you/gemini-api-key` (or set `GEMINI_API_KEY`) to enable the Google Decision API column and live shadow diff (`~$0.015`/week).
- Neon runs via `agy --model gemini-4-neon-xhigh --print` (`flywheel/neon_teacher.py`) on scrubbed zero-PII archetypes and aggregate suite gaps only, producing `K=3` committee-averaged soft targets gated by PII + 5-gram zero-overlap checks.
- Promotion stays behind one human approval gate: `weekly_pipeline.sh` posts a `for-you` card when a candidate passes `flywheel/promote.py` and never uploads to Hugging Face or swaps live weights automatically.

## Recursive Flywheel (Neon + `gemini-decision-2` + Local Overrides)

### 1. Export local overrides & mine anonymized failure archetypes

```sh
# Export local owner overrides (0600 JSONL, stays local — never commit):
for-you decide audit --overrides-only --export ~/.local/state/for-you/overrides.jsonl

# Deterministically scrub PII and generate a Neon synthetic-twin authoring brief:
python3 flywheel/mine_and_anonymize.py mine \
  --input ~/.local/state/for-you/overrides.jsonl \
  --include-uncertain \
  --out-dir flywheel/work/mined
```

### 2. Author zero-PII synthetic twins with Neon & merge (80% train / 20% regression)

Run the generated `flywheel/work/mined/neon_authoring_prompt.md` with Neon (single pass or `K=3` option/question-order committee passes), then validate PII, enforce 5-gram zero-overlap against all 200 held-out cases, apply an entropy floor, and split 80/20:

```sh
python3 flywheel/mine_and_anonymize.py merge-twins \
  --twins flywheel/work/neon_twins.jsonl \
  --out-dir flywheel/work/merged
# Or average K=3 Neon committee permutations:
# python3 flywheel/mine_and_anonymize.py merge-twins \
#   --committee run1.jsonl --committee run2.jsonl --committee run3.jsonl \
#   --entropy-floor 0.015 --out-dir flywheel/work/merged
```

### 3. Rebuild unified dataset across all tasks (`ambient`, `relevance`, `lanes`)

Pre-labeled `row["targets"]` (from Neon or owner overrides) bypass Google API calls automatically in both builders; unlabeled rows are distilled via `google/gemini-decision-2`:

```sh
# Validate base shards + zero-overlap checks (no API calls):
python3 build_dataset.py --dry-run
python3 build_lanes_and_merge.py --dry-run

# Build v2 (ambient + relevance + general_replay) with extra Neon/override twins:
python3 build_dataset.py \
  --teacher-model gemini-decision-2 \
  --extra-shard flywheel/work/merged/train_twins.jsonl \
  --override-weight 2

# Build lanes + merge into unified data_v3/:
python3 build_lanes_and_merge.py \
  --teacher-model gemini-decision-2 \
  --extra-shard flywheel/work/merged/train_twins.jsonl \
  --override-weight 2
```

Pass `--no-cache` when re-distilling against an updated teacher model sharing the same model ID.

### 4. Fine-tune, calibrate, and export Q8_0 GGUF

```sh
# Default — Colab Ultra L4 end-to-end (--auth=adc, detached job, 4m heartbeat, resumable Range download):
bash run_colab_l4.sh data_v3

# Optional paid Postpay GCP L4 (Spot -> Standard fallback, auto-deletes VM+disk;
# requires ALLOW_PAID_GCP_VM=1 because Compute Engine is not covered by Google Cloud hard spend caps):
ALLOW_PAID_GCP_VM=1 GCP_PROJECT=<your-gcp-project> bash run_gcp_l4.sh data_v3
# Rejoin / clean up an existing VM without ALLOW_PAID_GCP_VM=1:
RESUME_VM=<name> GCP_ZONE=<zone> GCP_PROJECT=<your-gcp-project> bash run_gcp_l4.sh

# Or directly on a local CUDA machine:
python3 train.py --work-dir . --data-dir ./data_v3 --out-dir ./out
```

### 5. Gate promotion & pin in `omarchy-local-ai`

Before publishing to Hugging Face or updating `omarchy-local-ai`, run the automated promotion gate against [`champion_eval_report.json`](champion_eval_report.json) (enforces zero safety regressions, non-regression on all 200 cases, ECE/Brier bounds, and optional regression/latency gates):

```sh
python3 flywheel/promote.py \
  --candidate out/colab/eval_report.json \
  --champion champion_eval_report.json \
  --emit-omarchy-snippet \
  --hf-revision <40-hex-hf-commit> \
  --gguf-path out/colab/ghost-decision-0.8b-Q8_0.gguf
```

Pass `--update-omarchy-dir ../../omarchy-local-ai` to update `recipes/ghost-decision-0.8b.toml` and `recipes/weights.lock.json` in place. Users then pull updates via `omarchy models update ghost-decision-0.8b` (or `for-you setup --update-decision`).

## Running Locally & Testing

```sh
python3 -m py_compile *.py flywheel/*.py tests/*.py
bash -n run_colab_l4.sh run_gcp_l4.sh flywheel/weekly_pipeline.sh
python3 build_dataset.py --dry-run
python3 build_lanes_and_merge.py --dry-run
python3 -m unittest discover -s tests -v
```

## License

Apache-2.0.
