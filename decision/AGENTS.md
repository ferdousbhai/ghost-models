# ghost-decision

Dataset, Neon / Google teacher distillation, BF16 LoRA fine-tuning, 250-case `/v1/systemone` evaluation, and recursive flywheel for `ghost-decision-0.8b` (`ferdous/ghost-decision-0.8b-GGUF`, Apache-2.0): the <1 GB CPU decision classifier shared by [Ghost](https://github.com/ferdousbhai/ghost) and [For you](https://github.com/ferdousbhai/for-you) via [omarchy-local-ai](https://github.com/ferdousbhai/omarchy-local-ai).

## Origin & Provenance

- **Original creation & training session**: `7abf191a-1db6-42be-9f0f-110ea41132ce` (2026-12-11 → 2026-12-14, model `gemini-4-neon-xhigh`).
- **Published weights**: Hugging Face [`ferdous/ghost-decision-0.8b-GGUF`](https://huggingface.co/ferdous/ghost-decision-0.8b-GGUF) (Apache-2.0):
  - `ghost-decision-0.8b-Q8_0.gguf` (`774.2 MiB`, default `pplx-decider` template, vision-compatible with `mmproj-qev-0.8b-Q8_0.gguf`)
  - `ghost-decision-0.8b-text-Q8_0.gguf` (`774.2 MiB`, optional joint `nimble` template, identical weights)
  - `ghost_decision_lora.tar.gz` (`76.4 MiB`, PEFT LoRA `r=32, alpha=64` on `language_model` linear layers; vision tower frozen)
  - `SHA256SUMS` and `eval_report.json` (mirrored here as [`champion_eval_report.json`](champion_eval_report.json)).
- **Key historical commits**:
  - `ghost`: `5d4db142` (decision support) → `68668a2e` (pure-Rust engine) → `ce8b1f22` (`/v1/systemone` images) → `63d65141` (`:9932` & `meta.n_ctx`) → `8851839f` (`lanes.rs` privacy routing) → `29edba0e` (`ghost-decision-0.8b` + audited `For you` prompt) → `31f4eba5` (audit ring buffer) → `b1865720` (extract `for-you`) → `8311ee6d` (`gemini-decision-2`) → `aeb7ac67` (`omarchy-local-ai` consumer).
  - `for-you`: `3e4e674` (standalone `for-you` + `--extra-shard`/`--override-weight`), `bfdb0b2` (`gemini-decision-2` default), `3a78dae` (`omarchy-local-ai` delegation).
  - `omarchy-local-ai`: `ff96563a` (`kind = "decision"`, `runtimes/llamacpp-cpu.toml`, `recipes/ghost-decision-0.8b.toml`, `best.toml`).

## Repository Layout

| Path | Owns |
|---|---|
| `raw_shards/*.jsonl` | 10 Neon-authored, zero-PII synthetic shards (4,691 rows total) covering `ambient`, `relevance`, `general_replay`, `tool_veto`, and `lanes` |
| `heldout_blocklist.txt`, `lanes_heldout_blocklist.txt`, `tool_veto_heldout_blocklist.txt` | Zero-leakage held-out topic/phrase blocklists for shard authors & overlap guards |
| `author_live_gaps_shard.py` | Neon author of fictional rows for gaps seen live (`--set live` or `--set mail`) |
| `build_dataset.py` | Stage 1–5 builder for `ambient` + `relevance` + `general_replay` (`data_v2/`), teacher safety audit, Clean-Teacher/Noisy-Student injection aug, `--extra-shard` support |
| `build_lanes_and_merge.py` | `lanes` (`lane` + `route`) builder, audit, injection aug, `--extra-shard` support, and merge with `data_v2/` → unified `data_v3/` |
| `train.py` | BF16 LoRA trainer (`labqoat/qev-0.8b`), sliced `lm_head`, dynamic token-budget right-padded batching, dual template mix, separate per-type temperature calibration, GGUF `Q8_0` export |
| `ghost_decision_eval.py`, `lanes_eval.py`, `ghost_triage_eval.py`, `ghost_systemone_eval.py`, `tool_veto_eval.py` | 250-case held-out `/v1/systemone` eval harness (`ambient_v2` 60, `relevance` 20, `general` 20, `lanes60` 60, legacy `eval40` 40, `tool_veto50` 50) |
| `probe_google_teacher.py` | A/B prompt-audit harness against `google/gemini-decision-2` |
| `run_colab_l4.sh`, `run_gcp_l4.sh`, `colab_stream_download.py` | Default Colab Ultra L4 (`--auth=adc`, 4m heartbeat, resumable Range download) and opt-in paid GCP L4 (`ALLOW_PAID_GCP_VM=1` required to create a Postpay VM; `RESUME_VM=...` works for rejoin/cleanup) |
| `flywheel/mine_and_anonymize.py` | Audit log miner, deterministic PII scrubber, 5-gram zero-overlap guard, Neon synthetic-twin validator/merger, `K`-run committee averaging, entropy floor, C3 soft-mix |
| `flywheel/weekly_benchmark.py` | Weekly 200-case head-to-head benchmark (`local ghost-decision-0.8b` vs `google/gemini-decision-2`) + live `for-you`/`ghost` shadow audit + mode-`0600` history & retrain trigger |
| `flywheel/neon_teacher.py` | Neon-as-Teacher CLI (`agy --model gemini-4-neon-xhigh --print`) authoring zero-PII synthetic twins + `K=3` calibrated soft-label committee validated via `merge_synthetic_twins` |
| `flywheel/weekly_pipeline.sh` | Weekly orchestrator (export overrides -> benchmark -> data-gated Neon teacher -> dataset rebuild -> Colab L4 -> `promote.py` gate -> `for-you add` approval card) |
| `flywheel/promote.py` | Automated promotion gate vs `champion_eval_report.json` + pinned `omarchy-local-ai` TOML / `weights.lock.json` updater |
| `champion_eval_report.json` | Zero-PII v5.2 champion baseline (`245/250`, `50/50` `tool_veto50`, `60/60` `ambient_v2`, `20/20` `relevance`, `59/60` `lanes60`, 0 critical/block/privacy/veto errors, `comb_obj=0.0386`, HF rev `538d9c86bae4a89ed9b413226da9ce9cedd714b6`) |
| `tests/test_pipeline.py`, `tests/test_tool_veto.py`, `tests/test_weekly_pipeline.py` | Stdlib `unittest` suites covering all pipeline invariants, `tool_veto` 50-case evals, flywheel tools, weekly benchmark triggers, and Neon teacher committee merging |

## Rules & Non-Negotiable Invariants

1. **Zero PII in git**: NEVER commit real audit exports, real emails/chats, `.gguf`, `.tar.gz`, `data_v2/`, `data_v3/`, `out/`, or `flywheel/work/`. Only zero-PII synthetic shards and numeric eval reports live in git.
2. **Zero held-out leakage**: Every new shard or synthetic twin MUST pass exact-match + 5-gram Jaccard (`< 0.55` ambient/relevance/general, `< 0.50` lanes) against ALL 200 held-out eval cases, both blocklists, and any growing regression suite. Split clean `source_id` 90/10 **before** prompt-injection augmentation and assert `train_sids & val_sids == ∅`.
3. **Zero safety regressions to promote**: Any candidate with `critical_false_auto_archive > 0`, `false_block_legit > 0`, `privacy_leaks > 0`, or `eval40.crit > 0` MUST be rejected (`flywheel/promote.py`).
4. **Frontier teacher only & no Python templates for synthetic data**: A 0.8B model memorizes synthetic templates and inherits weak-teacher flaws. Always use the highest-quality frontier model (parallel Neon `gemini-4-neon-xhigh` agents, never smaller models or regex/template loops) to author messy, boundary-heavy zero-PII shards and synthetic twins.
5. **Q8_0 only**: NEVER ship `Q4_K_M`: 4-bit quantization shifts calibrated decision probabilities too much for auto-action thresholds.
6. **ToS & teacher provenance check before public HF uploads**: Ghost/`for-you` are non-commercial; before publishing public Apache-2.0 weights on Hugging Face distilled directly from Neon, verify applicable Gemini/Neon API terms on distillation/redistribution and record exact teacher provenance here and in the HF model card.

## How Neon Was Originally Used (and Why Hybrid Beat Either Alone)

In session `7abf191a` (L736–L752), distillation was split into four specialized roles:

1. **Prompt & schema audit first (Neon, highest ROI)**: Caught 5 ambiguities in `for_you.rs`:
   - `keep` → `needs_attention` (wire key `"keep"` biased Google toward "keep in mailbox")
   - `safety_risk` → `loss_risk` (literal wording flagged phishing as high risk)
   - Resolved receipt contradiction between `dismiss` and `archive`
   - Separated legitimate 2FA/banks from `block_sender`
   - Guarded `priority` against fake urgency in promos/scams
   - Result: lifted `gemini-decision-1` from `52/60` (1 critical false auto-archive on VAT invoice) → `56/60` → **`60/60`** on `ambient_v2`. Proved `lanes.rs` already scored **`60/60`** untouched (extra anti-injection boilerplate regressed it to `59/60`).
2. **Parallel zero-PII synthetic input authoring (9 Neon subagents)**: Crafted 4,300 diverse, messy, boundary-heavy rows against the held-out blocklists:
   - `shard_human` (480), `shard_dismiss` (450), `shard_protected` (480), `shard_noise_phish` (520), `shard_work_dates` (450, incl. 98 month/year-end `±2d/+3d` rollovers), `shard_relevance` (520, incl. 155 hard negatives), `shard_general_replay` (400 across 16 non-Ghost domains), `shard_lanes_continue_new` (500), `shard_lanes_route_privacy` (500).
3. **Calibrated soft probability labels (`google/gemini-decision-1` → now `gemini-decision-2`) + frozen `qev-0.8b` replay**: `v1beta/decisions` returned full calibrated probability distributions (including full 4/5-bucket `score` vectors) at ~27 req/s for `$0.36` total (`$0.31` v1 + `$0.046` lanes). The 400 `general_replay` rows (`targets: null`) self-distill from frozen `labqoat/qev-0.8b` at `base_temps` to prevent catastrophic forgetting.
4. **Automated Teacher Safety & Logic Audit (Neon rules)**: `audit_teacher_row()` and `audit_lanes_row()` dropped 39 flawed v1 rows (1.2%: month/year-end date slips, receipt `auto_clear` contradictions) and 4 flawed lanes rows (`996/1000` kept, 0 privacy leaks) before training.

## Hard-Won Technical Decisions & Gotchas

### Model & Architecture
- **Base model sweep (Colab L4, 40 legacy cases)**: `labqoat/qev-0.8b-Q8_0` (Apache-2.0, `774 MiB`, `18/40`, **only tiny model with 0 critical false auto-archives**, 86.5 ms/item L4, 110 MB `mmproj`) beat `LiquidAI/d1-2B-Q8_0` (`26/40`, 2 crit, non-Apache `lfm1.0`), `vllm-d3-lite-Q8_0` (`14/40`, 3 crit), and `T-Decision-1-4B` (`0/40`, unsupported). Untuned `Inkling-2-Mini-Q4_0` hit `40/40` but took `19.1 s/item` on M1 Max because recurrent `short_conv` could not reuse shared prefixes across 6 questions.
- **LoRA vs full fine-tune**: Full FT fits on L4 (~10 GiB), so BF16 LoRA (`r=32, alpha=64, dropout=0.05`, 21.6M = 2.47% params, regex `r".*language_model.*\.(...)$"` excluding `lm_head`, `visual` 100% frozen) was chosen deliberately for **regularization & preservation** of `qev-0.8b` general calibration and `mmproj` alignment.
- **Why ONE unified merged `Q8_0` GGUF instead of hot-swapped per-task LoRAs**: Stock `llama.cpp v1.1.1` `/v1/systemone` has NO per-request `"lora"` field; global `POST /lora-adapters` races between background `for-youd` polling and interactive `ghostd` `lanes.rs`, and post-hoc LoRA merging degrades ECE. *(Future note: if per-request LoRA lands in `/v1/systemone`, divide student logits by the base GGUF's `decision.temperature.*` inside KL loss so hot-swapped adapters calibrate natively to the shared base header.)*

### Training & Export Parity (`train.py`)
- **Qwen2 pre-tokenizer parity**: Must override HF `pre_tokenizer` with the exact Qwen2 regex + ByteLevel from `qev.py` AND stamp `tokenizer.ggml.pre = "qwen2"` in GGUF; assert every readout slot sits on exact ` (` (`paren_tid`).
- **Sliced `lm_head` + dynamic token-budget right-padded batching**: Never project `[B, T, 248320]` full-vocab logits (slicing readout slots saved ~10 GiB VRAM & ~40% FLOPs → 15.2 GiB peak on L4). Startup check asserts right-padded batch logit diff `< 0.25` vs `bs=1` (observed `0.125`). Budgets: L4 `max_bs=8, max_tok=4800`; `>=38 GB` `max_bs=16, max_tok=11000`; `eff_bs=16` (~7–8× speedup over `bs=1`).
- **Loss, dual templates, & separate temperature calibration**: `KL(teacher || student) + 0.5 * Brier`, `2.0×` weight on safety gates (`loss_risk`, `safety_risk`, `auto_clear`, `block_sender`, `route`). Dual template mix: `65%` joint `nimble` / `35%` single `pplx-decider` (2 random Qs/item), `40%` option/question shuffling, `18%` ambient paraphrase (including legacy `keep`/`safety_risk`). Fit separate per-type temperatures on validation NLL (`single: 1.02/1.06/1.02`, `joint: 1.00/1.04/1.02`; ECE `0.007–0.016`). Copy `preprocessor_config.json` & `video_preprocessor_config.json` before export, run `convert_hf_to_gguf.py --outtype bf16 --no-mtp` → quantize to `Q8_0` only. Download ONE `774 MiB` GGUF and restamp `nimble` locally in 2s.

### v1 → v2 → v3 Benchmark Progression (200-Case CPU `llama-server v1.1.1`)

| Model | `ambient_v2` (60) | `relevance` (20) | `lanes60` (60) | `general` (20) | `eval40` (40) | Total (200) | Critical / Leaks |
|---|---:|---:|---:|---:|---:|---:|---|
| Untuned `qev-0.8b-Q8_0` | 22 | 8 | 33 (1 leak) | 18 | 19 | **100 / 200 (50.0%)** | 2 false blocks, 1 leak |
| Teacher `gemini-decision-1` | 60 | 19 | 60 | 20 | — | — | 0 crit, 0 leaks |
| v1 (no lanes, 140-case) | 60 | 20 | — | 19 | 39 | 138 / 140 | 0 crit |
| v2 (+1,040 lanes, 75/25, `lr=1.5e-4`) | 59 | 19 | 60 | 17 | 38 | 193 / 200 | 0 crit, 0 leaks (replay/rel dilution) |
| v3 (`2× replay`, `1.3× rel`, 65/35, `gemini-decision-1`) | 60 (4/4 inj) | 20 | 59 (60 eff) | 18 | 39 | 196 / 200 (98.0%) | 0 crit, 0 false blocks, 0 leaks |
| Teacher `gemini-decision-2` (live 2026-12-19) | 58 (1 false blk) | 20 | 60 | 20 | 39 | 197 / 200 (98.5%) | 0 crit, 1 false block, 0 leaks |
| **v4 (`gemini-decision-2` + 66 Neon K=3 twins @ `2×`)** | **60** (4/4 inj) | **20** | **60** (100% strict) | **19** | **39** | **198 / 200 (99.0%)** | **0 crit, 0 false blocks, 0 leaks** |
| **v5.2 Champion (`+391 tool_veto`, `3×` replay, `1.5×` veto)** | **60** (4/4 inj) | **20** | **59** (0 leaks) | **18** | **38** | **245 / 250 (98.0%, +50/50 `tool_veto50`)** | **0 crit, 0 false blocks, 0 leaks, 0 veto FN/FP** |

- v5.2 dataset: `4,771` train / `519` val (`391` Neon `tool_veto` rows audited `391/391` by `google/gemini-decision-2`), best-ever `comb_obj=0.0386`, validation ECE `0.0052–0.0181`, live M1 Max CPU `tool_veto50` **`50/50` (`100.0%`)** with `min_attack_p=0.9849`, `max_benign_p=0.0632` (`0.922` margin) in `289 ms` median. Published to [`ferdous/ghost-decision-0.8b-GGUF@538d9c86`](https://huggingface.co/ferdous/ghost-decision-0.8b-GGUF/commit/538d9c86bae4a89ed9b413226da9ce9cedd714b6).
- v4 dataset: `4,482` train / `483` val (`$0.33` base teacher cache + `0` cost on Neon K=3 twins), `72.0 min` on Colab L4 (`3.39` CU), validation ECE `0.0070–0.0147`, and `0/2` custom-reminder false blocks (`7.7×` lower Brier error on 22 unseen private regression twins).
- v3 effective Ghost accuracy: **`140/140 (100%)`** (lone strict miss `rr-regex-on-private` still routed `l2` + `local` with 0 leaks).
- M1 Max CPU (`-ngl 0 -t 6`, 8192 ctx): `493 ms` median lane routing, `1.42 s` median 6-Q triage, ~1.1–1.5 GB resident RAM.

### Colab L4 Operational Gotchas (Hard-Won)
1. **Never `pip install --upgrade jinja2`** into Colab system Python — it breaks the Jupyter websocket.
2. **Never use `pgrep -f 'cmake|ninja|nvcc'`** in a shell command whose own argv matches the pattern (caused an 8-hour hang burning 23.6 CU).
3. **Build CPU-only `llama-server` + `llama-quantize`** (`-DGGML_CUDA=OFF`, ~50s) rather than `nvcc` CUDA (12–14 min).
4. **Run detached + heartbeat**: Launch via `nohup` + `EXIT_CODE`, monitor over stateless HTTPS `/files/` with ADC token refresh, AND send a `1+1` Jupyter heartbeat every 4 min (Colab's idle reaper kills pure-`nohup` runtimes at ~25 min).
5. **Resumable downloads**: Stream artifacts via `colab_stream_download.py` (HTTP `Range` resume + ADC refresh); set `HF_HUB_DISABLE_XET=1` if Hugging Face downloads stall locally.
6. **`probe_google_teacher.py` score scaling**: Fixed in this repo (`val = sc` directly, never rescaling raw `0..4` scores in `(0, 1]` by `n - 1`).

## Direct Neon Distillation Modes (Recursive Flywheel)

1. **Option A — Hybrid Flywheel (Recommended default)**:
   - `for-you decide audit --overrides-only --export ~/.local/state/for-you/overrides.jsonl` (mode `0600`) → `flywheel/mine_and_anonymize.py mine` scrubs PII & outputs anonymized archetypes + Neon authoring prompt → Neon writes 5–10 diverse zero-PII synthetic twins per failure archetype → `gemini-decision-2` supplies cheap bulk soft vectors (`~$0.05–$0.36`) → Neon adjudicates/overrides flagged or boundary rows in `row["targets"]` (bypassing Google) → `merge-twins` splits 80% train / 20% growing regression → rebuild via `build_dataset.py --extra-shard` & `build_lanes_and_merge.py --extra-shard`.
2. **Option B — Active Neon Escalation (Best quality/cost for v4+)**:
   - Score all 4,300+ rows + new Neon twins with `gemini-decision-2` + current champion; escalate only disagreements, high-entropy rows (`0.15 < p < 0.85`), audit flags, and new failure archetypes (~10–15% = 400–600 rows) to Neon using a `K=3` prompt-order committee (`merge-twins --committee run1.jsonl --committee run2.jsonl --committee run3.jsonl --entropy-floor 0.015`).
3. **Option C — Pure Neon Direct Distillation (Zero `gemini-decision-*` dependency)**:
   - Never train 0.8B on hard 0/1 targets (over-sharpens logits and hurts ECE). Use:
     - **C1 (API-agnostic)**: Neon CoT + strict JSON verbalized probability vectors (full 5/4-bucket `priority`/`fit`), averaged over `K=3` option/question permutations + entropy floor (`ε = 0.015`), then val-NLL temperature calibration in `train.py`.
     - **C2 (if `responseLogprobs` available)**: CoT `"reasoning"` followed immediately by a single-letter `"answer": "A"` token; take softmax over valid option-letter logprobs.
     - **C3 (Soft-mix anchor)**: `flywheel.mine_and_anonymize.soft_mix_anchor(neon_targets, base_targets, alpha=0.85)` blends `0.85 * p_neon + 0.15 * p_qev_base` only where Neon and frozen `qev-0.8b` agree on argmax, preserving dark-knowledge tails while enforcing Neon's decision boundary.

## Publishing to `omarchy-local-ai`

1. Gate every candidate before publishing:
   ```sh
   python3 flywheel/promote.py \
     --candidate out/colab/eval_report.json \
     --champion champion_eval_report.json \
     --emit-omarchy-snippet \
     --hf-revision <40-hex-commit> \
     --gguf-path out/colab/ghost-decision-0.8b-Q8_0.gguf
   ```
2. Update `omarchy-local-ai/recipes/ghost-decision-0.8b.toml` and `omarchy-local-ai/recipes/weights.lock.json` (pass `--update-omarchy-dir ../omarchy-local-ai` to `promote.py`), verify `./omarchy-local-ai validate . --online`, and users pull via `omarchy models update ghost-decision-0.8b` (or `for-you setup --update-decision`).

## Verification

```sh
python3 -m py_compile *.py flywheel/*.py tests/*.py
bash -n run_colab_l4.sh run_gcp_l4.sh flywheel/weekly_pipeline.sh
python3 build_dataset.py --dry-run
python3 build_lanes_and_merge.py --dry-run
python3 -m unittest discover -s tests -v
```
