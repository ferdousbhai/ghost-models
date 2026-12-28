#!/usr/bin/env bash
# Weekly benchmark (local ghost-decision-0.8b vs Google Decision API) +
# data-gated Neon-as-Teacher continuous training pipeline on Colab L4.
#
# Usage:
#   flywheel/weekly_pipeline.sh [--auto | --benchmark-only | --force-train] [--dry-run]
#
# Safety invariants:
# - Runtime stays 100% local (`ghost-decision-0.8b`).
# - Raw audit exports stay strictly mode 0600 under ~/.local/state/ghost-decision/ (never in git).
# - Neon receives ONLY scrubbed zero-PII failure archetypes + aggregate suite gaps.
# - Colab L4 runs only when triggered (or --force-train) and always stops VM cleanly via trap.
# - NEVER uploads to Hugging Face or swaps live weights without explicit human approval:
#   surfaces a summary card in `for-you add` with exact Local vs Candidate vs Google scores.
set -euo pipefail
umask 077

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODE="auto"
DRY_RUN=0

while (($# > 0)); do
  case "$1" in
    --auto) MODE="auto"; shift ;;
    --benchmark-only) MODE="benchmark-only"; shift ;;
    --force-train) MODE="force-train"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

STATE_ROOT="${XDG_STATE_HOME:-$HOME/.local/state}/ghost-decision"
RUN_DATE="$(date -u +%Y-%m-%d)"
RUN_DIR="$STATE_ROOT/runs/$RUN_DATE"
mkdir -p "$STATE_ROOT" "$RUN_DIR"
chmod 700 "$STATE_ROOT" "$STATE_ROOT/runs" "$RUN_DIR"

post_for_you() {
  local title="$1"
  local snippet="$2"
  if command -v for-you >/dev/null 2>&1; then
    for-you add "$title" \
      --id "ghost-decision:weekly" \
      --source "ghost-decision" \
      --from "weekly-pipeline" \
      --snippet "$snippet" >/dev/null 2>&1 || true
  fi
}

cd "$REPO_ROOT"

echo "=== 1. Exporting local override & shadow-disagreement audits (mode 0600) ==="
FY_EXPORT="$RUN_DIR/for_you_audit.jsonl"
FY_SHADOW_JSON="$RUN_DIR/for_you_shadow_audit.json"
GHOST_EXPORT="$RUN_DIR/ghost_lanes_overrides.jsonl"
INPUT_ARGS=()
SHADOW_ARGS=()

HAS_GOOGLE_KEY=0
if python3 -c 'import probe_google_teacher as pg; pg.resolve_google_key()' >/dev/null 2>&1; then
  HAS_GOOGLE_KEY=1
fi

if command -v for-you >/dev/null 2>&1; then
  if (( HAS_GOOGLE_KEY )); then
    if for-you decide audit --teacher --sample 40 --export "$FY_EXPORT" --json > "$FY_SHADOW_JSON" 2>/dev/null && [[ -s "$FY_EXPORT" ]]; then
      chmod 600 "$FY_EXPORT" "$FY_SHADOW_JSON"
      INPUT_ARGS+=(--input "$FY_EXPORT")
      SHADOW_ARGS+=(--shadow-audit "$FY_SHADOW_JSON")
    fi
  else
    if for-you decide audit --overrides-only --export "$FY_EXPORT" >/dev/null 2>&1 && [[ -s "$FY_EXPORT" ]]; then
      chmod 600 "$FY_EXPORT"
      INPUT_ARGS+=(--input "$FY_EXPORT")
    fi
  fi
fi
if command -v ghost >/dev/null 2>&1; then
  if ghost decide audit --overrides-only --export "$GHOST_EXPORT" >/dev/null 2>&1 && [[ -s "$GHOST_EXPORT" ]]; then
    chmod 600 "$GHOST_EXPORT"
    INPUT_ARGS+=(--input "$GHOST_EXPORT")
  fi
fi

echo "=== 2. Running weekly head-to-head benchmark (Local 0.8B vs Google Decision API) ==="
python3 flywheel/weekly_benchmark.py --out-dir "$RUN_DIR"
cp "$RUN_DIR/latest_benchmark.json" "$STATE_ROOT/latest_benchmark.json"
cp "$RUN_DIR/latest_benchmark.md" "$STATE_ROOT/latest_benchmark.md"
chmod 600 "$STATE_ROOT/latest_benchmark.json" "$STATE_ROOT/latest_benchmark.md"

SUMMARY_JSON="$(python3 - "$RUN_DIR/latest_benchmark.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
loc = d.get("local") or {}
goo = d.get("google") or {}
trig = d.get("trigger") or {}
aud = d.get("live_audit") or {}
l_str = f"{loc.get('total_ok','?')}/{loc.get('total_n',200)}" if loc else "unreachable"
g_str = f"{goo.get('total_ok','?')}/{goo.get('total_n',200)}" if goo else d.get("google_status", "skipped")
print(json.dumps({
    "train_recommended": bool(trig.get("train_recommended")),
    "reasons": ", ".join(trig.get("reasons") or []),
    "local": l_str,
    "google": g_str,
    "overrides": aud.get("pending_overrides_total", 0),
    "google_ok": bool(goo),
}))
PY
)"

TRAIN_REC="$(python3 -c 'import json,sys; print("1" if json.loads(sys.argv[1])["train_recommended"] else "0")' "$SUMMARY_JSON")"
REASONS="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["reasons"])' "$SUMMARY_JSON")"
LOCAL_SCORE="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["local"])' "$SUMMARY_JSON")"
GOOGLE_SCORE="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["google"])' "$SUMMARY_JSON")"
OVERRIDES="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["overrides"])' "$SUMMARY_JSON")"
GOOGLE_OK="$(python3 -c 'import json,sys; print("1" if json.loads(sys.argv[1])["google_ok"] else "0")' "$SUMMARY_JSON")"

if [[ "$MODE" == "benchmark-only" ]] || { [[ "$MODE" == "auto" ]] && [[ "$TRAIN_REC" != "1" ]]; }; then
  echo "=== Benchmark complete; skipping retraining (mode=$MODE, train_recommended=$TRAIN_REC, reasons=$REASONS) ==="
  post_for_you \
    "Ghost Decision weekly benchmark: Local $LOCAL_SCORE vs Google $GOOGLE_SCORE" \
    "Overrides: $OVERRIDES · Retrain skipped ($REASONS). Report: $STATE_ROOT/latest_benchmark.md"
  exit 0
fi

if (( DRY_RUN )); then
  echo "=== DRY RUN: would mine overrides, run Neon teacher (K=3), rebuild datasets, train Colab L4, and run promote.py ==="
  exit 0
fi

echo "=== 3. Scrubbing PII & mining failure archetypes ==="
WORK_DIR="$REPO_ROOT/flywheel/work/weekly_$RUN_DATE"
MINE_DIR="$WORK_DIR/mine"
NEON_DIR="$WORK_DIR/neon"
mkdir -p "$WORK_DIR" "$MINE_DIR" "$NEON_DIR"
chmod 700 "$WORK_DIR" "$MINE_DIR" "$NEON_DIR"

MINE_ARGS=(--out-dir "$MINE_DIR" --include-uncertain)
if [[ -f "$STATE_ROOT/pii_blocklist.txt" ]]; then
  MINE_ARGS+=(--pii-blocklist "$STATE_ROOT/pii_blocklist.txt")
fi
if (( ${#SHADOW_ARGS[@]} > 0 )); then
  MINE_ARGS+=("${SHADOW_ARGS[@]}")
fi
if (( ${#INPUT_ARGS[@]} > 0 )); then
  python3 flywheel/mine_and_anonymize.py mine "${INPUT_ARGS[@]}" "${MINE_ARGS[@]}"
fi

echo "=== 4. Authoring zero-PII synthetic twins & K=3 soft labels with Neon as teacher ==="
NEON_ARGS=(
  --benchmark "$RUN_DIR/latest_benchmark.json"
  --out-dir "$NEON_DIR"
  --committee 3
)
[[ -f "$MINE_DIR/anonymized_archetypes.json" ]] && NEON_ARGS+=(--archetypes "$MINE_DIR/anonymized_archetypes.json")
[[ -f "$MINE_DIR/neon_authoring_prompt.md" ]] && NEON_ARGS+=(--prompt-md "$MINE_DIR/neon_authoring_prompt.md")
[[ -f "$STATE_ROOT/pii_blocklist.txt" ]] && NEON_ARGS+=(--pii-blocklist "$STATE_ROOT/pii_blocklist.txt")
[[ -f "$STATE_ROOT/regression_twins.jsonl" ]] && NEON_ARGS+=(--existing-regression "$STATE_ROOT/regression_twins.jsonl")

python3 flywheel/neon_teacher.py "${NEON_ARGS[@]}"

TWINS_SHARD="$NEON_DIR/merged/train_twins.jsonl"
if [[ -s "$NEON_DIR/merged/regression_twins.jsonl" ]]; then
  cp "$NEON_DIR/merged/regression_twins.jsonl" "$STATE_ROOT/regression_twins.jsonl"
  chmod 600 "$STATE_ROOT/regression_twins.jsonl"
fi

if [[ ! -s "$TWINS_SHARD" ]]; then
  echo "No valid Neon twins survived zero-PII / zero-overlap guards; aborting retrain." >&2
  post_for_you \
    "Ghost Decision weekly retrain paused (0 valid Neon twins)" \
    "Local $LOCAL_SCORE vs Google $GOOGLE_SCORE; inspect $WORK_DIR"
  exit 1
fi

echo "=== 5. Rebuilding data_v2 and data_v3 (Neon extra shard weighted 2x) ==="
if [[ "$GOOGLE_OK" != "1" ]] && [[ ! -f "$REPO_ROOT/data_v2/teacher_cache.jsonl" ]]; then
  echo "Google API key missing and no cached base teacher labels in data_v2/teacher_cache.jsonl; save key to ~/.config/for-you/gemini-api-key first." >&2
  post_for_you \
    "Ghost Decision weekly retrain needs Google API key for base cache" \
    "Local $LOCAL_SCORE · Neon twins ready at $TWINS_SHARD · Save key (mode 0600) to ~/.config/for-you/gemini-api-key"
  exit 0
fi

python3 build_dataset.py --extra-shard "$TWINS_SHARD" --override-weight 2
python3 build_lanes_and_merge.py --extra-shard "$TWINS_SHARD" --override-weight 2

echo "=== 6. Running detached Colab L4 BF16 LoRA training & 200-case Q8_0 eval ==="
./run_colab_l4.sh data_v3

echo "=== 7. Promotion gate (flywheel/promote.py) ==="
PROMOTE_OUT="$RUN_DIR/promote_decision.json"
if python3 flywheel/promote.py \
  --candidate out/colab/training_report.json \
  --champion champion_eval_report.json \
  --gguf-path out/colab/ghost-decision-0.8b-Q8_0.gguf > "$PROMOTE_OUT"; then
  chmod 600 "$PROMOTE_OUT"
  post_for_you \
    "Ghost Decision weekly candidate PASSED gate: ready for your go" \
    "Local $LOCAL_SCORE vs Google $GOOGLE_SCORE; candidate Q8_0 ready at $REPO_ROOT/out/colab/ghost-decision-0.8b-Q8_0.gguf (review $PROMOTE_OUT before HF upload/local swap)"
else
  chmod 600 "$PROMOTE_OUT" || true
  post_for_you \
    "Ghost Decision weekly candidate REJECTED by safety/accuracy gate" \
    "Champion kept untouched (Local $LOCAL_SCORE vs Google $GOOGLE_SCORE). Details: $PROMOTE_OUT"
fi
