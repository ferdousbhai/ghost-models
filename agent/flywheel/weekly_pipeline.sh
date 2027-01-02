#!/usr/bin/env bash
# Weekly benchmark & data-gated Neon-as-Teacher continuous training pipeline for `ghost-agent-e2b`.
#
# Usage:
#   agent/flywheel/weekly_pipeline.sh [--auto | --benchmark-only | --force-train] [--dry-run] [--start-if-stopped] [--backend colab|gcp]
#
# Safety invariants:
# - Default GPU backend is Colab Ultra (`run_colab_l4.sh`, `--auth=adc`). Passing `--backend gcp` requires explicit `ALLOW_PAID_GCP_VM=1`.
# - Local inference stays untouched unless `--start-if-stopped` is explicitly passed (which stops after eval to keep 0 idle RAM).
# - Raw local logs are read-only; scrubbed outputs stay mode 0600 under ~/.local/state/ghost-models/agent/ (never in git).
# - Frontier Neon (`gemini-4-neon-xhigh`) receives ONLY scrubbed zero-PII failure archetypes + aggregate weak tracks.
# - GPU training runs only when triggered (or --force-train) and always cleans up its ephemeral VM on exit.
# - NEVER uploads to Hugging Face or swaps live weights without explicit human approval:
#   surfaces a summary card in `for-you add` behind one human "go" gate.
set -euo pipefail
umask 077

AGENT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODE="auto"
DRY_RUN=0
START_IF_STOPPED=0
BACKEND="colab"

while (($# > 0)); do
  case "$1" in
    --auto) MODE="auto"; shift ;;
    --benchmark-only) MODE="benchmark-only"; shift ;;
    --force-train) MODE="force-train"; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --start-if-stopped) START_IF_STOPPED=1; shift ;;
    --backend) BACKEND="${2:?missing backend (colab|gcp)}"; shift 2 ;;
    -h|--help)
      sed -n '2,14p' "$0"
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

case "$BACKEND" in
  colab|gcp) ;;
  *) echo "Unknown --backend value: $BACKEND (expected colab|gcp)" >&2; exit 2 ;;
esac

if [[ "$BACKEND" == "gcp" && "$MODE" != "benchmark-only" && "${ALLOW_PAID_GCP_VM:-0}" != "1" ]]; then
  echo "Refusing --backend gcp without ALLOW_PAID_GCP_VM=1 (Compute Engine is billed postpay and not covered by Google Cloud hard spend caps; omit --backend to use free Colab Ultra via run_colab_l4.sh)." >&2
  exit 2
fi

STATE_PARENT="${XDG_STATE_HOME:-$HOME/.local/state}/ghost-models"
STATE_ROOT="$STATE_PARENT/agent"
RUN_DATE="$(date -u +%Y-%m-%d)"
RUN_DIR="$STATE_ROOT/runs/$RUN_DATE"
mkdir -p "$STATE_ROOT" "$RUN_DIR"
chmod 700 "$STATE_PARENT" "$STATE_ROOT" "$STATE_ROOT/runs" "$RUN_DIR"

post_for_you() {
  local title="$1"
  local snippet="$2"
  if command -v for-you >/dev/null 2>&1; then
    for-you add "$title" \
      --id "ghost-agent:weekly" \
      --source "ghost-agent" \
      --from "weekly-pipeline" \
      --snippet "$snippet" >/dev/null 2>&1 || true
  fi
}

cd "$AGENT_ROOT"

echo "=== 1. Running weekly Ghost Agent benchmark & local failure scan ==="
BENCH_ARGS=(--out-dir "$RUN_DIR")
(( START_IF_STOPPED )) && BENCH_ARGS+=(--start-if-stopped)
python3 flywheel/weekly_benchmark.py "${BENCH_ARGS[@]}"
cp "$RUN_DIR/latest_benchmark.json" "$STATE_ROOT/latest_benchmark.json"
cp "$RUN_DIR/latest_benchmark.md" "$STATE_ROOT/latest_benchmark.md"
chmod 600 "$STATE_ROOT/latest_benchmark.json" "$STATE_ROOT/latest_benchmark.md"

SUMMARY_JSON="$(python3 - "$RUN_DIR/latest_benchmark.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
loc = d.get("local")
champ = d.get("champion") or {}
trig = d.get("trigger") or {}
aud = d.get("live_audit") or {}
l_str = f"{loc.get('total_ok','?')}/{loc.get('total_n',40)}" if loc else d.get("local_status", "skipped")
c_str = f"{champ.get('total_ok','?')}/{champ.get('total_n',40)}"
print(json.dumps({
    "train_recommended": bool(trig.get("train_recommended")),
    "reasons": ", ".join(trig.get("reasons") or []),
    "local": l_str,
    "local_error": str(d.get("local_error") or ""),
    "champion": c_str,
    "mined_failures": aud.get("mined_failures", 0),
    "since_iso": aud.get("since_iso", ""),
}))
PY
)"

TRAIN_REC="$(python3 -c 'import json,sys; print("1" if json.loads(sys.argv[1])["train_recommended"] else "0")' "$SUMMARY_JSON")"
REASONS="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["reasons"])' "$SUMMARY_JSON")"
LOCAL_SCORE="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["local"])' "$SUMMARY_JSON")"
LOCAL_ERROR="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["local_error"])' "$SUMMARY_JSON")"
CHAMP_SCORE="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["champion"])' "$SUMMARY_JSON")"
MINED="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["mined_failures"])' "$SUMMARY_JSON")"
SINCE_ISO="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["since_iso"])' "$SUMMARY_JSON")"

if [[ "$MODE" == "benchmark-only" ]] || { [[ "$MODE" == "auto" ]] && [[ "$TRAIN_REC" != "1" ]]; }; then
  echo "=== Benchmark complete; skipping retraining (mode=$MODE, train_recommended=$TRAIN_REC, reasons=$REASONS) ==="
  SNIPPET="Mined failures: $MINED · Retrain skipped ($REASONS). Report: $STATE_ROOT/latest_benchmark.md"
  [[ -n "$LOCAL_ERROR" ]] && SNIPPET="$LOCAL_ERROR · $SNIPPET"
  post_for_you \
    "Ghost Agent weekly benchmark: Local $LOCAL_SCORE (champion $CHAMP_SCORE)" \
    "$SNIPPET"
  exit 0
fi

if (( DRY_RUN )); then
  echo "=== DRY RUN: would mine scrubbed archetypes, author Neon twins, rebuild data/, train on $BACKEND L4, and run promote.py ==="
  exit 0
fi

echo "=== 2. Scrubbing PII & mining local failure archetypes ==="
WORK_DIR="$AGENT_ROOT/flywheel/work/weekly_$RUN_DATE"
MINE_DIR="$WORK_DIR/mine"
NEON_DIR="$WORK_DIR/neon"
mkdir -p "$WORK_DIR" "$MINE_DIR" "$NEON_DIR"
chmod 700 "$WORK_DIR" "$MINE_DIR" "$NEON_DIR"

MINE_ARGS=(--out-dir "$MINE_DIR")
[[ -n "$SINCE_ISO" ]] && MINE_ARGS+=(--since "$SINCE_ISO")
[[ -f "$RUN_DIR/eval40_local.json" ]] && MINE_ARGS+=(--eval-report "$RUN_DIR/eval40_local.json")
[[ -f "$STATE_ROOT/pii_blocklist.txt" ]] && MINE_ARGS+=(--pii-blocklist "$STATE_ROOT/pii_blocklist.txt")
python3 flywheel/mine_and_anonymize.py mine "${MINE_ARGS[@]}"

echo "=== 3. Authoring zero-PII 3-tool synthetic twins with frontier Neon ==="
NEON_ARGS=(
  --out-dir "$NEON_DIR"
  --archetypes "$MINE_DIR/anonymized_archetypes.json"
  --prompt-md "$MINE_DIR/neon_authoring_prompt.md"
  --benchmark "$RUN_DIR/latest_benchmark.json"
)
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
    "Ghost Agent weekly retrain paused (0 valid Neon twins)" \
    "Local $LOCAL_SCORE (champion $CHAMP_SCORE); inspect $WORK_DIR"
  exit 1
fi

echo "=== 4. Rebuilding 3-tool dataset (Neon extra shard weighted 2x) ==="
python3 author_neon_dataset.py build --extra-shard "$TWINS_SHARD" --override-weight 2

echo "=== 5. Running detached L4 BF16 LoRA training & 40-case Q4_K_M eval ($BACKEND) ==="
if [[ "$BACKEND" == "gcp" ]]; then
  bash run_gcp_l4.sh google/gemma-4-E2B-it ghost-agent-e2b Q4_K_M
  CAND_REPORT="out/gcp/eval40_ghost-agent-e2b_Q4_K_M.json"
  CAND_GGUF="out/gcp/ghost-agent-e2b-Q4_K_M.gguf"
else
  bash run_colab_l4.sh google/gemma-4-E2B-it ghost-agent-e2b Q4_K_M
  CAND_REPORT="out/colab/eval40_ghost-agent-e2b_Q4_K_M.json"
  CAND_GGUF="out/colab/ghost-agent-e2b-Q4_K_M.gguf"
fi

echo "=== 6. Promotion gate (flywheel/promote.py) ==="
PROMOTE_OUT="$RUN_DIR/promote_decision.json"
if python3 flywheel/promote.py \
  --candidate "$CAND_REPORT" \
  --champion champion_e2b_eval_report.json \
  --gguf-path "$CAND_GGUF" > "$PROMOTE_OUT"; then
  chmod 600 "$PROMOTE_OUT"
  python3 flywheel/weekly_benchmark.py --advance-cursor >/dev/null
  post_for_you \
    "Ghost Agent weekly candidate PASSED gate: ready for your go" \
    "Local $LOCAL_SCORE (champion $CHAMP_SCORE); candidate Q4_K_M ready at $AGENT_ROOT/$CAND_GGUF (review $PROMOTE_OUT before HF upload/local swap)"
else
  chmod 600 "$PROMOTE_OUT" || true
  python3 flywheel/weekly_benchmark.py --advance-cursor >/dev/null
  post_for_you \
    "Ghost Agent weekly candidate REJECTED by safety/accuracy gate" \
    "Champion kept untouched (Local $LOCAL_SCORE vs champion $CHAMP_SCORE). Details: $PROMOTE_OUT"
fi
