#!/usr/bin/env bash
# Unified weekly benchmark and data-gated Neon-as-Teacher continuous training
# pipeline for both Ghost models (`decision/` and `agent/`).
# Defaults strictly to free Colab Ultra (`run_colab_l4.sh`, `--auth=adc`);
# `--backend gcp` (agent only) requires explicit `ALLOW_PAID_GCP_VM=1`.
#
# Usage:
#   flywheel/weekly_pipeline.sh [--model all|decision|agent] [--auto|--benchmark-only|--force-train] [--dry-run] [--start-if-stopped] [--backend colab|gcp]
set -euo pipefail
umask 077

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARGET="all"
MODE="--auto"
BACKEND_VAL="colab"
DRY_RUN=()
AGENT_EXTRA=()

while (($# > 0)); do
  case "$1" in
    --model) TARGET="${2:?missing model (all|decision|agent)}"; shift 2 ;;
    --auto|--benchmark-only|--force-train) MODE="$1"; shift ;;
    --dry-run) DRY_RUN=(--dry-run); shift ;;
    --start-if-stopped) AGENT_EXTRA+=(--start-if-stopped); shift ;;
    --backend)
      BACKEND_VAL="${2:?missing backend (colab|gcp)}"
      case "$BACKEND_VAL" in
        colab|gcp) AGENT_EXTRA+=(--backend "$BACKEND_VAL") ;;
        *) echo "Unknown --backend value: $BACKEND_VAL (expected colab|gcp)" >&2; exit 2 ;;
      esac
      shift 2
      ;;
    -h|--help)
      sed -n '2,8p' "$0"
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

case "$TARGET" in
  all|decision|agent) ;;
  *) echo "Unknown --model value: $TARGET (expected all|decision|agent)" >&2; exit 2 ;;
esac

if [[ "$BACKEND_VAL" == "gcp" && "$MODE" != "--benchmark-only" && "$TARGET" != "decision" && "${ALLOW_PAID_GCP_VM:-0}" != "1" ]]; then
  echo "Refusing --backend gcp without ALLOW_PAID_GCP_VM=1 (Compute Engine is billed postpay and not covered by Google Cloud hard spend caps; omit --backend to use free Colab Ultra via run_colab_l4.sh)." >&2
  exit 2
fi

RC=0

if [[ "$TARGET" == "all" || "$TARGET" == "decision" ]]; then
  echo "============================================================"
  echo "  Ghost Models Weekly Flywheel: decision (ghost-decision-0.8b)"
  echo "============================================================"
  if ! bash "$REPO_ROOT/decision/flywheel/weekly_pipeline.sh" "$MODE" "${DRY_RUN[@]}"; then
    echo "decision weekly pipeline returned non-zero exit status" >&2
    RC=1
  fi
fi

if [[ "$TARGET" == "all" || "$TARGET" == "agent" ]]; then
  echo "============================================================"
  echo "  Ghost Models Weekly Flywheel: agent (ghost-agent-e2b)"
  echo "============================================================"
  if ! bash "$REPO_ROOT/agent/flywheel/weekly_pipeline.sh" "$MODE" "${DRY_RUN[@]}" "${AGENT_EXTRA[@]}"; then
    echo "agent weekly pipeline returned non-zero exit status" >&2
    RC=1
  fi
fi

exit "$RC"
