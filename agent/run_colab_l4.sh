#!/usr/bin/env bash
# Detached Colab L4 BF16 LoRA trainer + GGUF (Q4_K_M + frozen mmproj) exporter + held-out eval for ghost-agent-e2b.
# Usage:
#   bash run_colab_l4.sh [base_model] [slug] [quants]
# Example:
#   bash run_colab_l4.sh google/gemma-4-E2B-it ghost-agent-e2b Q4_K_M
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BASE_MODEL="${1:-google/gemma-4-E2B-it}"
SLUG="${2:-ghost-agent-e2b}"
QUANTS="${3:-Q4_K_M}"
EXPORT_MMPROJ="${EXPORT_MMPROJ:-1}"
MMPROJ_OUTTYPE="${MMPROJ_OUTTYPE:-f16}"
DATA_DIR="${DATA_DIR:-$SCRIPT_DIR/data}"
OUT="$SCRIPT_DIR/out/colab"
COLAB=("${COLAB_BIN:-$HOME/.local/bin/colab}" --auth=adc)
COLAB_PY="${COLAB_PYTHON:-$HOME/.local/share/uv/tools/google-colab-cli/bin/python3}"
SESS="${COLAB_SESSION:-ghost-agent-train}"
GPU_LIST="${COLAB_GPU:-L4,A100,G4,T4}"

mkdir -p "$OUT"
[[ -s "$DATA_DIR/train.jsonl" && -s "$DATA_DIR/val.jsonl" ]] || {
  echo "Missing $DATA_DIR/train.jsonl or val.jsonl. Run: python3 author_neon_dataset.py build" >&2
  exit 1
}

cleanup() {
  echo "=== [trap] Stopping Colab session $SESS ==="
  "${COLAB[@]}" stop -s "$SESS" || true
  "${COLAB[@]}" usage || true
}
trap cleanup EXIT

echo "=== 1. Packing training & held-out eval bundle ==="
BUNDLE="$OUT/train_bundle.tar.gz"
tar -czf "$BUNDLE" \
  -C "$SCRIPT_DIR" schema.py tool_guard.py heldout_eval.py episode_eval.py train.py \
  -C "$DATA_DIR" train.jsonl val.jsonl
ls -lh "$BUNDLE"

alloc_and_verify() {
  local gpu="$1"
  echo "=== 2. Allocating Colab $gpu GPU VM ($SESS) ==="
  "${COLAB[@]}" stop -s "$SESS" 2>/dev/null || true
  "${COLAB[@]}" new --gpu "$gpu" --high-mem -s "$SESS" || return 1
  sleep 4
  timeout --kill-after=5 30 "${COLAB[@]}" exec -s "$SESS" --timeout 20 <<< 'print("KERNEL_READY", flush=True)'
}
ALLOC_OK=0
IFS=',' read -r -a GPU_ARR <<< "$GPU_LIST"
for g in "${GPU_ARR[@]}"; do
  if alloc_and_verify "$g"; then
    ALLOC_OK=1
    break
  fi
done
(( ALLOC_OK )) || { echo "Failed to allocate any Colab GPU from [$GPU_LIST]" >&2; exit 1; }

echo "=== 3. Uploading bundle to /content/ghost_agent_bundle.tar.gz ==="
for try in 1 2 3; do
  if "${COLAB[@]}" upload -s "$SESS" "$BUNDLE" "/content/ghost_agent_bundle.tar.gz"; then break; fi
  [ "$try" -eq 3 ] && exit 1
  sleep 5
done

echo "=== 4. Launching detached training job on Colab L4 ==="
LAUNCH_PY="$OUT/colab_launch_detached.py"
SKIP_BASELINE="${SKIP_BASELINE_EVAL:-0}"
python3 - "$LAUNCH_PY" "$BASE_MODEL" "$SLUG" "$QUANTS" "$SKIP_BASELINE" "$EXPORT_MMPROJ" "$MMPROJ_OUTTYPE" <<'PYGEN'
import json, sys
from pathlib import Path

launch_py, base_model, slug, quants, skip_baseline, export_mmproj, mmproj_outtype = sys.argv[1:8]
extra_flags = " --skip-baseline-eval" if skip_baseline == "1" else ""
if export_mmproj == "1":
    extra_flags += f" --export-mmproj --mmproj-outtype {mmproj_outtype!r}"
runner = f"""#!/usr/bin/env bash
set -uo pipefail
LOG="/content/ghost_agent/out/train.log"
mkdir -p /content/ghost_agent/out /content/ghost_agent/data
exec > "$LOG" 2>&1
set -e
tar -xzf /content/ghost_agent_bundle.tar.gz -C /content/ghost_agent
mv /content/ghost_agent/train.jsonl /content/ghost_agent/val.jsonl /content/ghost_agent/data/
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pip install -q --upgrade 'transformers>=5.5' 'jinja2>=3.1.6' peft accelerate safetensors sentencepiece gguf huggingface-hub tokenizers
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 -u /content/ghost_agent/train.py \\
  --base-model {base_model!r} \\
  --slug {slug!r} \\
  --work-dir /content/ghost_agent/work \\
  --data-dir /content/ghost_agent/data \\
  --out-dir /content/ghost_agent/out \\
  --quants {quants!r}{extra_flags}
ls -lh /content/ghost_agent/out/
"""

script = (
    "import os, subprocess\n"
    f"runner = {json.dumps(runner)}\n"
    "os.makedirs('/content/ghost_agent/out', exist_ok=True)\n"
    "with open('/content/run_ghost_agent.sh', 'w') as f:\n"
    "    f.write(runner)\n"
    "os.chmod('/content/run_ghost_agent.sh', 0o755)\n"
    "cmd = 'nohup bash -c \"/content/run_ghost_agent.sh; echo \\\\$? > /content/ghost_agent/out/EXIT_CODE\" </dev/null >/dev/null 2>&1 & echo $!'\n"
    "print('DETACHED_PID=' + subprocess.check_output(cmd, shell=True, text=True).strip(), flush=True)\n"
)
Path(launch_py).write_text(script, encoding="utf-8")
PYGEN

timeout --kill-after=10 60 "${COLAB[@]}" exec -s "$SESS" --timeout 45 -f "$LAUNCH_PY"

echo "=== 5. Monitoring via stateless HTTPS + 4m kernel keepalive heartbeat ==="
"$COLAB_PY" - "$SESS" "${COLAB_BIN:-$HOME/.local/bin/colab}" <<'PYEOF'
import re, subprocess, sys, time, requests
from colab_cli.common import AuthProvider, state

state.auth_provider = AuthProvider.ADC
sess_name, colab_bin = sys.argv[1], sys.argv[2]
t0 = time.monotonic()
last_hb = t0
last_len = 0
consecutive_errs = 0

def get_file(rel_path):
    s = state.get_session(sess_name)
    url = f"{s.url.rstrip('/')}/files/{rel_path.lstrip('/')}"
    return requests.get(url, params={"authuser": "0", "colab-runtime-proxy-token": s.token}, timeout=(15, 30))

while time.monotonic() - t0 < 7200:
    if time.monotonic() - last_hb >= 240:
        last_hb = time.monotonic()
        try:
            subprocess.run(
                ["timeout", "--kill-after=5", "25", colab_bin, "--auth=adc", "exec", "-s", sess_name, "--timeout", "15"],
                input="1 + 1\n", text=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass
    try:
        r_log = get_file("content/ghost_agent/out/train.log")
        if r_log.status_code == 200:
            txt = r_log.text
            if len(txt) > last_len:
                print(txt[last_len:], end="", flush=True)
                last_len = len(txt)
            consecutive_errs = 0
        r_rc = get_file("content/ghost_agent/out/EXIT_CODE")
        if r_rc.status_code == 200:
            r_log2 = get_file("content/ghost_agent/out/train.log")
            if r_log2.status_code == 200 and len(r_log2.text) > last_len:
                print(r_log2.text[last_len:], end="", flush=True)
            rc = int(r_rc.text.strip())
            print(f"\n=== Detached Colab job finished with EXIT_CODE={rc} ({time.monotonic()-t0:.0f}s) ===", flush=True)
            if rc != 0:
                raise SystemExit(rc)
            break
    except SystemExit:
        raise
    except Exception as e:
        consecutive_errs += 1
        msg = re.sub(r"colab-runtime-proxy-token=[^&\s'\"]+", "colab-runtime-proxy-token=REDACTED", str(e))
        print(f"\n[monitor warn #{consecutive_errs}] {msg[:240]}", flush=True)
        if consecutive_errs >= 90:
            raise SystemExit("Too many consecutive HTTPS monitor failures")
    time.sleep(20)
else:
    raise SystemExit("Timed out waiting for Colab L4 training")
PYEOF

echo "=== 6. Streaming reports, LoRA backup, and quantized GGUFs ==="
# These evals may be missing: an earlier run's are cleared first, so they never pass for this one's.
rm -f "$OUT/eval_compiler_${SLUG}_"*.json "$OUT/eval_episodes_${SLUG}_"*.json
"$COLAB_PY" "$SCRIPT_DIR/colab_stream_download.py" "$SESS" "content/ghost_agent/out/training_report.json" "$OUT/training_report.json"
"$COLAB_PY" "$SCRIPT_DIR/colab_stream_download.py" "$SESS" "content/ghost_agent/out/eval40_baseline_Q4_K_M.json" "$OUT/eval40_baseline_Q4_K_M.json" || true
"$COLAB_PY" "$SCRIPT_DIR/colab_stream_download.py" "$SESS" "content/ghost_agent/out/${SLUG}_lora.tar.gz" "$OUT/${SLUG}_lora.tar.gz"
MMPROJ_UP="$(echo "$MMPROJ_OUTTYPE" | tr '[:lower:]' '[:upper:]')"
if [[ "$EXPORT_MMPROJ" == "1" ]]; then
  "$COLAB_PY" "$SCRIPT_DIR/colab_stream_download.py" "$SESS" "content/ghost_agent/out/mmproj-${SLUG}-${MMPROJ_UP}.gguf" "$OUT/mmproj-${SLUG}-${MMPROJ_UP}.gguf" || true
fi
IFS=',' read -r -a Q_ARR <<< "$QUANTS"
for q in "${Q_ARR[@]}"; do
  "$COLAB_PY" "$SCRIPT_DIR/colab_stream_download.py" "$SESS" "content/ghost_agent/out/eval40_${SLUG}_${q}.json" "$OUT/eval40_${SLUG}_${q}.json"
  "$COLAB_PY" "$SCRIPT_DIR/colab_stream_download.py" "$SESS" "content/ghost_agent/out/eval_compiler_${SLUG}_${q}.json" "$OUT/eval_compiler_${SLUG}_${q}.json" || true
  "$COLAB_PY" "$SCRIPT_DIR/colab_stream_download.py" "$SESS" "content/ghost_agent/out/eval_episodes_${SLUG}_${q}.json" "$OUT/eval_episodes_${SLUG}_${q}.json" || true
  "$COLAB_PY" "$SCRIPT_DIR/colab_stream_download.py" "$SESS" "content/ghost_agent/out/${SLUG}-${q}.gguf" "$OUT/${SLUG}-${q}.gguf"
done
ls -lh "$OUT"
