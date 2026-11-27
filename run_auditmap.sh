#!/usr/bin/env bash
# The paper's best AuditMap run: Qwen3.8-27B on VSI-Bench-Debiased, one vLLM replica per GPU, then scoring.
# Needs the data layout from data_prep/ and the Codex CLI in vendor/. Overrides go through the environment:
#   MODEL=phoeniwwx/AuditMap-9B MODEL_PRESET=auditmap-9b SERVED=qwen3.5-9b EXTRACTION=shared bash run_auditmap.sh
# Model servers started here are stopped on exit unless KEEP_SERVING=1.
set -euo pipefail
cd "$(dirname "$0")"

MODEL=${MODEL:-Qwen/Qwen3.8-27B}
MODEL_PRESET=${MODEL_PRESET:-qwen3.8-27b}
SERVED=${SERVED:-qwen3.8-27b}
NGPU=${NGPU:-8}
WORKERS=${WORKERS:-8}
BASE_PORT=${BASE_PORT:-8000}
MANIFEST=${MANIFEST:-data/vsi/vsi-debiased2362.json}
VIDEOS=${VIDEOS:-data/vsi/videos}
RECON=${RECON:-data/vsi/recon}
OUT=${OUT:-runs/auditmap-$SERVED-$(basename "$MANIFEST" .json)}
EXTRACTION=${EXTRACTION:-strict}
RUN_PRESET=${RUN_PRESET:-configs/presets/auditmap.env}
IDMAP=${IDMAP:-}
LOG_DIR=${LOG_DIR:-$OUT/serve_logs}
export LOG_DIR

LAST_PORT=$((BASE_PORT + NGPU - 1))
serving() {
  for port in $(seq "$BASE_PORT" "$LAST_PORT"); do
    curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null || return 1
  done
}

started=0
cleanup() {
  if [ "$started" = 1 ] && [ "${KEEP_SERVING:-0}" != 1 ]; then
    bash scripts/serve_vllm.sh stop
  fi
}
trap cleanup EXIT

if serving; then
  echo "using the model servers already running on ports $BASE_PORT-$LAST_PORT"
else
  started=1
  MODEL="$MODEL" PRESET="$MODEL_PRESET" SERVED="$SERVED" NGPU="$NGPU" BASE_PORT="$BASE_PORT" \
    bash scripts/serve_vllm.sh
fi

python scripts/run_eval.py --preset "$RUN_PRESET" --manifest "$MANIFEST" \
  --served "$SERVED" --vllm-ports "$BASE_PORT-$LAST_PORT" --workers "$WORKERS" \
  --videos "$VIDEOS" --recon-root "$RECON" --out "$OUT" \
  || echo "some harness processes exited non-zero; scoring the questions that finished"

python scripts/score_run.py --manifest "$MANIFEST" --traces "$OUT/traces" --extraction "$EXTRACTION" \
  ${IDMAP:+--idmap "$IDMAP"} --out "$OUT/score.json"
