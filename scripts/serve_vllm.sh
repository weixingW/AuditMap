#!/usr/bin/env bash
# Start one vLLM replica per GPU on 127.0.0.1 (ports BASE_PORT, BASE_PORT+1, ...) with the paper's serving settings.
#
#   MODEL=Qwen/Qwen3.8-27B PRESET=qwen3.8-27b bash scripts/serve_vllm.sh
#   bash scripts/serve_vllm.sh stop
#
# Environment: MODEL (required), PRESET, NGPU (all visible GPUs), BASE_PORT (8000), LOG_DIR (runs/serve_logs),
# VLLM_BIN (vllm), GPU_UTIL (0.90), MAX_LEN (131072), MAX_SEQS (24), IMAGES_PER_PROMPT (64).
set -euo pipefail

LOG_DIR=${LOG_DIR:-runs/serve_logs}
PIDS="$LOG_DIR/vllm.pids"

if [ "${1:-}" = "stop" ]; then
  [ -f "$PIDS" ] || { echo "no $PIDS: nothing to stop"; exit 0; }
  while read -r pid; do kill -TERM -- "-$pid" 2>/dev/null || true; done < "$PIDS"
  sleep 10
  while read -r pid; do kill -KILL -- "-$pid" 2>/dev/null || true; done < "$PIDS"
  rm -f "$PIDS"; echo "stopped the replicas listed in $PIDS"; exit 0
fi

MODEL=${MODEL:?set MODEL to a Hugging Face id or a local checkpoint path}
PRESET=${PRESET:-qwen3.8-27b}
VLLM_BIN=${VLLM_BIN:-vllm}
BASE_PORT=${BASE_PORT:-8000}
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
GPU_UTIL=${GPU_UTIL:-0.90}
MAX_LEN=${MAX_LEN:-131072}
MAX_SEQS=${MAX_SEQS:-24}
IMAGES_PER_PROMPT=${IMAGES_PER_PROMPT:-64}

case "$PRESET" in
  qwen3.8-27b)  SERVED=${SERVED:-qwen3.8-27b}; TOOL_PARSER=qwen3_coder; REASONING_PARSER=qwen3; CHAT_KWARGS="" ;;
  auditmap-9b)  SERVED=${SERVED:-qwen3.5-9b};  TOOL_PARSER=qwen3_coder; REASONING_PARSER=qwen3; CHAT_KWARGS="" ;;
  qwen3.5-9b)   SERVED=${SERVED:-qwen3.5-9b};  TOOL_PARSER=qwen3_coder; REASONING_PARSER=qwen3; CHAT_KWARGS="" ;;
  gemma-4-31b)  SERVED=${SERVED:-gemma-4-31b}; TOOL_PARSER=gemma4; REASONING_PARSER=gemma4
                CHAT_KWARGS='{"enable_thinking":true}' ;;
  *) echo "unknown PRESET=$PRESET (qwen3.8-27b | auditmap-9b | qwen3.5-9b | gemma-4-31b)" >&2; exit 2 ;;
esac

mkdir -p "$LOG_DIR"
: > "$PIDS"
ports=()
for i in $(seq 0 $((NGPU - 1))); do
  port=$((BASE_PORT + i))
  args=(serve "$MODEL" --host 127.0.0.1 --port "$port" --served-model-name "$SERVED"
        --tensor-parallel-size 1 --max-model-len "$MAX_LEN" --max-num-seqs "$MAX_SEQS"
        --gpu-memory-utilization "$GPU_UTIL" --disable-custom-all-reduce --trust-remote-code
        --limit-mm-per-prompt "{\"image\":$IMAGES_PER_PROMPT}"
        --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER" --reasoning-parser "$REASONING_PARSER")
  [ -n "$CHAT_KWARGS" ] && args+=(--default-chat-template-kwargs "$CHAT_KWARGS")
  CUDA_VISIBLE_DEVICES=$i setsid nohup "$VLLM_BIN" "${args[@]}" > "$LOG_DIR/vllm-$port.log" 2>&1 < /dev/null &
  echo $! >> "$PIDS"
  ports+=("$port")
done

echo "waiting for ${#ports[@]} replicas (logs in $LOG_DIR)"
for port in "${ports[@]}"; do
  for _ in $(seq 1 1800); do
    curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null && break
    sleep 2
  done
  curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null || { echo "replica on port $port did not start; see $LOG_DIR/vllm-$port.log" >&2; exit 1; }
done
echo "served model name: $SERVED"
echo "vLLM ports: $(IFS=,; echo "${ports[*]}")"
