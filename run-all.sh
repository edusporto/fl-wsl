#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$BASE_DIR"

# --- venv ---
if [[ -f ".venv/bin/activate" ]]; then
  source .venv/bin/activate
fi

# --- env ---
if [[ -f ".env" ]]; then
  set -a; source ./.env; set +a
fi

mkdir -p logs pids artifacts

# --- checks básicos ---
if [[ "${TASK:-vision}" == "ids" ]]; then
  case "${IOT_DATASET:-wustl}" in
    ecu)
      : "${ECU_PATH:?Define ECU_PATH en .env (ruta a .xlsx)}"
      [[ -r "$ECU_PATH" ]] || { echo "No puedo leer ECU_PATH=$ECU_PATH"; exit 1; }
      ;;
    wustl)
      : "${WUSTL_PATH:?Define WUSTL_PATH en .env (ruta a .csv/.xls)}"
      [[ -r "$WUSTL_PATH" ]] || { echo "No puedo leer WUSTL_PATH=$WUSTL_PATH"; exit 1; }
      ;;
    *)
      echo "IOT_DATASET debe ser 'ecu' o 'wustl'"; exit 1;;
  esac
fi

# --- funciones ---
start() {
  local name="$1"; shift
  local cmd=("$@")
  local log="logs/${name}.log"
  echo "[RUN] $name → ${cmd[*]}"
  nohup "${cmd[@]}" >"$log" 2>&1 &
  local pid=$!
  echo $pid > "pids/${name}.pid"
  sleep 1
}

# --- lanza SuperLink ---
start superlink flower-superlink --insecure

# --- lanza SuperNode 0 ---
start supernode0 env TASK="${TASK:-vision}" IOT_DATASET="${IOT_DATASET:-wustl}" \
  ECU_PATH="${ECU_PATH:-}" WUSTL_PATH="${WUSTL_PATH:-}" IOT_LABEL_MODE="${IOT_LABEL_MODE:-bin}" \
  ECU_LABEL="${ECU_LABEL:-}" ECU_SHEET="${ECU_SHEET:-}" \
  PARTITION="${PARTITION:-dirichlet}" ALPHA="${ALPHA:-0.3}" \
  BATCH_SIZE="${BATCH_SIZE:-128}" WORKERS="${WORKERS:-0}" \
  SUBSAMPLE_FRAC="${SUBSAMPLE_FRAC:-1.0}" COMM_FP16="${COMM_FP16:-0}" TORCH_THREADS="${TORCH_THREADS:-1}" \
  N_CLIENTS="${N_CLIENTS:-2}" \
  flower-supernode --insecure \
    --superlink 127.0.0.1:9092 \
    --clientappio-api-address 127.0.0.1:9094 \
    --node-config "partition-id=0"

# --- lanza SuperNode 1 ---
start supernode1 env TASK="${TASK:-vision}" IOT_DATASET="${IOT_DATASET:-wustl}" \
  ECU_PATH="${ECU_PATH:-}" WUSTL_PATH="${WUSTL_PATH:-}" IOT_LABEL_MODE="${IOT_LABEL_MODE:-bin}" \
  ECU_LABEL="${ECU_LABEL:-}" ECU_SHEET="${ECU_SHEET:-}" \
  PARTITION="${PARTITION:-dirichlet}" ALPHA="${ALPHA:-0.3}" \
  BATCH_SIZE="${BATCH_SIZE:-128}" WORKERS="${WORKERS:-0}" \
  SUBSAMPLE_FRAC="${SUBSAMPLE_FRAC:-1.0}" COMM_FP16="${COMM_FP16:-0}" TORCH_THREADS="${TORCH_THREADS:-1}" \
  N_CLIENTS="${N_CLIENTS:-2}" \
  flower-supernode --insecure \
    --superlink 127.0.0.1:9092 \
    --clientappio-api-address 127.0.0.1:9095 \
    --node-config "partition-id=1"

# --- lanza ServerApp ---
start serverapp env NUM_ROUNDS="${NUM_ROUNDS:-10}" LOCAL_EPOCHS="${LOCAL_EPOCHS:-3}" \
  LR="${LR:-0.001}" EVAL_EVERY="${EVAL_EVERY:-3}" \
  flwr run . local-deployment --stream

echo
echo "✅ Todo lanzado."
echo "  - Logs:    $(realpath logs)"
echo "  - PIDs:    $(realpath pids)"
echo "  - Artifacts: $(realpath artifacts)"
echo
echo "Comandos útiles:"
echo "  ./status.sh     # ver estado"
echo "  ./tail-logs.sh  # seguir logs en vivo"
echo "  ./stop-all.sh   # detener todo"
