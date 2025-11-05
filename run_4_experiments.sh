#!/usr/bin/env bash
set -euo pipefail

# === Configuración común ===
ROOT="/home/arkeuz/backups/fl-wsl"
cd "$ROOT"
source .venv/bin/activate

# Dataset (ajusta a ECU si quieres)
export TASK=ids
export IOT_DATASET=wustl
export WUSTL_PATH="$ROOT/wustl-ehms-2020.csv"
export IOT_LABEL_MODE=bin

# Entrenamiento
export PARTITION=dirichlet
export ALPHA=0.3
export BATCH_SIZE=256
export WORKERS=0
export TORCH_THREADS=1
export N_CLIENTS=2
export COMM_FP16=1

# DP cliente OFF (experimentos piden DP server ± con cliente sin DP)
export DP_ENABLE=0

# Rondas/opt
export NUM_ROUNDS=5
export LOCAL_EPOCHS=1
export LR=0.001
export EVAL_EVERY=1
export NUM_SAMPLED_CLIENTS=2

# Accountant
DELTA="1e-5"

# Utilidad
mkdir -p runs
cleanup_procs() {
  pkill -f flower-superlink || true
  pkill -f flower-supernode || true
  pkill -f "flwr run" || true
}

start_superlink_tls() {
  nohup flower-superlink \
    --ssl-ca-certfile certificates/ca.crt \
    --ssl-certfile     certificates/server.pem \
    --ssl-keyfile      certificates/server.key \
    > "$1/superlink.log" 2>&1 &
  echo $!
}

start_superlink_insecure() {
  nohup flower-superlink --insecure \
    > "$1/superlink.log" 2>&1 &
  echo $!
}

start_client_tls() {
  local PARTID=$1
  local PORT=$2
  local LOGDIR=$3
  nohup env -S "
TASK=$TASK
IOT_DATASET=$IOT_DATASET
WUSTL_PATH=$WUSTL_PATH
IOT_LABEL_MODE=$IOT_LABEL_MODE
PARTITION=$PARTITION
ALPHA=$ALPHA
BATCH_SIZE=$BATCH_SIZE
WORKERS=$WORKERS
TORCH_THREADS=$TORCH_THREADS
N_CLIENTS=$N_CLIENTS
COMM_FP16=$COMM_FP16
DP_ENABLE=$DP_ENABLE
" \
  flower-supernode \
    --root-certificates certificates/ca.crt \
    --superlink 127.0.0.1:9092 \
    --clientappio-api-address 127.0.0.1:${PORT} \
    --node-config "partition-id=${PARTID}" \
    > "$LOGDIR/client_${PARTID}.log" 2>&1 &
  echo $!
}

start_client_insecure() {
  local PARTID=$1
  local PORT=$2
  local LOGDIR=$3
  nohup env -S "
TASK=$TASK
IOT_DATASET=$IOT_DATASET
WUSTL_PATH=$WUSTL_PATH
IOT_LABEL_MODE=$IOT_LABEL_MODE
PARTITION=$PARTITION
ALPHA=$ALPHA
BATCH_SIZE=$BATCH_SIZE
WORKERS=$WORKERS
TORCH_THREADS=$TORCH_THREADS
N_CLIENTS=$N_CLIENTS
COMM_FP16=$COMM_FP16
DP_ENABLE=$DP_ENABLE
" \
  flower-supernode --insecure \
    --superlink 127.0.0.1:9092 \
    --clientappio-api-address 127.0.0.1:${PORT} \
    --node-config "partition-id=${PARTID}" \
    > "$LOGDIR/client_${PARTID}.log" 2>&1 &
  echo $!
}

run_server_cli() {
  local FED=$1    # local-deployment (TLS) | local-insecure (no TLS)
  local RUNDIR=$2 # runs/<dir>
  local DP_NOISE="$3"
  local DP_CLIP="$4"

  mkdir -p "$RUNDIR/logs" "$RUNDIR/viz"
  rm -f artifacts/global_model_round*.npz

  export SERVER_DP_NOISE="$DP_NOISE"
  export SERVER_DP_CLIP="$DP_CLIP"

  # Entrenamiento
  nohup bash -lc "flwr run . ${FED} --stream" > "$RUNDIR/logs/train.log" 2>&1
  cp artifacts/global_model_round*.npz "$RUNDIR/" 2>/dev/null || true

  # Inference
  LATEST=$(ls -1t artifacts/global_model_round*.npz | head -n1 || true)
  if [ -n "${LATEST:-}" ]; then
    python inference.py "$LATEST" > "$RUNDIR/logs/inference.log" 2>&1 || true
  else
    echo "No se encontró artifact para inferencia" > "$RUNDIR/logs/inference.log"
  fi

  # Viz
  python fl_viz.py \
    --task "$TASK" \
    --iot-dataset "$IOT_DATASET" \
    --data-path "$WUSTL_PATH" \
    --mode "$IOT_LABEL_MODE" \
    > "$RUNDIR/logs/viz.log" 2>&1 || true

  cp -r artifacts/viz/* "$RUNDIR/viz/" 2>/dev/null || true

  # ε (solo si DP ON)
  if awk "BEGIN{exit !($DP_NOISE>0)}"; then
    python privacy_accounting.py --mode server \
      --rounds "$NUM_ROUNDS" \
      --q 1.0 \
      --sigma "$DP_NOISE" \
      --delta "$DELTA" \
      --report "$RUNDIR/privacy.txt" \
      > "$RUNDIR/logs/privacy.log" 2>&1 || true
  else
    echo "DP OFF ⇒ no aplica ε" > "$RUNDIR/privacy.txt"
  fi
}

# =============== EXPERIMENTOS ===============
# A) TLS ON + DP servidor ON
cleanup_procs
RUN_A="runs/A_tls_dp"
mkdir -p "$RUN_A/logs"
PID_SL=$(start_superlink_tls "$RUN_A/logs"); sleep 1
PID_C0=$(start_client_tls 0 9094 "$RUN_A/logs"); sleep 1
PID_C1=$(start_client_tls 1 9095 "$RUN_A/logs"); sleep 1
run_server_cli "local-deployment" "$RUN_A" "1.0" "1.0"
cleanup_procs

# B) TLS ON + DP servidor OFF
RUN_B="runs/B_tls_nodp"
mkdir -p "$RUN_B/logs"
PID_SL=$(start_superlink_tls "$RUN_B/logs"); sleep 1
PID_C0=$(start_client_tls 0 9094 "$RUN_B/logs"); sleep 1
PID_C1=$(start_client_tls 1 9095 "$RUN_B/logs"); sleep 1
run_server_cli "local-deployment" "$RUN_B" "0.0" "1.0"
cleanup_procs

# C) TLS OFF + DP servidor ON
RUN_C="runs/C_notls_dp"
mkdir -p "$RUN_C/logs"
PID_SL=$(start_superlink_insecure "$RUN_C/logs"); sleep 1
PID_C0=$(start_client_insecure 0 9094 "$RUN_C/logs"); sleep 1
PID_C1=$(start_client_insecure 1 9095 "$RUN_C/logs"); sleep 1
run_server_cli "local-insecure" "$RUN_C" "1.0" "1.0"
cleanup_procs

# D) TLS OFF + DP servidor OFF
RUN_D="runs/D_notls_nodp"
mkdir -p "$RUN_D/logs"
PID_SL=$(start_superlink_insecure "$RUN_D/logs"); sleep 1
PID_C0=$(start_client_insecure 0 9094 "$RUN_D/logs"); sleep 1
PID_C1=$(start_client_insecure 1 9095 "$RUN_D/logs"); sleep 1
run_server_cli "local-insecure" "$RUN_D" "0.0" "1.0"
cleanup_procs

echo "==== EXPERIMENTOS COMPLETADOS ===="
