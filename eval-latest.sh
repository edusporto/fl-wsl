#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$BASE_DIR"

# venv
if [[ -f ".venv/bin/activate" ]]; then
  source .venv/bin/activate
fi

# env
if [[ -f ".env" ]]; then
  set -a; source ./.env; set +a
fi

# dataset checks para IDS
if [[ "${TASK:-vision}" == "ids" ]]; then
  case "${IOT_DATASET:-wustl}" in
    ecu)
      : "${ECU_PATH:?Define ECU_PATH en .env}"
      [[ -r "$ECU_PATH" ]] || { echo "No puedo leer ECU_PATH=$ECU_PATH"; exit 1; }
      ;;
    wustl)
      : "${WUSTL_PATH:?Define WUSTL_PATH en .env}"
      [[ -r "$WUSTL_PATH" ]] || { echo "No puedo leer WUSTL_PATH=$WUSTL_PATH"; exit 1; }
      ;;
  esac
fi

latest="$(ls -1t artifacts/global_model_round*.npz 2>/dev/null | head -n1 || true)"
if [[ -z "$latest" ]]; then
  echo "No hay artefactos en artifacts/. ¿Ya corriste entrenamiento?"
  exit 1
fi

echo "Evaluando: $latest"
python inference.py "$latest"
