#!/usr/bin/env bash
set -euo pipefail
source .venv/bin/activate
ROUNDS="${ROUNDS:-3}" python server.py
