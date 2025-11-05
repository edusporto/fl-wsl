#!/usr/bin/env bash
set -euo pipefail
source .venv/bin/activate
python client.py --cid 0 --server 127.0.0.1:8080
