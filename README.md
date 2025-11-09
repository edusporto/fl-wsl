# Experiments with federated learning

This repository contains experiments in Federated Learning (FL) for the Internet of Health Things (IoHT). The experiments include four distinct scenarios based on the activation of Differential Privacy (DP) and TLS encryption. Below, you will find instructions on running the experiments locally. On Section 5, we will see how to run the experiments using Docker services through Docker Compose.

Most of this code was written by Evgeni Korsakov Cruz Ortega, with contributions by Eduardo Sandalo Porto. It comprises part of the article both students have been writing for the Computer Networks Programming (MAC5910) graduate course at the Institute of Mathematics, Statistics, and Computer Science of the University of São Paulo.

---

## 1. Prerequisites & Common Configuration

### 1.1. uv

This project runs via `uv` (https://github.com/astral-sh/uv).
Install it before attempting to run the experiments.

After installing `uv`, prepare the virtual environment with:

```sh
uv venv
uv pip install -e .
```

Preparing the virtual environment is optional, as `uv` will otherwise take care of it.

### 1.2. Environment Variables

These variables are shared across all clients in all experiments, unless specified otherwise.
They will configure the clients to train on the WUSTL dataset. To use the ECU-IoHT dataset, see Section 4.

```bash
# --- Task & Dataset Configuration ---
export TASK=ids
export IOT_DATASET=wustl
# Replace with the absolute path to your dataset
export WUSTL_PATH=./wustl-ehms-2020.csv
export IOT_LABEL_MODE=bin

# --- Data Partitioning & Training ---
export PARTITION=dirichlet
export ALPHA=0.3
export BATCH_SIZE=256
export WORKERS=0
export TORCH_THREADS=1
export N_CLIENTS=2
export COMM_FP16=1

# This is set to 0 for clients, as DP is handled server-side in these configs
export DP_ENABLE=0
```

---

## 2. Experimental Scenarios

Each scenario requires four separate terminals to run the Superlink, two Clients, and the Server.

---

### Scenario 1: DP Off, TLS Off (Insecure Baseline)

**Terminal A - Superlink:**

```bash
flower-superlink --insecure
```

**Terminal B - Client 0:**

```bash
uv run flower-supernode --insecure \
  --superlink 127.0.0.1:9092 \
  --clientappio-api-address 127.0.0.1:9094 \
  --node-config "partition-id=0"
```

**Terminal C - Client 1:**

```bash
uv run flower-supernode --insecure \
  --superlink 127.0.0.1:9092 \
  --clientappio-api-address 127.0.0.1:9095 \
  --node-config "partition-id=1"
```

**Terminal D - Server:**

```bash
# --- Server-specific settings ---
export NUM_ROUNDS=5
export LOCAL_EPOCHS=1
export LR=0.001
export EVAL_EVERY=1
export NUM_SAMPLED_CLIENTS=2

# DP is turned OFF
export SERVER_DP_CLIP=1.0
export SERVER_DP_NOISE=0.0

# Run the server
uv run flwr run . local-insecure --stream
```

---

### Scenario 2: DP Off, TLS On (Secure Communication)

**Terminal A - Superlink:**

```bash
flower-superlink \
  --ssl-ca-certfile certificates/ca.crt \
  --ssl-certfile     certificates/server.pem \
  --ssl-keyfile      certificates/server.key
```

**Terminal B - Client 0:**

```bash
flower-supernode \
  --root-certificates certificates/ca.crt \
  --superlink 127.0.0.1:9092 \
  --clientappio-api-address 127.0.0.1:9094 \
  --node-config "partition-id=0"
```

**Terminal C - Client 1:**

```bash
flower-supernode \
  --root-certificates certificates/ca.crt \
  --superlink 127.0.0.1:9092 \
  --clientappio-api-address 127.0.0.1:9095 \
  --node-config "partition-id=1"
```

**Terminal D - Server:**

```bash
# --- Server-specific settings ---
export NUM_ROUNDS=5
export LOCAL_EPOCHS=1
export LR=0.001
export EVAL_EVERY=1
export NUM_SAMPLED_CLIENTS=2

# DP is turned OFF
export SERVER_DP_CLIP=1.0
export SERVER_DP_NOISE=0.0

# Run the server
flwr run . local-deployment --stream
```

---

### Scenario 3: DP On, TLS Off (Privacy-Preserving, Insecure Comms)

**Terminal A - Superlink:**

```bash
flower-superlink --insecure
```

**Terminal B - Client 0:**

```bash
flower-supernode --insecure \
  --superlink 127.0.0.1:9092 \
  --clientappio-api-address 127.0.0.1:9094 \
  --node-config "partition-id=0"
```

**Terminal C - Client 1:**

```bash
flower-supernode --insecure \
  --superlink 127.0.0.1:9092 \
  --clientappio-api-address 127.0.0.1:9095 \
  --node-config "partition-id=1"
```

**Terminal D - Server:**

```bash
# --- Server-specific settings ---
export NUM_ROUNDS=5
export LOCAL_EPOCHS=1
export LR=0.001
export EVAL_EVERY=1
export NUM_SAMPLED_CLIENTS=2

# DP is turned ON
export SERVER_DP_CLIP=1.0
export SERVER_DP_NOISE=1.0

# Run the server
flwr run . local-insecure --stream
```

---

### Scenario 4: DP On, TLS On (Secure & Private)

**Terminal A - Superlink:**

```bash
uv run flower-superlink \
  --ssl-ca-certfile certificates/ca.crt \
  --ssl-certfile     certificates/server.pem \
  --ssl-keyfile      certificates/server.key
```

**Terminal B - Client 0:**

```bash
uv run flower-supernode \
  --root-certificates certificates/ca.crt \
  --superlink 127.0.0.1:9092 \
  --clientappio-api-address 127.0.0.1:9094 \
  --node-config "partition-id=0"
```

**Terminal C - Client 1:**

```bash
uv run flower-supernode \
  --root-certificates certificates/ca.crt \
  --superlink 127.0.0.1:9092 \
  --clientappio-api-address 127.0.0.1:9095 \
  --node-config "partition-id=1"
```

**Terminal D - Server:**

```bash
# --- Server-specific settings ---
export NUM_ROUNDS=5
export LOCAL_EPOCHS=1
export LR=0.001
export EVAL_EVERY=1
export NUM_SAMPLED_CLIENTS=2

# DP is turned ON
export SERVER_DP_CLIP=1.0
export SERVER_DP_NOISE=1.0

# Run the server
uv run flwr run . local-deployment --stream
```

---

## 3. Post-Processing & Analysis

Run these commands after a server run (Terminal D) completes.

### 3.1. Inference and Visualization (All Scenarios)

These commands run inference on the latest trained global model and generate visualization plots.

```bash
# Find the latest model file
LATEST=$(ls -1t artifacts/global_model_round*.npz | head -n1)

# Run inference
uv python inference.py "$LATEST"

# Generate plots
uv python fl_viz.py \
  --task ids \
  --iot-dataset wustl \
  --data-path ./wustl-ehms-2020.csv \
  --mode bin
```

### 3.2. Privacy Accounting (DP Scenarios Only)

Run this after Scenarios 3 and 4 to calculate the privacy budget (epsilon).

**For Scenario 3 (DP On, TLS Off):**

```bash
uv python privacy_accounting.py --mode server \
  --rounds 5 --q 1.0 --sigma 1.0 --delta 1e-5 \
  --report runs/C_notls_dp/privacy.txt
```

**For Scenario 4 (DP On, TLS On):**

```bash
uv python privacy_accounting.py --mode server \
  --rounds 5 --q 1.0 --sigma 1.0 --delta 1e-5 \
  --report runs/A_tls_dp/privacy.txt
```

---

## 4. Alternative Dataset: ECU_IoHT

To use the `ECU_IoHT.xlsx` dataset, export the following variables in Terminals B, C, and D instead of the WUSTL variables.

### 4.1. Environment Variables

```bash
export TASK=ids
export IOT_DATASET=ecu
export ECU_PATH=./ECU_IoHT.xlsx
export ECU_LABEL="Type of attack"
export IOT_LABEL_MODE=multi
```

### 4.2. Visualization Command

```bash
uv run python fl_viz.py \
  --task ids \
  --iot-dataset ecu \
  --data-path ./ECU_IoHT.xlsx \
  --mode multi
```

---

## 5. Running through Docker

The `docker-compose.yaml` file contains fiver services: `superlink`, `client-0`, `client-1`, `driver`, and `training-manager`.

After installing Docker and Docker Compose, run the following command to start the `superlink`, `client-0`, `client-1`, and `training-manager`:

```
docker compose up
```

This will not start training immediately. `training-manager` is an HTTP server listening on port 9537 that will start training once it receives a GET request in the training route:

```
curl localhost:9537/training
```

The training server can also be started manually via the `driver` Docker service:

```
docker compose up driver
```
