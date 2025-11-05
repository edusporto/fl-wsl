# Federated Learning Experimentation Protocol

This document outlines the shell commands used to run the federated learning experiments, testing four distinct scenarios based on the activation of Differential Privacy (DP) and TLS encryption.

---

## 1. Prerequisites & Common Configuration

These steps are required before running any of the scenarios.

### 1.1. Activate Virtual Environment

Ensure the project's virtual environment is activated in all terminals:

```bash
# Navigate to the project directory
cd <PATH_TO_PROJECT>

# Activate the environment
source .venv/bin/activate
```

### 1.2. Common Environment Variables

These variables are shared across all clients in all experiments, unless specified otherwise.

```bash
# --- Task & Dataset Configuration ---
export TASK=ids
export IOT_DATASET=wustl
# Replace with the absolute path to your dataset
export WUSTL_PATH=<PATH_TO_PROJECT>/wustl-ehms-2020.csv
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

# DP is turned OFF
export SERVER_DP_CLIP=1.0
export SERVER_DP_NOISE=0.0

# Run the server
flwr run . local-insecure --stream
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

# DP is turned ON
export SERVER_DP_CLIP=1.0
export SERVER_DP_NOISE=1.0

# Run the server
flwr run . local-deployment --stream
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
python inference.py "$LATEST"

# Generate plots
python fl_viz.py \
  --task ids \
  --iot-dataset wustl \
  --data-path <PATH_TO_PROJECT>/wustl-ehms-2020.csv \
  --mode bin
```

### 3.2. Privacy Accounting (DP Scenarios Only)

Run this after Scenarios 3 and 4 to calculate the privacy budget (epsilon).

**For Scenario 3 (DP On, TLS Off):**

```bash
python privacy_accounting.py --mode server \
  --rounds 5 --q 1.0 --sigma 1.0 --delta 1e-5 \
  --report runs/C_notls_dp/privacy.txt
```

**For Scenario 4 (DP On, TLS On):**

```bash
python privacy_accounting.py --mode server \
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
export ECU_PATH=<PATH_TO_PROJECT>/ECU_IoHT.xlsx
export ECU_LABEL="Type of attack"
export IOT_LABEL_MODE=multi
```

### 4.2. Visualization Command

```bash
python fl_viz.py \
  --task ids \
  --iot-dataset ecu \
  --data-path <PATH_TO_PROJECT>/ECU_IoHT.xlsx \
  --mode multi
```
