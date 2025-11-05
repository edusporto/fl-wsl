**Experimentações:**



**FL sem DP e Sem TLS**



**Terminal A -- Superlink**



cd /home/arkeuz/backups/fl-wsl

source .venv/bin/activate

flower-superlink --insecure



**Terminal B -- Client 0 (sem TLS)**



export TASK=ids

export IOT\_DATASET=wustl

export WUSTL\_PATH=/home/arkeuz/backups/fl-wsl/wustl-ehms-2020.csv

export IOT\_LABEL\_MODE=bin



export PARTITION=dirichlet

export ALPHA=0.3

export BATCH\_SIZE=256

export WORKERS=0

export TORCH\_THREADS=1

export N\_CLIENTS=2

export COMM\_FP16=1



export DP\_ENABLE=0



flower-supernode --insecure \\

&nbsp; --superlink 127.0.0.1:9092 \\

&nbsp; --clientappio-api-address 127.0.0.1:9094 \\

&nbsp; --node-config "partition-id=0"



**Terminal C -- Client1 (sem TLS)**



export TASK=ids

export IOT\_DATASET=wustl

export WUSTL\_PATH=/home/arkeuz/backups/fl-wsl/wustl-ehms-2020.csv

export IOT\_LABEL\_MODE=bin



export PARTITION=dirichlet

export ALPHA=0.3

export BATCH\_SIZE=256

export WORKERS=0

export TORCH\_THREADS=1

export N\_CLIENTS=2

export COMM\_FP16=1



export DP\_ENABLE=0



flower-supernode --insecure \\

&nbsp; --superlink 127.0.0.1:9092 \\

&nbsp; --clientappio-api-address 127.0.0.1:9095 \\

&nbsp; --node-config "partition-id=1"



**Terminal D -- Serverapp (Sem TLS e Sem DP)**



export NUM\_ROUNDS=5

export LOCAL\_EPOCHS=1

export LR=0.001

export EVAL\_EVERY=1

export NUM\_SAMPLED\_CLIENTS=2



export SERVER\_DP\_CLIP=1.0

export SERVER\_DP\_NOISE=0.0



source .venv/bin/activate

flwr run . local-insecure --stream



**Inferência e gráficos**



LATEST=$(ls -1t artifacts/global\_model\_round\*.npz | head -n1)

python inference.py "$LATEST"

python fl\_viz.py --task ids --iot-dataset wustl --data-path /home/arkeuz/backups/fl-wsl/wustl-ehms-2020.csv --mode bin



**Experimentações sem DP e TLS ligado**



**Terminal A -- Superlink (TLS On, DP Off)**



flower-superlink \\

&nbsp; --ssl-ca-certfile certificates/ca.crt \\

&nbsp; --ssl-certfile     certificates/server.pem \\

&nbsp; --ssl-keyfile      certificates/server.key



**Terminal B -- Client 0 (TLS On, DP Off)**



export TASK=ids

export IOT\_DATASET=wustl

export WUSTL\_PATH=/home/arkeuz/backups/fl-wsl/wustl-ehms-2020.csv

export IOT\_LABEL\_MODE=bin



export PARTITION=dirichlet

export ALPHA=0.3

export BATCH\_SIZE=256

export WORKERS=0

export TORCH\_THREADS=1

export N\_CLIENTS=2

export COMM\_FP16=1



export DP\_ENABLE=0



flower-supernode \\

&nbsp; --root-certificates certificates/ca.crt \\

&nbsp; --superlink 127.0.0.1:9092 \\

&nbsp; --clientappio-api-address 127.0.0.1:9094 \\

&nbsp; --node-config "partition-id=0"



**Terminal C -- Client 1 (TLS On, DP Off)**



export TASK=ids

export IOT\_DATASET=wustl

export WUSTL\_PATH=/home/arkeuz/backups/fl-wsl/wustl-ehms-2020.csv

export IOT\_LABEL\_MODE=bin



export PARTITION=dirichlet

export ALPHA=0.3

export BATCH\_SIZE=256

export WORKERS=0

export TORCH\_THREADS=1

export N\_CLIENTS=2

export COMM\_FP16=1



export DP\_ENABLE=0



flower-supernode \\

&nbsp; --root-certificates certificates/ca.crt \\

&nbsp; --superlink 127.0.0.1:9092 \\

&nbsp; --clientappio-api-address 127.0.0.1:9095 \\

&nbsp; --node-config "partition-id=1"



**Terminal D -- ServerApp (TLS on, DP Off)**



export NUM\_ROUNDS=5

export LOCAL\_EPOCHS=1

export LR=0.001

export EVAL\_EVERY=1

export NUM\_SAMPLED\_CLIENTS=2



export SERVER\_DP\_CLIP=1.0

export SERVER\_DP\_NOISE=0.0



flwr run . local-deployment --stream



**Inferencia e gráficos**



LATEST=$(ls -1t artifacts/global\_model\_round\*.npz | head -n1)

python inference.py "$LATEST"

python fl\_viz.py \\

&nbsp; --task ids \\

&nbsp; --iot-dataset wustl \\

&nbsp; --data-path /home/arkeuz/backups/fl-wsl/wustl-ehms-2020.csv \\

&nbsp; --mode bin



**Experimentacoes DP On e TLS Off**



**Terminal A -- Superlink**



source .venv/bin/activate

flower-superlink --insecure



**Terminal B -- Client 0 (DP On, TLS Off)**



export TASK=ids

export IOT\_DATASET=wustl

export WUSTL\_PATH=/home/arkeuz/backups/fl-wsl/wustl-ehms-2020.csv

export IOT\_LABEL\_MODE=bin



export PARTITION=dirichlet

export ALPHA=0.3

export BATCH\_SIZE=256

export WORKERS=0

export TORCH\_THREADS=1

export N\_CLIENTS=2

export COMM\_FP16=1



export DP\_ENABLE=0



flower-supernode --insecure \\

&nbsp; --superlink 127.0.0.1:9092 \\

&nbsp; --clientappio-api-address 127.0.0.1:9094 \\

&nbsp; --node-config "partition-id=0"



**Terminal C -- Client 1 (DP On, TLS Off)**



export TASK=ids

export IOT\_DATASET=wustl

export WUSTL\_PATH=/home/arkeuz/backups/fl-wsl/wustl-ehms-2020.csv

export IOT\_LABEL\_MODE=bin



export PARTITION=dirichlet

export ALPHA=0.3

export BATCH\_SIZE=256

export WORKERS=0

export TORCH\_THREADS=1

export N\_CLIENTS=2

export COMM\_FP16=1



export DP\_ENABLE=0



flower-supernode --insecure \\

&nbsp; --superlink 127.0.0.1:9092 \\

&nbsp; --clientappio-api-address 127.0.0.1:9095 \\

&nbsp; --node-config "partition-id=1"



**Terminal D -- ServerApp (DP on, TLS Off)**

export NUM\_ROUNDS=5
export LOCAL\_EPOCHS=1
export LR=0.001
export EVAL\_EVERY=1
export NUM\_SAMPLED\_CLIENTS=2
export SERVER\_DP\_CLIP=1.0
export SERVER\_DP\_NOISE=1.0

flwr run . local-insecure --stream

**Inferencia e Gráficos**

LATEST=$(ls -1t artifacts/global\_model\_round\*.npz | head -n1)

python inference.py "$LATEST"

python fl\_viz.py \\
    --task ids \\
    --iot-dataset wustl \\
    --data-path /home/arkeuz/backups/fl-wsl/wustl-ehms-2020.csv \\
    --mode bin

**Privacidade**

python privacy\_accounting.py --mode server \\
    --rounds 5 --q 1.0 --sigma 1.0 --delta 1e-5 \\
    --report runs/C\_notls\_dp/privacy.txt

**Experimentações com DP On e TLS On**

**Terminal A -- Superlink**

flower-superlink \\
    --ssl-ca-certfile certificates/ca.crt \\
    --ssl-certfile     certificates/server.pem \\
    --ssl-keyfile      certificates/server.key

**Terminal B -- Client 0 (DP on, TLS On)**

export TASK=ids
export IOT\_DATASET=wustl
export WUSTL\_PATH=/home/arkeuz/backups/fl-wsl/wustl-ehms-2020.csv
export IOT\_LABEL\_MODE=bin

export PARTITION=dirichlet
export ALPHA=0.3
export BATCH\_SIZE=256
export WORKERS=0
export TORCH\_THREADS=1
export N\_CLIENTS=2
export COMM\_FP16=1
export DP\_ENABLE=0

flower-supernode \\
    --root-certificates certificates/ca.crt \\
    --superlink 127.0.0.1:9092 \\
    --clientappio-api-address 127.0.0.1:9094 \\
    --node-config "partition-id=0"

**Terminal C -- CLient 1 (DP On, TLS On)**

export TASK=ids
export IOT\_DATASET=wustl
export WUSTL\_PATH=/home/arkeuz/backups/fl-wsl/wustl-ehms-2020.csv
export IOT\_LABEL\_MODE=bin

export PARTITION=dirichlet
export ALPHA=0.3
export BATCH\_SIZE=256
export WORKERS=0
export TORCH\_THREADS=1
export N\_CLIENTS=2
export COMM\_FP16=1
export DP\_ENABLE=0



flower-supernode \\
    --root-certificates certificates/ca.crt \\
    --superlink 127.0.0.1:9092 \\
    --clientappio-api-address 127.0.0.1:9095 \\
    --node-config "partition-id=1"



**Terminal D -- ServerApp (DP on, TLS On)**

export NUM\_ROUNDS=5
export LOCAL\_EPOCHS=1
export LR=0.001
export EVAL\_EVERY=1
export NUM\_SAMPLED\_CLIENTS=2
export SERVER\_DP\_CLIP=1.0
export SERVER\_DP\_NOISE=1.0

flwr run . local-deployment --stream

**Inferencia e gráficos**

LATEST=$(ls -1t artifacts/global\_model\_round\*.npz | head -n1)

python inference.py "$LATEST"

python fl\_viz.py \\
    --task ids \\
    --iot-dataset wustl \\
    --data-path /home/arkeuz/backups/fl-wsl/wustl-ehms-2020.csv \\
    --mode bin



**Privacidade**

python privacy\_accounting.py --mode server \\
    --rounds 5 --q 1.0 --sigma 1.0 --delta 1    
    --report runs/A\_tls\_dp/privacy.txt

**Se usar o Dataset ECU\_IoHT.xlsx**

**(Terminal B, C e D)**

export TASK=ids
export IOT\_DATASET=ecu
export ECU\_PATH=/home/arkeuz/backups/fl-wsl/ECU\_IoHT.xlsx
export ECU\_LABEL="Type of attack"
export IOT\_LABEL\_MODE=multi

**Gráficos com Dataset ECU**

python fl\_viz.py \\
  --task ids \\
  --iot-dataset ecu \\
  --data-path /home/arkeuz/backups/fl-wsl/ECU\_IoHT.xlsx \\
  --mode multi
