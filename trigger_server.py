# trigger_server.py
# ----------------------------------------------------------------
# A simple FastAPI server to trigger a Flower federated learning
# run on-demand.
#
# This server exposes a single endpoint:
#  - GET /train: Executes `flwr run . local-deployment --stream`
#    in the background.
# ----------------------------------------------------------------

import subprocess
import threading
from fastapi import FastAPI, HTTPException

# --- State Management ---
# Use a lock to prevent multiple training runs from starting simultaneously.
training_lock = threading.Lock()
training_process = None

app = FastAPI()

@app.get("/training")
async def trigger_training():
    """
    Starts a federated learning training run in the background.
    Returns an error if a run is already in progress.
    """
    global training_process
    if not training_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="A training run is already in progress.")

    try:
        print("Received request to start training. Executing command...")
        # The command to run, same as the one in the 'driver' service
        command = ["flwr", "run", ".", "docker-deployment", "--stream"]
        training_process = subprocess.Popen(command)
    finally:
        # Release the lock to allow training again in next calls
        threading.Thread(target=lambda: (training_process.wait(), training_lock.release())).start()

    return {"message": "Federated learning run started successfully in the background."}