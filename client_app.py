# client_app.py
import os
from flwr.client import ClientApp
from flwr.common import Context
from client import FlowerClient

def client_fn(context: Context):
    cid = int(context.node_config.get("partition-id", 0))
    dataset = os.environ.get("DATASET", "pathmnist")
    return FlowerClient(cid, dataset=dataset).to_client()

app = ClientApp(client_fn=client_fn)

