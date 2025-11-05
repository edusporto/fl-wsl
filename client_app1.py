# client_app.py
from flwr.client import ClientApp
from flwr.common import Context
from client import FlowerClient  # tu clase NumPyClient ya creada

def client_fn(context: Context):
    # Leer partición desde la config del nodo (ver --node-config abajo)
    cid = int(context.node_config.get("partition-id", 0))
    return FlowerClient(cid).to_client()

app = ClientApp(client_fn=client_fn)

