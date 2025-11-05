# client.py
# Cliente federado para dos tareas:
#  - vision (MedMNIST/PathMNIST) con CNN
#  - ids/tabular (ECU-IoHT / WUSTL-EHMS-2020) con MLP
#
# Cambios clave:
# - Forzado de 2 clases en modo binario (IOT_LABEL_MODE=bin) para evitar "Target out of bounds"
# - Compresión opcional FP16 en la comunicación (COMM_FP16=1)
# - Control de hilos en CPU/WSL
# - Optimizador seleccionable (OPTIM=adam|sgd)

import os
import argparse
import numpy as np
import flwr as fl
import torch
import torch.nn as nn
from torch.optim import Adam, SGD

# Modelos/Loaders
from model import Net as VisionNet, get_parameters as get_params_v, set_parameters as set_params_v
from data_utils import get_dataloaders as get_vis_loaders
from model_tabular import TabularNet, get_parameters as get_params_t, set_parameters as set_params_t
from data_utils_iot import get_iot_dataloaders

# ---------------- Rendimiento en CPU/WSL ----------------
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
torch.set_num_interop_threads(1)

# ---------------- Configuración global ----------------
DEVICE     = torch.device("cpu")
TASK       = os.environ.get("TASK", "vision").lower()   # 'vision' | 'ids'
OPTIM      = os.environ.get("OPTIM", "adam").lower()    # 'adam' | 'sgd'
COMM_FP16  = os.environ.get("COMM_FP16", "0") == "1"    # comprimir pesos en red


def make_optimizer(params, lr: float, momentum: float = 0.9):
    if OPTIM == "sgd":
        return SGD(params, lr=lr, momentum=momentum)
    return Adam(params, lr=lr)  # por defecto


class FlowerClient(fl.client.NumPyClient):
    """Cliente Flower compatible con NumPyClient."""

    def __init__(self, cid: int, dataset: str = None):
        self.task = TASK

        if self.task == "ids":
            # --- Modo IDS/tabular (ECU/WUSTL) ---
            which = os.environ.get("IOT_DATASET", "wustl").lower()  # 'wustl' | 'ecu'
            tl, vl, in_dim, n_cls = get_iot_dataloaders(cid, dataset=which)

            # Fuerza 2 clases en modo binario para evitar "Target out of bounds"
            label_mode = os.environ.get("IOT_LABEL_MODE", "bin").lower()
            if label_mode == "bin":
                n_cls = 2

            self.trainloader, self.testloader = tl, vl
            self.net = TabularNet(input_dim=in_dim, num_classes=n_cls).to(DEVICE)
            self.get_p, self.set_p = get_params_t, set_params_t

        else:
            # --- Modo visión (MedMNIST/PathMNIST) ---
            tl, vl, in_ch, n_cls, img_sz = get_vis_loaders(cid, dataset=dataset)
            self.trainloader, self.testloader = tl, vl
            self.net = VisionNet(in_channels=in_ch, num_classes=n_cls, image_size=img_sz).to(DEVICE)
            self.get_p, self.set_p = get_params_v, set_params_v

    # ---------------- API NumPyClient ----------------
    def get_parameters(self, config):
        params = self.get_p(self.net)
        if COMM_FP16:
            params = [p.astype(np.float16, copy=False) for p in params]
        return params

    def fit(self, parameters, config):
        # Restaura parámetros globales (se recastean a FP32 en set_parameters)
        self.set_p(self.net, parameters)

        # Hiperparámetros desde el servidor (server_app.py)
        epochs = int(config.get("local_epochs", 3))
        lr     = float(config.get("lr", 1e-3 if OPTIM == "adam" else 0.01))

        crit = nn.CrossEntropyLoss()
        opt  = make_optimizer(self.net.parameters(), lr=lr)

        self.net.train()
        for _ in range(epochs):
            for x, y in self.trainloader:
                # Ajuste de etiquetas según tarea
                if self.task == "vision":
                    y = y.squeeze().long()
                else:
                    y = y.long()
                x, y = x.to(DEVICE), y.to(DEVICE)

                opt.zero_grad(set_to_none=True)
                logits = self.net(x)
                loss = crit(logits, y)
                loss.backward()
                opt.step()

        # Devuelve parámetros (con posible compresión FP16)
        return self.get_parameters(config), len(self.trainloader.dataset), {}

    def evaluate(self, parameters, config):
        self.set_p(self.net, parameters)
        crit = nn.CrossEntropyLoss()

        self.net.eval()
        n_correct = n_total = 0
        loss_sum = 0.0
        with torch.no_grad():
            for x, y in self.testloader:
                if self.task == "vision":
                    y = y.squeeze().long()
                else:
                    y = y.long()
                x, y = x.to(DEVICE), y.to(DEVICE)

                logits = self.net(x)
                loss_sum += crit(logits, y).item() * y.size(0)
                n_correct += (logits.argmax(1) == y).sum().item()
                n_total += y.size(0)

        return float(loss_sum / n_total), len(self.testloader.dataset), {"accuracy": float(n_correct / n_total)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", type=str, default="127.0.0.1:8080")
    ap.add_argument("--cid", type=int, required=True)
    args = ap.parse_args()
    fl.client.start_numpy_client(server_address=args.server, client=FlowerClient(args.cid))
