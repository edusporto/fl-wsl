# server_app.py
import os
import numpy as np
from flwr.common import Context, parameters_to_ndarrays
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg

NUM_ROUNDS    = int(os.environ.get("NUM_ROUNDS", "10"))
LOCAL_EPOCHS  = int(os.environ.get("LOCAL_EPOCHS", "10"))
LR            = float(os.environ.get("LR", "0.001"))      # Adam por defecto
EVAL_EVERY    = int(os.environ.get("EVAL_EVERY", "10"))    # eval cada N rondas (p.ej., 3)

def weighted_avg(metrics):
    total = sum(n for n, _ in metrics)
    if total == 0:
        return {"accuracy": 0.0}
    acc = sum(m.get("accuracy", 0.0) * n for n, m in metrics) / total
    return {"accuracy": acc}

class SaveModel(FedAvg):
    def aggregate_fit(self, rnd, results, failures):
        agg, agg_metrics = super().aggregate_fit(rnd, results, failures)
        if agg is not None:
            os.makedirs("artifacts", exist_ok=True)
            nd = parameters_to_ndarrays(agg)
            np.savez(f"artifacts/global_model_round{rnd:03d}.npz", *nd)
        return agg, agg_metrics

    # Eval SOLO en rondas múltiplos de EVAL_EVERY y en la última ronda
    def configure_evaluate(self, server_round, parameters, client_manager):
        last_round = server_round == NUM_ROUNDS
        if not last_round and (EVAL_EVERY <= 0 or server_round % EVAL_EVERY != 0):
            return []
        return super().configure_evaluate(server_round, parameters, client_manager)

def fit_cfg(rnd: int):
    return {"local_epochs": LOCAL_EPOCHS, "lr": LR}

def server_fn(context: Context) -> ServerAppComponents:
    strategy = SaveModel(
        fraction_fit=1.0,
        fraction_evaluate=1.0,           # la estrategia controla cuándo evaluar
        min_fit_clients=2,
        min_evaluate_clients=1,          # 1 cliente basta cuando haya evaluación
        min_available_clients=2,
        on_fit_config_fn=fit_cfg,
        evaluate_metrics_aggregation_fn=weighted_avg,
    )
    config = ServerConfig(num_rounds=NUM_ROUNDS)
    return ServerAppComponents(config=config, strategy=strategy)

app = ServerApp(server_fn=server_fn)
