import os, numpy as np, flwr as fl
from flwr.common import parameters_to_ndarrays
from flwr.server.strategy import FedAvg
ROUNDS = int(os.getenv("ROUNDS", "10"))
class SaveModel(FedAvg):
    def aggregate_fit(self, rnd, results, failures):
        agg, metrics = super().aggregate_fit(rnd, results, failures)
        if agg is not None:
            nd = parameters_to_ndarrays(agg)
            np.savez(f"global_model_round{rnd:03d}.npz", *nd)
        return agg, metrics
def fit_cfg(rnd:int): return {"local_epochs": 1 if rnd<2 else 2, "lr": 0.01}
if __name__=="__main__":
    strat = SaveModel(fraction_fit=1.0, fraction_evaluate=1.0, min_fit_clients=2, min_evaluate_clients=2, min_available_clients=2, on_fit_config_fn=fit_cfg)
    fl.server.start_server(server_address="0.0.0.0:8080", config=fl.server.ServerConfig(num_rounds=ROUNDS), strategy=strat)
