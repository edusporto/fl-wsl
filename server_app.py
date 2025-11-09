# server_app.py
# ------------------------------------------------------------
# ServerApp de Flower con:
#  - Estrategia FedAvg
#  - Guardado automático de checkpoints (.npz) por ronda en ruta ABSOLUTA
#  - Privacidad diferencial en el SERVIDOR (clipping + ruido gaussiano) opcional
#  - Configuración vía variables de entorno
#  - Agregación de métricas ponderada
#
# ENV útiles:
#   ARTIFACTS_DIR=./backups/fl-wsl/artifacts
#   NUM_ROUNDS=5 LOCAL_EPOCHS=1 LR=0.001 EVAL_EVERY=1
#   NUM_SAMPLED_CLIENTS=2
#   SERVER_DP_CLIP=1.0 SERVER_DP_NOISE=1.0  (DP ON si NOISE>0)
# ------------------------------------------------------------

import os
from typing import Dict, List, Tuple

import numpy as np
import flwr as fl
from flwr.common import Metrics, parameters_to_ndarrays
from flwr.server import ServerApp, ServerConfig
from flwr.server.strategy import FedAvg

# Wrapper DP server-side (Flower 1.x)
try:
    from flwr.server.strategy import DifferentialPrivacyServerSideFixedClipping
    _HAS_SERVER_DP = True
except Exception:  # pragma: no cover
    DifferentialPrivacyServerSideFixedClipping = None  # type: ignore
    _HAS_SERVER_DP = False


# ------------------------ Helpers ENV ------------------------
def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except Exception:
        return default

def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except Exception:
        return default

def _env_str(name: str, default: str) -> str:
    return os.environ.get(name, default)


# ------------------- Configuración global --------------------
NUM_ROUNDS: int         = _env_int("NUM_ROUNDS", 3)
LOCAL_EPOCHS: int       = _env_int("LOCAL_EPOCHS", 1)
LR: float               = _env_float("LR", 1e-3)
EVAL_EVERY: int         = _env_int("EVAL_EVERY", 1)
NUM_SAMPLED_CLIENTS: int = _env_int("NUM_SAMPLED_CLIENTS", 2)

SERVER_DP_CLIP: float   = _env_float("SERVER_DP_CLIP", 1.0)  # C
SERVER_DP_NOISE: float  = _env_float("SERVER_DP_NOISE", 0.0) # σ

ARTIF_DIR: str          = _env_str("ARTIFACTS_DIR", f"./artifacts")
# ARTIF_DIR: str          = _env_str("ARTIFACTS_DIR", "./backups/artifacts")
os.makedirs(ARTIF_DIR, exist_ok=True)
print(f"[ARTIF_DIR] {ARTIF_DIR}", flush=True)


# --------------- Config que se envía a clientes ---------------
def fit_config(server_round: int) -> Dict[str, str]:
    return {
        "local_epochs": str(LOCAL_EPOCHS),
        "lr": str(LR),
    }

def evaluate_config(server_round: int) -> Dict[str, str]:
    return {
        "server_round": str(server_round),
        "evaluate": "1" if (server_round % max(EVAL_EVERY, 1) == 0) else "0",
    }


# --------------- Agregación de métricas globales --------------
def metrics_aggregation_fn(results: List[Tuple[int, Metrics]]) -> Metrics:
    if not results:
        return {}
    total_examples = sum(n for n, _ in results)
    keys = set().union(*(m.keys() for _, m in results))
    agg: Dict[str, float] = {}
    for k in keys:
        num = sum(m.get(k, 0.0) * n for n, m in results)
        agg[k] = float(num / max(total_examples, 1))
    return agg


# --------------- Estrategia con guardado por ronda ------------
class SaveModelStrategy(FedAvg):
    """Extiende FedAvg para guardar .npz del global por ronda."""

    def aggregate_fit(self, server_round, results, failures):
        output = super().aggregate_fit(server_round, results, failures)
        if output is not None:
            parameters, _ = output  # (Parameters, aggregated_metrics)
            ndarrays = parameters_to_ndarrays(parameters)
            out_path = os.path.join(ARTIF_DIR, f"global_model_round{server_round:03d}.npz")
            # Guarda arrays posicionales: arr_0, arr_1, ...
            np.savez(out_path, *ndarrays)
            print(f"[SaveModel] guardado: {out_path}", flush=True)
        return output


# ------------------- Construcción de estrategia ----------------
def build_strategy() -> fl.server.strategy.Strategy:
    base = SaveModelStrategy(
        fraction_fit=1.0,                     # o <1.0 si quieres muestreo por fracción
        min_fit_clients=NUM_SAMPLED_CLIENTS,
        min_available_clients=NUM_SAMPLED_CLIENTS,
        fraction_evaluate=1.0,
        min_evaluate_clients=NUM_SAMPLED_CLIENTS,
        on_fit_config_fn=fit_config,
        on_evaluate_config_fn=evaluate_config,
        evaluate_metrics_aggregation_fn=metrics_aggregation_fn,
        fit_metrics_aggregation_fn=metrics_aggregation_fn,
    )

    # Envolver con DP server-side si está disponible y activado
    if _HAS_SERVER_DP and SERVER_DP_NOISE > 0.0 and SERVER_DP_CLIP > 0.0:
        strategy = DifferentialPrivacyServerSideFixedClipping(
            base,
            noise_multiplier=SERVER_DP_NOISE,          # σ
            clipping_norm=SERVER_DP_CLIP,              # C
            num_sampled_clients=NUM_SAMPLED_CLIENTS,   # coherente con setup
        )
        print(
            f"[Server DP] Activo | clip={SERVER_DP_CLIP} | sigma={SERVER_DP_NOISE} | "
            f"num_sampled_clients={NUM_SAMPLED_CLIENTS}",
            flush=True,
        )
        return strategy

    if SERVER_DP_NOISE > 0.0 and not _HAS_SERVER_DP:
        print(
            "[Server DP] Solicitado pero el wrapper DifferentialPrivacyServerSideFixedClipping "
            "no está disponible en esta versión de Flower. Continuando sin DP.",
            flush=True,
        )
    else:
        print("[Server DP] Desactivado (noise=0).", flush=True)

    return base


# ------------------- Instancia del ServerApp -------------------
app = ServerApp(
    strategy=build_strategy(),
    config=ServerConfig(num_rounds=NUM_ROUNDS),
)

# Alias opcional por compatibilidad
server_app = app
