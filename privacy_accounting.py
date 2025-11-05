# privacy_accounting.py
# ------------------------------------------------------------
# Calcula epsilon (ε) para Differential Privacy con RDPAccountant (Opacus)
# Soporta dos modos:
#   - server: DP central (usa rounds, q = m/N, sigma, delta)
#   - client: DP local (usa rounds_participated, sigma, delta, q=1.0)
#
# Prioridad de parámetros:
#   1) CLI flags
#   2) Variables de entorno
#   3) Defaults
#
# Ejemplos:
#   python privacy_accounting.py --mode server --rounds 5 --q 1.0 --sigma 1.0 --delta 1e-5
#   python privacy_accounting.py --mode client --rounds 10 --sigma 0.5 --delta 1e-5
#
# Con entorno:
#   export NUM_ROUNDS=5 SERVER_DP_NOISE=1.0 NUM_SAMPLED_CLIENTS=2 TOTAL_CLIENTS=2
#   python privacy_accounting.py --mode server
#
#   export CLIENT_ROUNDS=10 DP_NOISE_MULT=0.5
#   python privacy_accounting.py --mode client
# ------------------------------------------------------------

import os
import argparse
from opacus.accountants import RDPAccountant

def env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except Exception:
        return default

def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except Exception:
        return default

def compute_epsilon(rounds: int, q: float, sigma: float, delta: float) -> float:
    acct = RDPAccountant()
    for _ in range(rounds):
        acct.step(noise_multiplier=sigma, sample_rate=q)
    return acct.get_epsilon(delta=delta)

def main():
    p = argparse.ArgumentParser(description="RDP Privacy Accounting (ε)")

    p.add_argument("--mode", choices=["server", "client"], required=True,
                   help="server: DP central; client: DP local")
    p.add_argument("--rounds", type=int, default=None,
                   help="Rondas (server) o rondas en las que el cliente participó (client)")
    p.add_argument("--q", type=float, default=None,
                   help="Fracción de muestreo por ronda (m/N). En client mode se ignora (usa 1.0).")
    p.add_argument("--sigma", type=float, default=None,
                   help="Multiplicador de ruido (σ)")
    p.add_argument("--delta", type=float, default=None,
                   help="Delta para ε(δ)")
    p.add_argument("--report", type=str, default=None,
                   help="Ruta para guardar un informe (txt). Ej: artifacts/privacy_report.txt")

    args = p.parse_args()

    # Defaults por modo + ENV
    if args.mode == "server":
        # rounds
        rounds = args.rounds if args.rounds is not None else env_int("NUM_ROUNDS", 5)

        # q = m/N
        if args.q is not None:
            q = args.q
        else:
            m = env_int("NUM_SAMPLED_CLIENTS", 2)
            N = env_int("TOTAL_CLIENTS", 2)  # define TOTAL_CLIENTS en tu entorno
            q = m / max(N, 1)

        # sigma
        sigma = args.sigma if args.sigma is not None else env_float("SERVER_DP_NOISE", 1.0)

        # delta
        delta = args.delta if args.delta is not None else env_float("DELTA", 1e-5)

    else:  # client
        # rounds (participaciones del cliente; usa tu propio conteo si varía)
        rounds = args.rounds if args.rounds is not None else env_int("CLIENT_ROUNDS", 10)

        q = 1.0  # LDP: cada release es del propio cliente
        sigma = args.sigma if args.sigma is not None else env_float("DP_NOISE_MULT", 0.5)
        delta = args.delta if args.delta is not None else env_float("DELTA", 1e-5)

    eps = compute_epsilon(rounds=rounds, q=q, sigma=sigma, delta=delta)

    # Mensaje
    header = f"[Privacy Accounting] mode={args.mode}"
    msg = (
        f"{header}\n"
        f"  rounds = {rounds}\n"
        f"  q      = {q:.6f}\n"
        f"  sigma  = {sigma}\n"
        f"  delta  = {delta}\n"
        f"  --> epsilon = {eps:.4f}\n"
    )
    print(msg)

    if args.report:
        os.makedirs(os.path.dirname(args.report), exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as f:
            f.write(msg)
        print(f"[OK] Reporte guardado en: {args.report}")

if __name__ == "__main__":
    main()
