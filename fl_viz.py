#!/usr/bin/env python3
# fl_viz.py
# Visualización de resultados en Flower (IoHT IDS o visión) con paleta apta para daltonismo (Okabe–Ito).
# - Escanea artifacts/global_model_round*.npz
# - Evalúa cada ronda con el pipeline del proyecto
# - Genera: metrics.csv, accuracy_vs_round.png, loss_vs_round.png
# - Última ronda: matriz_confusion.png (cmap 'cividis'), f1_por_clase.png (barras con paleta), reporte.html
#
# Requisitos:
#   pip install matplotlib scikit-learn
#
# Uso recomendado (ECU multiclase):
#   export TASK=ids
#   export IOT_DATASET=ecu
#   export ECU_PATH=/home/arkeuz/fl-wsl/ECU_IoHT.xlsx
#   export ECU_LABEL="Type of attack"
#   export IOT_LABEL_MODE=multi
#   python fl_viz.py
#
# Flags opcionales (sobrescriben env):
#   python fl_viz.py --task ids --iot-dataset ecu --data-path /ruta/ECU_IoHT.xlsx --label "Type of attack" --mode multi

import os
import sys
import argparse
import glob
import re
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cycler
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, confusion_matrix, classification_report
from matplotlib import patheffects as pe

# ---- Paleta Okabe–Ito (colorblind-safe) ----
OI_BLACK       = "#000000"
OI_ORANGE      = "#E69F00"
OI_SKYBLUE     = "#56B4E9"
OI_GREEN       = "#009E73"
OI_YELLOW      = "#F0E442"
OI_BLUE        = "#0072B2"
OI_VERMILLION  = "#D55E00"
OI_PURPLE      = "#CC79A7"
PALETTE_SEQ = [OI_BLUE, OI_ORANGE, OI_GREEN, OI_SKYBLUE, OI_VERMILLION, OI_PURPLE, OI_YELLOW, OI_BLACK]

# Ajustes globales de Matplotlib (ciclo de color accesible + grilla suave)
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 150,
    "axes.prop_cycle": cycler(color=PALETTE_SEQ),
    "axes.grid": True,
    "grid.alpha": 0.3,
})

# ---- Imports del proyecto ----
try:
    from data_utils import get_dataloaders as get_vis_loaders
    from model import Net as VisionNet, set_parameters as set_params_v
except Exception:
    get_vis_loaders = VisionNet = set_params_v = None

try:
    from data_utils_iot import get_iot_dataloaders
    from model_tabular import TabularNet, set_parameters as set_params_t
except Exception:
    get_iot_dataloaders = TabularNet = set_params_t = None


def load_ndarrays(path_npz: str):
    npz = np.load(path_npz)
    files_sorted = sorted(
        npz.files,
        key=lambda s: int(s.split("_")[1]) if "_" in s and s.split("_")[1].isdigit() else 0,
    )
    return [npz[k] for k in files_sorted]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=str, default=os.environ.get("TASK", "vision"))
    ap.add_argument("--iot-dataset", type=str, default=os.environ.get("IOT_DATASET", "wustl"))
    ap.add_argument("--data-path", type=str, default=os.environ.get("ECU_PATH") or os.environ.get("WUSTL_PATH"))
    ap.add_argument("--label", type=str, default=os.environ.get("ECU_LABEL") or os.environ.get("WUSTL_LABEL"))
    ap.add_argument("--mode", type=str, default=os.environ.get("IOT_LABEL_MODE", "bin"))
    ap.add_argument("--dataset", type=str, default=os.environ.get("DATASET", "pathmnist"))
    ap.add_argument("--outdir", type=str, default="artifacts/viz")
    return ap.parse_args()


def ensure_outdir(outdir):
    os.makedirs(outdir, exist_ok=True)


def get_artifacts():
    paths = sorted(glob.glob("artifacts/global_model_round*.npz"))
    if not paths:
        print("No se encontraron artifacts/global_model_round*.npz", file=sys.stderr)
    return paths


def build_loaders_and_model(task, args):
    device = torch.device("cpu")
    if task == "ids":
        assert get_iot_dataloaders is not None, "Falta data_utils_iot.py/model_tabular.py en PYTHONPATH"
        # Preparar entorno según flags
        if args.data_path:
            if args.iot_dataset.lower() == "ecu":
                os.environ["ECU_PATH"] = args.data_path
                if args.label:
                    os.environ["ECU_LABEL"] = args.label
                os.environ["IOT_DATASET"] = "ecu"
            elif args.iot_dataset.lower() == "wustl":
                os.environ["WUSTL_PATH"] = args.data_path
                if args.label:
                    os.environ["WUSTL_LABEL"] = args.label
                os.environ["IOT_DATASET"] = "wustl"
        if args.mode:
            os.environ["IOT_LABEL_MODE"] = args.mode

        result = get_iot_dataloaders(cid=0, dataset=os.environ.get("IOT_DATASET", "wustl"))
        if isinstance(result, tuple) and len(result) == 4:
            tl, vl, in_dim, n_cls = result
        else:
            tl, vl, in_dim, n_cls, _ = result  # ignoramos class_weights aquí
        net = TabularNet(input_dim=in_dim, num_classes=n_cls).to(device)
        return tl, vl, net, n_cls, device, "ids"

    # visión
    assert get_vis_loaders is not None, "Falta data_utils/model para visión"
    tl, vl, in_ch, n_cls, img_sz = get_vis_loaders(cid=0, dataset=args.dataset)
    net = VisionNet(in_channels=in_ch, num_classes=n_cls, image_size=img_sz).to(device)
    return tl, vl, net, n_cls, device, "vision"


def evaluate_model_on_loader(net, loader, criterion, device, task_kind):
    net.eval()
    tot = 0
    loss_sum = 0.0
    correct = 0
    all_y, all_p = [], []
    with torch.no_grad():
        for x, y in loader:
            y = y.squeeze().long() if task_kind == "vision" else y.long()
            x, y = x.to(device), y.to(device)
            logits = net(x)
            loss = criterion(logits, y)
            loss_sum += loss.item() * y.size(0)
            pred = logits.argmax(1)
            correct += (pred == y).sum().item()
            tot += y.size(0)
            all_y.append(y.cpu().numpy())
            all_p.append(pred.cpu().numpy())
    y_true = np.concatenate(all_y) if all_y else np.array([])
    y_pred = np.concatenate(all_p) if all_p else np.array([])
    acc = (correct / tot) if tot else 0.0
    avg_loss = (loss_sum / tot) if tot else 0.0
    return avg_loss, acc, y_true, y_pred


def main():
    args = parse_args()
    outdir = args.outdir
    ensure_outdir(outdir)

    artifacts = get_artifacts()
    if not artifacts:
        sys.exit(1)

    tl, vl, net, n_cls, device, task_kind = build_loaders_and_model(args.task.lower(), args)
    set_params = set_params_t if task_kind == "ids" else set_params_v
    criterion = nn.CrossEntropyLoss()

    rounds, losses, accs, f1_macros, f1_weighted = [], [], [], [], []
    rr = re.compile(r"round(\d+)\.npz$")

    for p in artifacts:
        m = rr.search(p)
        r = int(m.group(1)) if m else len(rounds) + 1
        params = load_ndarrays(p)
        set_params(net, params)
        loss, acc, y_true, y_pred = evaluate_model_on_loader(net, vl, criterion, device, task_kind)
        rounds.append(r)
        losses.append(loss)
        accs.append(acc)
        if y_true.size > 0:
            f1m = f1_score(y_true, y_pred, average="macro")
            f1w = f1_score(y_true, y_pred, average="weighted")
        else:
            f1m = float("nan")
            f1w = float("nan")
        f1_macros.append(f1m)
        f1_weighted.append(f1w)
        print(f"[r{r:03d}] loss={loss:.4f} acc={acc:.4f} f1_macro={f1m:.4f}")

    # ---- CSV ----
    csv_path = os.path.join(outdir, "metrics.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "loss", "accuracy", "f1_macro", "f1_weighted"])
        for r, l, a, fm, fw in zip(rounds, losses, accs, f1_macros, f1_weighted):
            w.writerow([r, f"{l:.6f}", f"{a:.6f}", f"{fm:.6f}", f"{fw:.6f}"])

    # ---- Gráficos de líneas con colores accesibles ----
    plt.figure()
    plt.plot(rounds, accs, marker="o", color=OI_BLUE)
    plt.xlabel("Ronda")
    plt.ylabel("Accuracy")
    plt.title("Accuracy vs Ronda")
    plt.savefig(os.path.join(outdir, "accuracy_vs_round.png"), bbox_inches="tight")
    plt.close()

    plt.figure()
    plt.plot(rounds, losses, marker="o", color=OI_VERMILLION)
    plt.xlabel("Ronda")
    plt.ylabel("Loss")
    plt.title("Loss vs Ronda")
    plt.savefig(os.path.join(outdir, "loss_vs_round.png"), bbox_inches="tight")
    plt.close()

    # ---- Última ronda: matriz de confusión (cividis) y F1 por clase ----
    last = artifacts[-1]
    params = load_ndarrays(last)
    set_params(net, params)
    _, _, y_true, y_pred = evaluate_model_on_loader(net, vl, criterion, device, task_kind)

    cm_png = f1_png = None
    if y_true.size > 0:
        cm = confusion_matrix(y_true, y_pred)

        # Matriz de confusión con colormap perceptual y texto contrastado
        plt.figure()
        im = plt.imshow(cm, interpolation="nearest", cmap="cividis")
        plt.title("Matriz de confusión (última ronda)")
        plt.xlabel("Predicho")
        plt.ylabel("Real")
        plt.colorbar(im)
        ticks = np.arange(cm.shape[0])
        plt.xticks(ticks)
        plt.yticks(ticks)
        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                txt = plt.text(
                    j, i, str(cm[i, j]),
                    ha = "center", va="center",
                    color = "white", fontsize=10, fontweight="bold"
                 )
                 #halo/controno negro para máxima legibilidad
                txt.set_path_effects([pe.withStroke(linewidth=2, foreground="black")])
        cm_png = os.path.join(outdir, "matriz_confusion.png")
        plt.savefig(cm_png, bbox_inches="tight")
        plt.close()

        # Barras de F1 por clase con paleta Okabe–Ito
        try:
            rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
            cls_keys = [k for k in rep.keys() if k.isdigit()]
            if cls_keys:
                f1_vals = [rep[k]["f1-score"] for k in cls_keys]
                colors = [PALETTE_SEQ[i % len(PALETTE_SEQ)] for i in range(len(cls_keys))]
                plt.figure()
                plt.bar([int(k) for k in cls_keys], f1_vals, color=colors, edgecolor=OI_BLACK, linewidth=0.7)
                plt.xlabel("Clase (índice)")
                plt.ylabel("F1-score")
                plt.title("F1 por clase (última ronda)")
                f1_png = os.path.join(outdir, "f1_por_clase.png")
                plt.savefig(f1_png, bbox_inches="tight")
                plt.close()
        except Exception:
            pass

    # ---- HTML simple con resultados ----
    html_path = os.path.join(outdir, "reporte.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write("<html><head><meta charset='utf-8'><title>Reporte FL</title></head><body>")
        f.write("<h1>Reporte de entrenamiento (Flower)</h1>")
        f.write(f"<p><b>Tarea:</b> {args.task}</p>")
        if args.task.lower() == "ids":
            f.write(
                f"<p><b>Dataset:</b> {args.iot_dataset} | <b>Modo:</b> {args.mode} | "
                f"<b>Ruta:</b> {args.data_path or os.environ.get('ECU_PATH') or os.environ.get('WUSTL_PATH')}</p>"
            )
        else:
            f.write(f"<p><b>Dataset visión:</b> {args.dataset}</p>")
        f.write("<h2>Curvas</h2>")
        f.write("<p><img src='accuracy_vs_round.png' width='640'></p>")
        f.write("<p><img src='loss_vs_round.png' width='640'></p>")
        f.write("<h2>Última ronda</h2>")
        if cm_png:
            f.write("<p><img src='matriz_confusion.png' width='640'></p>")
        if f1_png:
            f.write("<p><img src='f1_por_clase.png' width='640'></p>")
        f.write("<h2>Métricas (CSV)</h2>")
        f.write("<p><a href='metrics.csv'>metrics.csv</a></p>")
        f.write("</body></html>")

    print(f"[OK] CSV y gráficos en: {outdir}")
    print(f" - {os.path.join(outdir, 'metrics.csv')}")
    print(f" - {os.path.join(outdir, 'accuracy_vs_round.png')}")
    print(f" - {os.path.join(outdir, 'loss_vs_round.png')}")
    if cm_png:
        print(f" - {cm_png}")
    if f1_png:
        print(f" - {f1_png}")
    print(f" - {html_path}")


if __name__ == "__main__":
    main()
