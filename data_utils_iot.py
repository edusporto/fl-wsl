# data_utils_iot.py
# Carga y prepara datasets IoHT tabulares (WUSTL-EHMS-2020, ECU-IoHT).
# Cambios clave:
# - Lectura robusta de CSV/XLSX (openpyxl/xlrd)
# - Detección flexible de columna de etiqueta (o especificable por env var)
# - Mapeo de etiquetas: binario ('bin') o multiclase ('multi')
# - Partición no-IID Dirichlet
# - Forzar n_classes=2 si IOT_LABEL_MODE=bin (evita "Target out of bounds")

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import TensorDataset, DataLoader

# -------------- Diales por entorno --------------
PARTITION       = os.environ.get("PARTITION", "dirichlet")   # 'dirichlet' | 'halves'
ALPHA           = float(os.environ.get("ALPHA", "0.3"))
SEED            = int(os.environ.get("SEED", "42"))
BATCH_SIZE      = int(os.environ.get("BATCH_SIZE", "256"))
WORKERS         = int(os.environ.get("WORKERS", "0"))
N_CLIENTS       = int(os.environ.get("N_CLIENTS", "2"))
SUBSAMPLE_FRAC  = float(os.environ.get("SUBSAMPLE_FRAC", "1.0"))  # opcional, para demos rápidas

# Etiquetas/Columnas para IoHT
IOT_LABEL_MODE  = os.environ.get("IOT_LABEL_MODE", "bin").lower()  # 'bin' | 'multi'
WUSTL_LABEL     = os.environ.get("WUSTL_LABEL", "")                # nombre de columna de etiqueta (opcional)
ECU_LABEL       = os.environ.get("ECU_LABEL", "")                  # idem para ECU
ECU_SHEET       = os.environ.get("ECU_SHEET", "")                  # hoja de Excel (opcional)

# -------------- Utilidades --------------
def _dirichlet_indices(y, n_clients=2, alpha=0.3, seed=42):
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    idx_per_class = [np.where(y == c)[0] for c in classes]
    buckets = [[] for _ in range(n_clients)]
    for ids in idx_per_class:
        rng.shuffle(ids)
        probs = rng.dirichlet([alpha] * n_clients)
        cuts = (np.cumsum(probs) * len(ids)).astype(int)[:-1]
        parts = np.split(ids, cuts)
        for i in range(n_clients):
            buckets[i].extend(parts[i])
    return [np.array(b) for b in buckets]

def _read_table(path: str, sheet: str | None = None) -> pd.DataFrame:
    pl = path.lower()
    if pl.endswith((".csv", ".txt")):
        return pd.read_csv(path)
    if pl.endswith((".xls", ".xlsx")):
        return pd.read_excel(path, sheet_name=sheet if sheet else 0)
    raise ValueError(f"Formato no soportado: {path}")

def _choose_label_column(df: pd.DataFrame, explicit: str | None):
    if explicit:
        if explicit in df.columns:
            return explicit
        # case-insensitive
        matches = [c for c in df.columns if c.lower() == explicit.lower()]
        if matches:
            return matches[0]
    # candidatos comunes
    candidates = [c for c in df.columns if c.lower() in ("label", "class", "attack", "target", "y")]
    return candidates[0] if candidates else df.columns[-1]

def _encode_labels(y_series: pd.Series, mode: str):
    """Devuelve y (np.int) y lista de clases."""
    if mode == "bin":
        def to_bin(v):
            s = str(v).strip().lower()
            # mapea benign/normal/0/... -> 0; resto -> 1
            if s in ("0", "false", "benign", "normal", "no", "none", "healthy"):
                return 0
            return 1
        y = y_series.map(to_bin).astype(int).to_numpy()
        # Normaliza por si quedaron valores fuera de {0,1}
        y = np.where(y > 0, 1, 0).astype(int)
        return y, [0, 1]
    else:
        # multiclase: factoriza cadenas a códigos 0..C-1
        y_cat = y_series.astype("category")
        y = y_cat.cat.codes.to_numpy()
        classes = list(y_cat.cat.categories)
        return y, classes

def _prep_xy(df: pd.DataFrame, label_col: str | None, mode: str):
    ycol = _choose_label_column(df, label_col)
    y_raw = df[ycol]
    X = df.drop(columns=[ycol]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y, classes = _encode_labels(y_raw, mode)
    # Sanidad en binario
    if mode == "bin":
        uniq = set(np.unique(y).tolist())
        assert uniq.issubset({0, 1}), f"Etiquetas inesperadas en binario: {uniq}"
    return X.to_numpy(dtype=np.float32), y, classes

def _prepare_wustl_frame(df, label_col, mode="bin"):
    # 1) separa etiqueta
    y = df[label_col].copy()
    X = df.drop(columns=[label_col]).copy()

    # 2) identifica tipos
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    # 3) one-hot de categóricas (sin drop_first para que sea estável)
    if cat_cols:
        X = pd.get_dummies(X, columns=cat_cols, dummy_na=False)
    # ordena columnas por nombre para estabilidad
    X = X.reindex(sorted(X.columns), axis=1)

    # 4) convierte etiqueta a binaria/multi según 'mode'
    if mode == "bin":
        # si tu CSV trae una etiqueta binaria ya limpia, puedes mapear a {0,1}
        # por ejemplo: y = (y != "No Attack").astype(int)  # AJUSTA si corresponde
        # si ya viene en 0/1, déjalo tal cual:
        y = pd.factorize(y)[0] if y.dtype == object else y.astype(int)
        # normaliza a {0,1}
        y = (y > y.min()).astype(int)
        n_cls = 2
    else:
        # multiclase
        y = pd.factorize(y)[0]
        n_cls = int(y.max() + 1)

    X = X.astype(np.float32)
    in_dim = X.shape[1]
    return X, y.values, in_dim, n_cls

# -------------- Loaders específicos --------------
def load_wustl(path: str, mode: str):
    df = _read_table(path)
    return _prep_xy(df, WUSTL_LABEL or None, mode)

def load_ecu(path: str, mode: str, sheet: str | None):
    df = _read_table(path, sheet)
    return _prep_xy(df, ECU_LABEL or None, mode)

# -------------- API principal --------------
def get_iot_dataloaders(cid: int, dataset: str = "wustl", n_clients: int | None = None):
    n_clients = n_clients or N_CLIENTS
    ds = dataset.lower()

    if ds == "wustl":
        path = os.environ.get("WUSTL_PATH")
        if not path:
            raise ValueError("Define WUSTL_PATH con la ruta al CSV/XLS de WUSTL-EHMS-2020")
        X, y, classes = load_wustl(path, IOT_LABEL_MODE)
    elif ds == "ecu":
        path = os.environ.get("ECU_PATH")
        if not path:
            raise ValueError("Define ECU_PATH con la ruta al XLS/XLSX de ECU-IoHT")
        X, y, classes = load_ecu(path, IOT_LABEL_MODE, ECU_SHEET or None)
    else:
        raise ValueError("dataset debe ser 'wustl' o 'ecu'")

    # Split estratificado (20% test compartido)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

    # Escalado (fit en train, aplicar a ambos)
    scaler = StandardScaler().fit(Xtr)
    Xtr = scaler.transform(Xtr).astype(np.float32)
    Xte = scaler.transform(Xte).astype(np.float32)

    # Partición no-IID para train
    if PARTITION == "dirichlet":
        buckets = _dirichlet_indices(ytr, n_clients=n_clients, alpha=ALPHA, seed=SEED)
        idx = buckets[int(cid)]
    else:
        # reparto simple round-robin por índice (demo)
        idx = np.arange(len(ytr))[int(cid) :: n_clients]

    # Submuestreo opcional (para demos rápidas)
    if SUBSAMPLE_FRAC < 1.0:
        m = max(1, int(len(idx) * SUBSAMPLE_FRAC))
        rng = np.random.default_rng(SEED + int(cid))
        idx = rng.choice(idx, size=m, replace=False)

    # Tensores/DataLoaders
    Xtr_t = torch.tensor(Xtr[idx], dtype=torch.float32)
    ytr_t = torch.tensor(ytr[idx], dtype=torch.long)
    Xte_t = torch.tensor(Xte, dtype=torch.float32)
    yte_t = torch.tensor(yte, dtype=torch.long)

    trainloader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=BATCH_SIZE, shuffle=True,  num_workers=WORKERS)
    testloader  = DataLoader(TensorDataset(Xte_t, yte_t), batch_size=1024,    shuffle=False, num_workers=WORKERS)

    input_dim = X.shape[1]
    # Forzar 2 clases en binario; multiclase usa el conteo real
    if IOT_LABEL_MODE == "bin":
        n_classes = 2
    else:
        n_classes = int(np.unique(y).size)

    return trainloader, testloader, input_dim, n_classes
