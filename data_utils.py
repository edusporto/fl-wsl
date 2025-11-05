# data_utils.py
import os
import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
import medmnist
from medmnist import INFO

DEFAULT_DATASET   = os.environ.get("DATASET", "pathmnist")
PARTITION         = os.environ.get("PARTITION", "dirichlet")  # 'dirichlet' | 'halves'
DIRICHLET_ALPHA   = float(os.environ.get("ALPHA", "0.3"))
SEED              = int(os.environ.get("SEED", "42"))
BATCH_SIZE        = int(os.environ.get("BATCH_SIZE", "128"))  # sube batch para menos steps
WORKERS           = int(os.environ.get("WORKERS", "0"))       # 0 suele ir mejor en WSL
SUBSAMPLE_FRAC    = float(os.environ.get("SUBSAMPLE_FRAC", "1.0"))  # p.ej., 0.5 para demos rápidas

def _get_meta(dataset: str):
    info = INFO[dataset]
    n_channels = int(info.get("n_channels", 1))
    n_classes  = info.get("n_classes", info.get("n_class", None))
    if n_classes is None:
        labels_meta = info.get("label")
        n_classes = len(labels_meta) if labels_meta is not None else None
    img_size   = int(info.get("img_size", 28))
    DataClass  = getattr(medmnist, info["python_class"])
    return DataClass, n_channels, int(n_classes), img_size

def _dirichlet_indices(y, n_cls, n_clients=2, alpha=0.3, seed=42):
    rng = np.random.default_rng(seed)
    idx_per_class = [np.where(y == c)[0] for c in range(n_cls)]
    clients = [[] for _ in range(n_clients)]
    for idxs in idx_per_class:
        rng.shuffle(idxs)
        probs = rng.dirichlet([alpha]*n_clients)
        cuts = (np.cumsum(probs)*len(idxs)).astype(int)[:-1]
        parts = np.split(idxs, cuts)
        for i in range(n_clients):
            clients[i].extend(parts[i])
    return [np.array(ci) for ci in clients]

def get_dataloaders(cid: int, batch_size: int = None, dataset: str = None):
    dataset   = dataset or DEFAULT_DATASET
    batch_sz  = batch_size or BATCH_SIZE

    DataClass, in_ch, n_cls, img_size = _get_meta(dataset)

    mean = [0.5]*in_ch
    std  = [0.5]*in_ch
    tfm_train = transforms.Compose([
        transforms.ToTensor(),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.Normalize(mean, std),
    ])
    tfm_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train = DataClass(split="train", transform=tfm_train, download=True)
    test  = DataClass(split="test",  transform=tfm_test,  download=True)

    y_train = np.array(train.labels).squeeze()

    if PARTITION == "dirichlet":
        all_idx = _dirichlet_indices(y_train, n_cls, n_clients=2, alpha=DIRICHLET_ALPHA, seed=SEED)
        idx = all_idx[int(cid)]
    else:
        mid = n_cls // 2
        idx = np.where(y_train < mid)[0] if int(cid)==0 else np.where(y_train >= mid)[0]

    # ---- Submuestreo opcional para acelerar (p.ej., SUBSAMPLE_FRAC=0.5) ----
    if SUBSAMPLE_FRAC < 1.0:
        rng = np.random.default_rng(SEED + int(cid))
        m = max(1, int(len(idx) * SUBSAMPLE_FRAC))
        idx = rng.choice(idx, size=m, replace=False)

    train_subset = Subset(train, idx)
    trainloader = DataLoader(train_subset, batch_size=batch_sz, shuffle=True,  num_workers=WORKERS)
    testloader  = DataLoader(test,        batch_size=128,     shuffle=False, num_workers=WORKERS)

    return trainloader, testloader, in_ch, n_cls, img_size
