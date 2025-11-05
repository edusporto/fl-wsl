import numpy as np, torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
def get_dataloaders(cid: int, batch_size: int = 32):
    tfm = transforms.Compose([transforms.ToTensor()])
    train = datasets.MNIST("./data", train=True, download=True, transform=tfm)
    test  = datasets.MNIST("./data", train=False, download=True, transform=tfm)
    y = np.array(train.targets)
    idx = np.where(y < 5)[0] if int(cid)==0 else np.where(y >= 5)[0]
    train_subset = Subset(train, idx)
    return DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=2), \
           DataLoader(test, batch_size=128, shuffle=False, num_workers=2)

