# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict

class Net(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 10, image_size: int = 28):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, 3, 1)
        self.bn1   = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.bn2   = nn.BatchNorm2d(64)
        self.drop  = nn.Dropout(0.25)
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, image_size, image_size)
            x = F.relu(self.bn1(self.conv1(dummy)))
            x = F.relu(self.bn2(self.conv2(x)))
            x = F.max_pool2d(x, 2)
            x = self.drop(x)
            n_flat = x.flatten(1).shape[1]
        self.fc1  = nn.Linear(n_flat, 128)
        self.fc2  = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)
        x = self.drop(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

def get_parameters(model):
    return [v.cpu().numpy() for _, v in model.state_dict().items()]

def set_parameters(model, parameters):
    # Fuerza FP32 al restaurar (por si recibes FP16 desde la red)
    keys = list(model.state_dict().keys())
    state = OrderedDict({k: torch.tensor(v, dtype=torch.float32) for k, v in zip(keys, parameters)})
    model.load_state_dict(state, strict=True)
