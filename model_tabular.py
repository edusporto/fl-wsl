# model_tabular.py
import torch, torch.nn as nn
from collections import OrderedDict

class TabularNet(nn.Module):
    def __init__(self, input_dim: int, num_classes: int = 2, hidden=(128, 64), p=0.25):
        super().__init__()
        layers = []
        in_d = input_dim
        for h in hidden:
            layers += [nn.Linear(in_d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(p)]
            in_d = h
        layers += [nn.Linear(in_d, num_classes)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):  # x: [B, D]
        return self.net(x)

def get_parameters(model):
    return [v.detach().cpu().numpy() for _, v in model.state_dict().items()]

def set_parameters(model, params):
    keys = list(model.state_dict().keys())
    state = OrderedDict({k: torch.tensor(v, dtype=torch.float32) for k, v in zip(keys, params)})
    model.load_state_dict(state, strict=True)
