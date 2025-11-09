# inference.py (versión unificada)
import os, sys, numpy as np, torch, torch.nn as nn
from data_utils import get_dataloaders
from data_utils_iot import get_iot_dataloaders
from model import Net as VisionNet, set_parameters as set_params_v
from model_tabular import TabularNet, set_parameters as set_params_t

def load_ndarrays(path_npz: str):
    npz = np.load(path_npz)
    return [npz[k] for k in sorted(npz.files, key=lambda s: int(s.split("_")[1]))]

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv)>1 else "artifacts/global_model_round003.npz"
    TASK = os.environ.get("TASK", "vision").lower()

    if TASK == "ids":
        which = os.environ.get("IOT_DATASET", "wustl").lower()
        _, testloader, in_dim, n_cls = get_iot_dataloaders(cid=0, dataset=which)
        net = TabularNet(input_dim=in_dim, num_classes=n_cls)
        params = load_ndarrays(path); set_params_t(net, params)
    else:
        dataset = os.environ.get("DATASET", "pathmnist")
        _, testloader, in_ch, n_cls, img_sz = get_dataloaders(cid=0, dataset=dataset)
        net = VisionNet(in_channels=in_ch, num_classes=n_cls, image_size=img_sz)
        params = load_ndarrays(path); set_params_v(net, params)

    net.eval(); crit = nn.CrossEntropyLoss(); correct=total=0; loss_sum=0.0
    with torch.no_grad():
        for x,y in testloader:
            logits = net(x); loss_sum += crit(logits, y.squeeze().long() if TASK!="ids" else y).item()*y.size(0)
            correct += (logits.argmax(1) == (y.squeeze().long() if TASK!="ids" else y)).sum().item()
            total += y.size(0)
    print(f"Test loss: {loss_sum/total:.4f} | Test acc: {correct/total:.4f}")
