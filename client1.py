import argparse, flwr as fl, torch, torch.nn as nn
from torch.optim import SGD
from model import Net, get_parameters, set_parameters
from data_utils import get_dataloaders
DEVICE = torch.device("cpu")
def train(net, loader, epochs=1, lr=0.01, momentum=0.9):
    net.train(); crit=nn.CrossEntropyLoss(); opt=SGD(net.parameters(), lr=lr, momentum=momentum)
    for _ in range(epochs):
        for x,y in loader:
            x,y=x.to(DEVICE),y.to(DEVICE); opt.zero_grad(); loss=crit(net(x),y); loss.backward(); opt.step()
def test(net, loader):
    net.eval(); crit=nn.CrossEntropyLoss(); n_correct=n_total=0; loss_sum=0.0
    with torch.no_grad():
        for x,y in loader:
            x,y=x.to(DEVICE),y.to(DEVICE); logits=net(x); loss=crit(logits,y)
            loss_sum+=loss.item()*y.size(0); n_correct+=(logits.argmax(1)==y).sum().item(); n_total+=y.size(0)
    return loss_sum/n_total, n_correct/n_total
class FlowerClient(fl.client.NumPyClient):
    def __init__(self,cid:int): self.net=Net().to(DEVICE); self.trainloader,self.testloader=get_dataloaders(cid)
    def get_parameters(self,config): return get_parameters(self.net)
    def fit(self,parameters,config): set_parameters(self.net,parameters); train(self.net,self.trainloader,epochs=int(config.get("local_epochs",1)), lr=float(config.get("lr",0.01))); return get_parameters(self.net), len(self.trainloader.dataset), {}
    def evaluate(self,parameters,config): set_parameters(self.net,parameters); loss,acc=test(self.net,self.testloader); return float(loss), len(self.testloader.dataset), {"accuracy":float(acc)}
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--server",type=str,default="127.0.0.1:8080"); ap.add_argument("--cid",type=int,required=True)
    args=ap.parse_args(); fl.client.start_numpy_client(server_address=args.server, client=FlowerClient(args.cid))

