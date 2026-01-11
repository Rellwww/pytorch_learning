import sys
print("Python:", sys.executable)
import torch
from torch import nn

torch.manual_seed(42)
if torch.cuda.is_available():
  torch.cuda.manual_seed_all(42)

x=[[1,2],[3,4],[5,6],[7,8]]
y=[[3],[7],[11],[15]]
X=torch.tensor(x).float()
Y=torch.tensor(y).float()
device='cuda' if torch.cuda.is_available() else 'cpu'
X=X.to(device)
Y=Y.to(device)

class MyNeuralNet(nn.Module):
  def __init__(self):
    super().__init__()
    self.input_to_hidden_layer=nn.Linear(2,8)
    self.hidden_layer_activation=nn.ReLU()
    self.hidden_to_output_layer=nn.Linear(8,1)

  def forward(self,x):
    x=self.input_to_hidden_layer(x)
    x=self.hidden_layer_activation(x)
    x=self.hidden_to_output_layer(x)
    return x
  
if __name__=="__main__":
  mynet=MyNeuralNet().to(device)
  #print(mynet.input_to_hidden_layer.weight)
  mynet.parameters()
  for param in mynet.parameters():
    print(param)
  loss_func=nn.MSELoss()
  _Y=mynet(X)
    