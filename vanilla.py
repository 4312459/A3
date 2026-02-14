import random
import numpy as np
import torch as tr

seed = 4312459                    # <<<<<<<<<<<<<<<< Your UPM ID Goes Here
random.seed(seed)
np.random.seed(seed)
tr.manual_seed(seed)

class SimpleFeedForwardNet(tr.nn.Module):

  def __init__(self):
    super().__init__() 
    self.linear1 = tr.nn.Linear(784, 128, bias=True)       # 784 -> 128 - Layer 1 -- Affine Transformation (Linear with Bias)
    self.linear2 = tr.nn.Linear(128, 64, bias=True)       # 128 -> 32  - Layer 2 -- Linear Transformation (no bias)
    self.linear3 = tr.nn.Linear(64, 32, bias=True)  
    self.linear4 = tr.nn.Linear(32, 10, bias=True)       # 32 -> 10  - Layer 3 -- Affine Transformation (Linear with Bias)
    self.init_weights()

  def init_weights(self):

    tr.nn.init.xavier_normal_(self.linear1.weight)
    tr.nn.init.normal_(self.linear2.weight)
    tr.nn.init.uniform_(self.linear3.weight, a=-0.1, b=0.1)
    tr.nn.init.xavier_normal_(self.linear4.weight)

    tr.nn.init.zeros_(self.linear1.bias)
    tr.nn.init.zeros_(self.linear2.bias)
    tr.nn.init.zeros_(self.linear3.bias)
    tr.nn.init.zeros_(self.linear4.bias)

  
  def forward(self, x):
    x = self.linear1(x)
    x = tr.nn.functional.relu(x)
    x = self.linear2(x)
    x = tr.nn.functional.relu(x)
    x = self.linear3(x)
    x = tr.nn.functional.relu(x)       
    x = self.linear4(x)   
    
    return x

 
model = SimpleFeedForwardNet()                                          # Architecture
optimizer = tr.optim.SGD(model.parameters(), lr=0.001)   # Optimizer

loss_fn = tr.nn.CrossEntropyLoss()                                      # Objective Function [DO NOT CHANGE !]



                         
                         
                         

