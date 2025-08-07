import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

#extends nn.Module
class Model(nn.Module):
    def __init__(self, input_size):
        super(Model, self).__init__()

        #creating three layers
        self.network = nn.Sequential(
            nn.Linear(input_size, 512),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
                
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
                
            nn.Linear(128, 1)
        )
    
    def forward(self, x):
        return self.network(x)