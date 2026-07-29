
import torch
import torch.nn as nn
from dataset import TitanicDataset

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class Model(nn.Module):
    def __init__(self):
        super().__init__()

        self.layer = nn.Sequential(
            nn.Linear(11, 64),
            nn.Sigmoid(),
            nn.Dropout1d(0.3),

            nn.Linear(64, 32),
            nn.Sigmoid(),
            nn.Dropout1d(0.3),

            nn.Linear(32, 32),
            nn.Sigmoid(),
            nn.Dropout1d(0.3),

            nn.Linear(32, 16),
            nn.Sigmoid(),
            nn.Dropout1d(0.3),

            nn.Linear(16, 1)
        )
        

    def forward(self, x):
        
        return self.layer(x)

