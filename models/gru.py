"""Small continuous-representation baseline, reusable by the later VQ model."""
import torch
from torch import nn


class GRUEncoder(nn.Module):
    def __init__(self, n_features=8, hidden_dim=32):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden_dim, batch_first=True)

    def forward(self, x):
        # x: [stocks or samples, history, features]. Hidden: [1, samples, hidden].
        _, hidden = self.gru(x)
        return hidden[-1]


class GRUPredictor(nn.Module):
    def __init__(self, n_features=8, hidden_dim=32):
        super().__init__()
        self.encoder = GRUEncoder(n_features, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        return self.head(self.encoder(x))
