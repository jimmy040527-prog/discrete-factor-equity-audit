"""Minimal GRU–VQ predictor; no cross-stock attention or portfolio layer yet."""
from torch import nn
from models.gru import GRUEncoder
from models.vq import VectorQuantizer


class GRUVQPredictor(nn.Module):
    def __init__(self, n_features=8, hidden_dim=32, num_codes=32, commitment_weight=0.25):
        super().__init__()
        self.encoder = GRUEncoder(n_features, hidden_dim)
        self.vq = VectorQuantizer(num_codes, hidden_dim, commitment_weight)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        result = self.vq(self.encoder(x))
        result['prediction'] = self.head(result['quantized'])
        return result
