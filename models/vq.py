"""Nearest-code vector quantization with a straight-through gradient."""
import torch
from torch import nn
from torch.nn import functional as F


class VectorQuantizer(nn.Module):
    def __init__(self, num_codes=32, embedding_dim=32, commitment_weight=0.25):
        super().__init__()
        self.commitment_weight = commitment_weight
        self.codebook = nn.Embedding(num_codes, embedding_dim)
        nn.init.uniform_(self.codebook.weight, -1 / num_codes, 1 / num_codes)

    def forward(self, z):
        # z: [samples, embedding_dim]; distances: [samples, num_codes].
        codes = self.codebook.weight
        distances = (
            z.square().sum(dim=-1, keepdim=True)
            + codes.square().sum(dim=-1).unsqueeze(0)
            - 2 * z @ codes.T
        )
        indices = distances.argmin(dim=-1)
        selected = self.codebook(indices)

        # Codebook moves toward encoder outputs; encoder commits to chosen codes.
        codebook_loss = F.mse_loss(selected, z.detach())
        commitment_loss = F.mse_loss(z, selected.detach())
        vq_loss = codebook_loss + self.commitment_weight * commitment_loss

        # Forward value equals selected; downstream gradient passes to z.
        quantized = z + (selected - z).detach()
        return {
            "quantized": quantized,
            "indices": indices,
            "vq_loss": vq_loss,
            "codebook_loss": codebook_loss,
            "commitment_loss": commitment_loss,
        }
