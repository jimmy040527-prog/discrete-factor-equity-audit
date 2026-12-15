"""Matched 32-parameter correction heads: standardized continuous z versus fixed VQ q."""
import torch
from models.residual_vq import ResidualVQGRU


class MatchedCorrectionGRU(ResidualVQGRU):
    def __init__(self,pretrained,centers,latent_mean,latent_std,mode):
        if mode not in ['continuous','discrete']:raise ValueError('Unknown correction input')
        super().__init__(pretrained,centers,latent_mean,latent_std,True)
        self.mode=mode
        self.base.requires_grad_(False)
        self.base.eval()

    def train(self,mode=True):
        super().train(mode);self.base.eval();return self

    def forward(self,x):
        z=self.base.encoder(x);normalized=(z-self.latent_mean)/self.latent_std
        quantized,indices=self.assign(z)
        features=normalized if self.mode=='continuous' else quantized
        delta=self.correction(features);original=self.base.head(z)
        with torch.no_grad():_,reference_indices=self.assign(self.reference(x))
        return dict(prediction=original+delta,continuous_prediction=original,correction=delta,
                    indices=indices,reference_indices=reference_indices,anchor_kl=z.new_zeros(()),
                    assignment_agreement=(indices==reference_indices).float().mean())
