"""Keep the pretrained GRU forecast; start the discrete correction at exactly zero."""
import copy
import torch
from torch import nn
from models.gru import GRUPredictor


class ResidualVQGRU(nn.Module):
    def __init__(self, pretrained, centers, latent_mean, latent_std, use_residual=True):
        super().__init__()
        self.base=copy.deepcopy(pretrained)
        self.reference=copy.deepcopy(pretrained.encoder).requires_grad_(False)
        self.reference.eval()
        self.use_residual=use_residual
        self.register_buffer('centers',centers.clone().float())
        self.register_buffer('latent_mean',latent_mean.clone().float())
        self.register_buffer('latent_std',latent_std.clone().float())
        if (self.latent_std<=0).any():raise ValueError('Nonpositive latent scale')
        self.correction=nn.Linear(centers.shape[1],1,bias=False)
        nn.init.zeros_(self.correction.weight)
        self.correction.requires_grad_(use_residual)

    def train(self,mode=True):
        super().train(mode);self.reference.eval();return self

    def assign(self,z):
        normalized=(z-self.latent_mean)/self.latent_std
        distances=(normalized[:,None,:]-self.centers[None,:,:]).square().sum(-1)
        indices=distances.argmin(-1)
        selected=self.centers[indices]
        quantized=normalized+(selected-normalized).detach()
        return quantized,indices

    def forward(self,x):
        z=self.base.encoder(x);continuous=self.base.head(z)
        quantized,indices=self.assign(z)
        correction=self.correction(quantized) if self.use_residual else torch.zeros_like(continuous)
        with torch.no_grad():_,reference_indices=self.assign(self.reference(x))
        return dict(prediction=continuous+correction,continuous_prediction=continuous,correction=correction,
                    indices=indices,reference_indices=reference_indices,anchor_kl=z.new_zeros(()),
                    assignment_agreement=(indices==reference_indices).float().mean())


def load_pretrained_gru(path):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    model=GRUPredictor(saved['n_features'],saved['hidden_dim'])
    model.load_state_dict(saved['state_dict'])
    return model,saved


def load_residual_checkpoint(path):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    meta=saved['pretrained'];base=GRUPredictor(meta['n_features'],meta['hidden_dim'])
    base.load_state_dict(meta['state_dict']);state=saved['state_dict']
    model=ResidualVQGRU(base,state['centers'],state['latent_mean'],state['latent_std'],saved['use_residual'])
    model.load_state_dict(state)
    return model,saved
