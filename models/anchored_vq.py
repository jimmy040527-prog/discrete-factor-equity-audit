"""Frozen reference and codebook; learn the online encoder/head with assignment KL."""
import copy
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from models.gru_vq import GRUVQPredictor


def log_assignments(z, codes, temperature):
    if temperature <= 0:
        raise ValueError('Temperature must be positive')
    distances=(z.square().sum(-1,keepdim=True)+codes.square().sum(-1)[None,:]-2*z@codes.T).clamp_min(0)
    return F.log_softmax(-distances/temperature,dim=-1)


class AnchoredVQPredictor(nn.Module):
    def __init__(self, pretrained, temperature=0.1):
        super().__init__()
        self.online=copy.deepcopy(pretrained)
        self.reference=copy.deepcopy(pretrained)
        self.temperature=temperature
        self.reference.requires_grad_(False)
        self.reference.eval()
        self.online.vq.codebook.weight.requires_grad_(False)

    def train(self,mode=True):
        super().train(mode)
        self.reference.eval()
        return self

    def forward(self,x):
        z=self.online.encoder(x)
        result=self.online.vq(z)
        result['prediction']=self.online.head(result['quantized'])
        online_log=log_assignments(z,self.online.vq.codebook.weight,self.temperature)
        with torch.no_grad():
            reference_z=self.reference.encoder(x)
            reference_log=log_assignments(reference_z,self.reference.vq.codebook.weight,self.temperature)
            reference_codes=self.reference.vq(reference_z)['indices']
        # KL(reference || online) on identical inputs, not KL across different dates.
        kl=(reference_log.exp()*(reference_log-online_log)).sum(-1).mean().clamp_min(0)
        result.update(anchor_kl=kl,reference_indices=reference_codes,
                      assignment_agreement=(reference_codes==result['indices']).float().mean(),
                      online_log_assignments=online_log)
        return result


def load_day3(path,temperature=0.1):
    saved=torch.load(Path(path),map_location='cpu',weights_only=True)
    model=GRUVQPredictor(saved['n_features'],saved['hidden_dim'],saved['num_codes'],saved['commitment_weight'])
    model.load_state_dict(saved['state_dict'])
    return AnchoredVQPredictor(model,temperature),saved


def load_day4(path):
    saved=torch.load(Path(path),map_location='cpu',weights_only=True)
    meta=saved['pretrained_metadata']
    base=GRUVQPredictor(meta['n_features'],meta['hidden_dim'],meta['num_codes'],meta['commitment_weight'])
    model=AnchoredVQPredictor(base,saved['temperature'])
    model.load_state_dict(saved['state_dict'])
    return model,saved
