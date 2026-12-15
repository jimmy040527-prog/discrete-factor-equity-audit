"""Per-cutoff raw-window rescaling and purged fit/inner/outer splits."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from training.train_decision import ResearchData


def purged_masks(meta,outer_year,fit_start='2016-01-01'):
    decision=pd.to_datetime(meta.decision_date);exit_date=pd.to_datetime(meta.exit_date)
    inner=pd.Timestamp(outer_year-1,1,1);outer=pd.Timestamp(outer_year,1,1);end=pd.Timestamp(outer_year+1,1,1)
    fit=(decision>=pd.Timestamp(fit_start))&(decision<inner)&(exit_date<inner)
    valid=(decision>=inner)&(decision<outer)&(exit_date<outer)
    test=(decision>=outer)&(decision<end)&(exit_date<end)
    return {name:mask.to_numpy() for name,mask in [('train',fit),('valid',valid),('outer',test)]}


def train_scaler(raw,fit_mask):
    if not fit_mask.any():raise ValueError('Empty fit window')
    selected=raw[fit_mask].astype(np.float64)
    mean=selected.mean(axis=(0,1));std=selected.std(axis=(0,1));std=np.where(std<1e-8,1.,std)
    return mean,std


class RollingSource:
    def __init__(self,path):
        self.path=Path(path);self.a=np.load(self.path/'windows.npz');self.meta=pd.read_csv(self.path/'metadata.csv')
        self.raw=self.a['X_raw'];self.y=self.a['y'];self.features=self.a['features'].tolist()
        raw=pd.read_csv(self.path/'daily_return_panel.csv',parse_dates=['date'])
        self.panel=raw.pivot(index='date',columns='permno',values='ret').sort_index()
        self.quotes=raw.pivot(index='date',columns='permno',values='quote_observed').sort_index()
        self.events=json.loads((self.path/'event_ledger.json').read_text())['events']


class RollingData(ResearchData):
    def __init__(self,source,outer_year,fit_start='2016-01-01'):
        self.path=source.path;self.panel=source.panel;self.quotes=source.quotes;self.events=source.events;self.exclusions=[]
        masks=purged_masks(source.meta,outer_year,fit_start);mean,std=train_scaler(source.raw,masks['train'])
        keep=np.logical_or.reduce(list(masks.values()));self.meta=source.meta.loc[keep].copy().reset_index(drop=True)
        roles=np.full(len(source.meta),'purged',dtype=object)
        for role,mask in masks.items():roles[mask]=role
        self.meta['split']=roles[keep]
        self.a=dict(X=((source.raw[keep].astype(np.float64)-mean)/std).astype(np.float32),y=source.y[keep],mean=mean,std=std,features=source.features)
        if not np.isfinite(self.a['X']).all():raise ValueError('Nonfinite fold features')
        self.cache={role:self.prepare(role) for role in ['train','valid','outer']}
        if not self.cache['train'] or len(self.cache['valid'])!=1 or len(self.cache['outer'])!=1:
            raise ValueError('Need nonempty fit episodes and one event-safe inner/outer episode')
        self.outer_year=outer_year
        self.audit={role:dict(samples=int(self.meta.split.eq(role).sum()),first_decision=self.meta.loc[self.meta.split.eq(role),'decision_date'].min(),
                    last_exit=self.meta.loc[self.meta.split.eq(role),'exit_date'].max(),decisions=sum(len(ep) for ep in self.cache[role]),episodes=len(self.cache[role])) for role in self.cache}
