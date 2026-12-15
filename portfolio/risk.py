"""Risk inputs use observations at or before the decision close only."""
import numpy as np
import torch

def risk_root(panel,decision_date,lookback=60,horizon=5,shrinkage=.2,ridge=1e-6):
    past=panel.loc[:decision_date].tail(lookback).to_numpy(dtype=float)
    if len(past)!=lookback or not np.isfinite(past).all():raise ValueError('Insufficient causal risk history')
    cov=np.cov(past,rowvar=False);cov=(1-shrinkage)*cov+shrinkage*np.diag(np.diag(cov))
    cov=horizon*(cov+ridge*np.eye(cov.shape[0]))
    return torch.from_numpy(np.linalg.cholesky(cov).T)

def require_event_safe(events,start,end):
    for event in events:
        if event['status']=='terminal_valuation_unresolved' and str(start)[:10]<=event['effective_date']<=str(end)[:10]:
            raise ValueError('Unvalued terminal entitlement blocks portfolio ledger')
