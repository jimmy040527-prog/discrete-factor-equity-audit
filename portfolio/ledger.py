"""Exact self-financing proportional fees; cash earns zero in this research proxy."""
import torch

def execute(prior,target,buy_cost=.0005,sell_cost=.0005):
    if not 0<=buy_cost<1 or not 0<=sell_cost<1:raise ValueError('Invalid fee')
    for weights in (prior,target):
        if not torch.isfinite(weights).all() or weights.min() < -1e-8 or weights.sum()>1+1e-7:
            raise ValueError(f'Invalid stock weights: min={weights.min().item()}, sum={weights.sum().item()}, finite={torch.isfinite(weights).all().item()}')
    # Solve t + fees(t*target - prior) = 1. Determine active sets without autograd,
    # then differentiate their exact analytical solution (not bisection branches).
    with torch.no_grad():
        lo=0.;hi=1.
        for _ in range(70):
            t=(lo+hi)/2;d=t*target-prior
            if t+buy_cost*d.clamp_min(0).sum()+sell_cost*(-d).clamp_min(0).sum()>1:hi=t
            else:lo=t
        buy=t*target>prior;sell=t*target<prior
    t=(1+buy_cost*prior[buy].sum()-sell_cost*prior[sell].sum())/(1+buy_cost*target[buy].sum()-sell_cost*target[sell].sum())
    delta=t*target-prior
    buys=delta.clamp_min(0).sum();sells=(-delta).clamp_min(0).sum()
    return {'nav_factor':t,'buy_notional':buys,'sell_notional':sells,
            'cost':buy_cost*buys+sell_cost*sells,'one_way_turnover':(buys+sells)/2}

def drift(weights,daily_returns):
    held=weights>0
    if not torch.isfinite(daily_returns[:,held]).all() or (daily_returns[:,held]<-1).any():
        raise ValueError('Missing/invalid return on held asset')
    growth=torch.ones_like(weights)
    growth[held]=(1+daily_returns[:,held]).prod(0)
    factor=1-weights.sum()+(weights*growth).sum()
    if factor<=0:raise ValueError('Nonpositive NAV')
    return weights*growth/factor,factor
