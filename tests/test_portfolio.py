import numpy as np
import pandas as pd
import pytest
import torch
from portfolio.optimizer import CostAwarePortfolio
from portfolio.ledger import execute,drift
from portfolio.risk import risk_root,require_event_safe
D=torch.double

def test_qp_solution_and_derivative():
    layer=CostAwarePortfolio(3,max_weight=.8,risk_aversion=1,buy_cost=0,sell_cost=0)
    mu=torch.tensor([.1,.2,.15],dtype=D,requires_grad=True);root=torch.eye(3,dtype=D);prior=torch.zeros(3,dtype=D)
    w=layer(mu,root,prior);expected=mu.detach()+(1-mu.detach().sum())/3
    torch.testing.assert_close(w,expected,atol=2e-6,rtol=0)
    w[0].backward();torch.testing.assert_close(mu.grad,torch.tensor([2/3,-1/3,-1/3],dtype=D),atol=2e-4,rtol=0)
    eps=1e-4;plus=mu.detach().clone();minus=plus.clone();plus[0]+=eps;minus[0]-=eps
    fd=(layer(plus,root,prior)[0]-layer(minus,root,prior)[0])/(2*eps)
    assert abs(fd-mu.grad[0])<2e-4

def test_cost_discourages_turnover():
    mu=torch.tensor([.01,0.,0.],dtype=D);root=torch.eye(3,dtype=D)*.1;prior=torch.tensor([.2,.4,.4],dtype=D)
    free=CostAwarePortfolio(3,.8,1,0,0)(mu,root,prior)
    costly=CostAwarePortfolio(3,.8,1,.02,.02)(mu,root,prior)
    assert (costly-prior).abs().sum()<(free-prior).abs().sum()

def test_exact_fee_and_drift():
    w=torch.tensor([.4,.6],dtype=D);zero=torch.zeros(2,dtype=D)
    buy=execute(zero,w,.01,.02);assert abs(buy['nav_factor']-1/1.01)<1e-12
    sell=execute(w,zero,.01,.02);assert abs(sell['nav_factor']-.98)<1e-12
    p,g=drift(w,torch.tensor([[.1,0]],dtype=D));torch.testing.assert_close(p,torch.tensor([.44,.6],dtype=D)/1.04)
    t=execute(p,w,.01,.02);assert abs(t['nav_factor']+t['cost']-1)<1e-12
    assert abs(buy['nav_factor']*g*sell['nav_factor']-(1.04*.98/1.01))<1e-12

def test_fee_gradient():
    a=torch.tensor([.2,.7],dtype=D);q=torch.tensor(.6,dtype=D,requires_grad=True)
    def f(q):return execute(a,torch.stack([q,1-q]),.01,.02)['nav_factor']
    f(q).backward();fd=(f(q.detach()+1e-5)-f(q.detach()-1e-5))/2e-5
    assert abs(q.grad-fd)<1e-8

def test_missing_held_return_fails():
    r=torch.tensor([[0.,float('nan')]],dtype=D)
    drift(torch.tensor([1.,0.],dtype=D),r)
    with pytest.raises(ValueError):drift(torch.tensor([.5,.5],dtype=D),r)

def test_risk_and_decision_prior_causal():
    dates=pd.date_range('2020-01-01',periods=65);rng=np.random.default_rng(4)
    p=pd.DataFrame(rng.normal(0,.01,(65,3)),index=dates);decision=dates[59]
    r=risk_root(p,decision);p.loc[dates[60]:]=100
    torch.testing.assert_close(r,risk_root(p,decision))
    w=torch.tensor([.3,.3,.4],dtype=D)
    prior,_=drift(w,torch.tensor(p.loc[:decision].tail(4).to_numpy()))
    layer=CostAwarePortfolio(3,.8);mu=torch.tensor([.002,.001,0.],dtype=D)
    target=layer(mu,r,prior)
    p.loc[dates[60]:]=-0.5
    prior2,_=drift(w,torch.tensor(p.loc[:decision].tail(4).to_numpy()))
    torch.testing.assert_close(target,layer(mu,risk_root(p,decision),prior2))

def test_event_gate():
    e=[dict(status='terminal_valuation_unresolved',effective_date='2019-11-20')]
    require_event_safe(e,'2016-01-01','2016-12-31')
    with pytest.raises(ValueError):require_event_safe(e,'2016-01-01','2020-01-01')


def test_capped_solution_retains_double_precision_budget():
    layer=CostAwarePortfolio(49,.1,1,0,0)
    mu=torch.linspace(.3,-.1,49,dtype=D)
    w=layer(mu,torch.eye(49,dtype=D)*.1,torch.zeros(49,dtype=D))
    assert w.min()>=0
    assert abs(w.sum().item()-1)<1e-12
    assert w.max()<=.1
    execute(w,w,.0005,.0005)
