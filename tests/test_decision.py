import numpy as np
import pandas as pd
import torch
from torch import nn
from training.train_decision import daily_metrics,run_episode,freeze_assert

class SmallModel(nn.Module):
    def __init__(self):
        super().__init__();self.scores=nn.Parameter(torch.tensor([.002,.001],dtype=torch.float))
    def forward(self,x):
        return dict(prediction=self.scores[:,None],anchor_kl=self.scores.square().mean(),assignment_agreement=torch.tensor(1.),indices=torch.tensor([0,1]))

class SmallData:
    def __init__(self):
        self.days=pd.date_range('2020-01-01',periods=12,freq='B')
        self.returns=np.array([[.01,-.004],[-.005,.007]]*6)
    def returns_after(self,ids,start,end):
        mask=(self.days>pd.Timestamp(start))&(self.days<=pd.Timestamp(end))
        return torch.tensor(self.returns[mask],dtype=torch.double),self.days[mask]

def setup_episode():
    data=SmallData();ep=[]
    for i in [0,5]:
        entry=str(data.days[i+1].date());exit=str(data.days[i+6].date());future,_=data.returns_after([1,2],entry,exit)
        ep.append(dict(date=str(data.days[i].date()),entry=entry,exit=exit,ids=[1,2],x=torch.zeros(2,20,8),root=torch.eye(2,dtype=torch.double)*.1,y=(1+future).prod(0)-1))
    return data,ep

def test_full_ledger_independent_reconciliation():
    data,ep=setup_episode();cfg=dict(max_weight=.8,risk_aversion=10.,buy_cost=.001,sell_cost=.002)
    result,curve,trades,weights=run_episode(SmallModel(),ep,data,cfg,record=True)
    # Rebuild with numpy currency holdings and independent scalar fee root.
    holdings=np.zeros(2);cash=1.;last=ep[0]['entry'];expected=[]
    allocations={d:np.array([r['weight'] for r in weights if r['decision_date']==d]) for d in [r['date'] for r in ep]}
    trade_dates={r['entry']:r for r in ep}
    for date in data.days[(data.days>=pd.Timestamp(ep[0]['entry']))&(data.days<=pd.Timestamp(ep[-1]['exit']))]:
        day=str(date.date())
        if day!=last:holdings*=1+data.returns[data.days.get_loc(date)]
        if day in trade_dates:
            target=allocations[trade_dates[day]['date']];before=cash+holdings.sum();low=0.;high=before
            for _ in range(80):
                post=(low+high)/2;delta=post*target-holdings
                residual=post+.001*np.maximum(delta,0).sum()+.002*np.maximum(-delta,0).sum()-before
                if residual>0:high=post
                else:low=post
            holdings=post*target;cash=0.
        nav=cash+holdings.sum()
        if day==ep[-1]['exit']:nav-=.002*holdings.sum()
        expected.append(nav)
    np.testing.assert_allclose([r['nav'] for r in curve],expected,atol=1e-10)
    assert len(curve)==11 and len(trades)==3
    assert abs(result['net_return']-(expected[-1]-1))<1e-10
    assert abs(sum(r['fee_amount'] for r in trades)-result['total_fee_per_initial_nav'])<1e-12

def test_end_to_end_training_updates_scores():
    data,ep=setup_episode();model=SmallModel();before=model.scores.detach().clone()
    opt=torch.optim.Adam(model.parameters(),lr=.0001)
    result,*_=run_episode(model,ep,data,dict(max_weight=.8,risk_aversion=10.,buy_cost=.001,sell_cost=.002),optimizer=opt)
    assert not torch.equal(before,model.scores)
    assert np.isfinite(result['mean_loss'])

def test_metrics_include_initial_wealth_and_drawdown():
    m=daily_metrics([1.,1.1,.99]);assert abs(m['net_return']+.01)<1e-12
    assert abs(m['max_drawdown']+.1)<1e-12
    assert m['trading_observations']==2
