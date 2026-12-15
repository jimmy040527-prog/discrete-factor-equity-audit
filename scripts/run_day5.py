"""Training-period portfolio plumbing check, NOT a performance backtest or Day6 fit."""
from pathlib import Path
import sys,json,copy,hashlib
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.anchored_vq import load_day4
from portfolio.optimizer import CostAwarePortfolio
from portfolio.ledger import execute,drift
from portfolio.risk import risk_root,require_event_safe

def main():
    cfg=json.loads((ROOT/'configs/day5.json').read_text());out=ROOT/cfg['output_dir']
    if out.exists():raise FileExistsError('Choose fresh output directory')
    torch.manual_seed(cfg['seed']);torch.set_num_threads(2)
    data=ROOT/cfg['data_dir'];a=np.load(data/'windows.npz');meta=pd.read_csv(data/'metadata.csv')
    panel=pd.read_csv(data/'daily_return_panel.csv',parse_dates=['date']).pivot(index='date',columns='permno',values='ret').sort_index()
    quotes=pd.read_csv(data/'daily_return_panel.csv',parse_dates=['date']).pivot(index='date',columns='permno',values='quote_observed')
    dates=sorted(meta.loc[meta.split.eq('train'),'decision_date'].unique())[:cfg['training_dates']]
    groups=[meta.loc[meta.decision_date.eq(d)].sort_values('permno') for d in dates]
    ids=groups[0].permno.tolist();panel=panel[ids]
    for group in groups:
        if not group.split.eq('train').all() or group.permno.tolist()!=ids:raise ValueError('Smoke universe/split changed')
        known=quotes.loc[pd.Timestamp(group.decision_date.iloc[0])]
        eligible=known.index[known.astype(bool)].tolist()
        if sorted(eligible)!=ids:raise ValueError('Future label availability must not define eligible universe')
    events=json.loads((data/'event_ledger.json').read_text())['events']
    require_event_safe(events,dates[0],groups[-1].exit_date.iloc[0])
    model,saved=load_day4(ROOT/cfg['checkpoint']);model.eval()
    pre=saved['pretrained_metadata']
    if pre['features']!=a['features'].tolist():raise ValueError('Features differ')
    np.testing.assert_allclose(pre['mean'],a['mean']);np.testing.assert_allclose(pre['std'],a['std'])
    optimizer=CostAwarePortfolio(len(ids),cfg['max_weight'],cfg['risk_aversion'],cfg['buy_cost'],cfg['sell_cost'])
    zero=torch.zeros(len(ids),dtype=torch.double);last_w=zero;last_entry=None;nav=1.;rows=[];first=None
    def returns_after(start,end):return torch.tensor(panel.loc[(panel.index>pd.Timestamp(start))&(panel.index<=pd.Timestamp(end))].to_numpy(),dtype=torch.double)
    # Walk a fixed Day4 model through 12 TRAINING dates; no model selection on these returns.
    for group in groups:
        d=group.decision_date.iloc[0];entry=group.entry_date.iloc[0];exit=group.exit_date.iloc[0]
        x=torch.from_numpy(a['X'][group.index.to_numpy()]);root=risk_root(panel,d,cfg['risk_lookback'])
        if last_entry is None:decision_prior=zero;execution_prior=zero;bridge=torch.tensor(1.)
        else:
            decision_prior,_=drift(last_w,returns_after(last_entry,d))
            execution_prior,bridge=drift(last_w,returns_after(last_entry,entry))
        with torch.no_grad():mu=model(x)['prediction'].flatten()
        w=optimizer(mu,root,decision_prior).detach()
        trade=execute(execution_prior,w,cfg['buy_cost'],cfg['sell_cost'])
        before=nav*float(bridge);nav=before*float(trade['nav_factor'])
        forward=returns_after(entry,exit);_,hold=drift(w,forward)
        y=torch.tensor(a['y'][group.index.to_numpy()].reshape(-1),dtype=torch.double)
        np.testing.assert_allclose((1+forward.numpy()).prod(0)-1,y.numpy(),atol=2e-7)
        rows.append(dict(decision_date=d,entry_date=entry,exit_date=exit,nav_before_trade=before,nav_after_trade=nav,
                         fee_fraction=float(trade['cost']),buy_notional=float(trade['buy_notional']),sell_notional=float(trade['sell_notional']),
                         hypothetical_holding_factor=float(hold),max_weight=float(w.max()),weight_sum=float(w.sum())))
        if first is None:first=(x,root,y,zero)
        last_w=w;last_entry=entry
    final_prior,growth=drift(last_w,returns_after(last_entry,groups[-1].exit_date.iloc[0]))
    terminal=execute(final_prior,zero,cfg['buy_cost'],cfg['sell_cost']);nav*=float(growth*terminal['nav_factor'])
    # One actual decision-loss update verifies end-to-end differentiation. Not a fitted strategy.
    model.train();before=copy.deepcopy(model.state_dict());opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['learning_rate'],weight_decay=0)
    x,root,y,prior=first;r=model(x);mu=r['prediction'].flatten();mu.retain_grad();w=optimizer(mu,root,prior)
    trade=execute(prior,w,cfg['buy_cost'],cfg['sell_cost']);net_factor=trade['nav_factor']*(1+w@y)
    loss=-torch.log(net_factor)+cfg['anchor_weight']*r['anchor_kl'];opt.zero_grad();loss.backward()
    norms={name:float(torch.sqrt(sum((p.grad.square().sum() for p in module.parameters() if p.grad is not None),torch.tensor(0.)))) for name,module in [('encoder',model.online.encoder),('head',model.online.head)]}
    if not all(np.isfinite(v) and v>0 for v in norms.values()):raise ValueError('Decision gradients absent')
    if not torch.isfinite(mu.grad).all():raise ValueError('Nonfinite optimizer gradient')
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True);opt.step()
    frozen=[k for k in before if k.startswith('reference.') or k=='online.vq.codebook.weight']
    assert all(torch.equal(before[k],model.state_dict()[k]) for k in frozen)
    summary={'status':'passed','scope':'12-date TRAINING-only plumbing check, not a strategy performance result',
             'training_dates':len(groups),'securities':len(ids),'first_date':dates[0],'last_exit':groups[-1].exit_date.iloc[0],
             'decision_inputs':'features, covariance and drifted holdings known at decision close; execution drift excluded',
             'fee_model':'5bps each side; actual post-fee self-financing notionals; final sale charged',
             'final_nav_diagnostic_only':nav,'final_liquidation_fee_fraction':float(terminal['cost']),
             'decision_loss':float(loss.detach()),'gradient_norms':norms,'reference_and_codebook_unchanged':True,
             'evaluation_scored':False,'full_history_portfolio_ready':False,
             'limits':['Unvalued Celgene/WBA terminal events still block full-history ledger',
                       'Total-return asset proxy with reinvested distributions, zero cash yield and no taxes',
                       'Execution costs are assumed, not calibrated; full decision-focused training is Day6']}
    out.mkdir(parents=True);pd.DataFrame(rows).to_csv(out/'training_ledger.csv',index=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'config.json').write_text(json.dumps(cfg,indent=2))
    (out/'input_hashes.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [data/'windows.npz',data/'metadata.csv',data/'daily_return_panel.csv',data/'event_ledger.json',ROOT/cfg['checkpoint']]},indent=2))
    torch.save({'state_dict':model.state_dict(),'purpose':'one-step gradient smoke only'},out/'gradient_smoke.pt')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
