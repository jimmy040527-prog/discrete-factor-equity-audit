"""End-to-end decision training and event-safe validation. Holdout is never scored."""
from pathlib import Path
import argparse,copy,hashlib,json,sys
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.anchored_vq import load_day4
from portfolio.optimizer import CostAwarePortfolio
from portfolio.ledger import drift,execute
from portfolio.risk import risk_root,require_event_safe


def daily_metrics(nav):
    values=np.asarray(nav,dtype=float)
    if len(values)<2 or not np.isfinite(values).all() or (values<=0).any():raise ValueError('Invalid NAV')
    ret=values[1:]/values[:-1]-1;std=ret.std(ddof=1)
    return dict(net_return=float(values[-1]/values[0]-1),annualized_return=float((values[-1]/values[0])**(252/len(ret))-1),
                daily_sharpe_rf_zero=float(ret.mean()/std*np.sqrt(252)) if std>0 else None,
                max_drawdown=float((values/np.maximum.accumulate(values)-1).min()),trading_observations=len(ret))


class ResearchData:
    def __init__(self,path):
        self.path=Path(path);self.a=np.load(self.path/'windows.npz');self.meta=pd.read_csv(self.path/'metadata.csv')
        raw=pd.read_csv(self.path/'daily_return_panel.csv',parse_dates=['date'])
        self.panel=raw.pivot(index='date',columns='permno',values='ret').sort_index()
        self.quotes=raw.pivot(index='date',columns='permno',values='quote_observed').sort_index()
        self.events=json.loads((self.path/'event_ledger.json').read_text())['events'];self.exclusions=[]
        self.cache={s:self.prepare(s) for s in ['train','valid']}
        if not self.cache['train'] or not self.cache['valid']:raise ValueError('Empty development split')

    def prepare(self,split):
        episodes=[];current=[]
        for date,g in self.meta.loc[self.meta.split.eq(split)].groupby('decision_date',sort=True):
            g=g.sort_values('permno');ids=g.permno.tolist();entry=g.entry_date.iloc[0];exit=g.exit_date.iloc[0]
            observed=self.quotes.loc[pd.Timestamp(date)].fillna(False).astype(bool)
            eligible=sorted(observed.index[observed].tolist())
            reason=None
            if ids!=eligible:reason='Supervised windows do not cover all decision-date observed securities'
            try:require_event_safe(self.events,date,exit)
            except ValueError:reason='Unvalued terminal entitlement inside holding window'
            if reason:
                self.exclusions.append(dict(split=split,decision_date=date,reason=reason))
                if current:episodes.append(current);current=[]
                continue
            if current and (current[-1]['exit']!=entry or current[-1]['ids']!=ids):
                episodes.append(current);current=[]
            p=self.panel[ids];forward=p.loc[(p.index>pd.Timestamp(entry))&(p.index<=pd.Timestamp(exit))]
            if len(forward)!=5 or not np.isfinite(forward.to_numpy()).all():raise ValueError('Incomplete holding returns')
            y=torch.tensor(self.a['y'][g.index.to_numpy()].reshape(-1),dtype=torch.double)
            np.testing.assert_allclose((1+forward.to_numpy()).prod(0)-1,y.numpy(),atol=2e-7)
            current.append(dict(date=date,entry=entry,exit=exit,ids=ids,x=torch.from_numpy(self.a['X'][g.index.to_numpy()]),
                                y=y,root=risk_root(p,date),forward=torch.tensor(forward.to_numpy(),dtype=torch.double)))
        if current:episodes.append(current)
        # Every episode is independently capitalized; no hidden bridge across an excluded event.
        for ep in episodes:require_event_safe(self.events,ep[0]['date'],ep[-1]['exit'])
        return episodes

    def returns_after(self,ids,start,end):
        p=self.panel.loc[(self.panel.index>pd.Timestamp(start))&(self.panel.index<=pd.Timestamp(end)),ids]
        return torch.tensor(p.to_numpy(),dtype=torch.double),p.index


def run_episode(model,ep,data,cfg,optimizer=None,anchor_weight=.01,solver_cost=None,actual_cost=None,allocation='model',record=False):
    b,s=actual_cost if actual_cost is not None else (cfg['buy_cost'],cfg['sell_cost'])
    sb,ss=solver_cost if solver_cost is not None else (b,s)
    layer=CostAwarePortfolio(len(ep[0]['ids']),cfg['max_weight'],cfg['risk_aversion'],sb,ss)
    last=torch.zeros(len(ep[0]['ids']),dtype=torch.double);last_entry=None;nav=1.;curve=[];trades=[];weights=[];losses=[];kls=[];agreements=[];total_fee=0.
    for i,item in enumerate(ep):
        if last_entry is None:prior=last;execution_prior=last
        else:
            known,_=data.returns_after(item['ids'],last_entry,item['date']);prior,_=drift(last,known)
            realized,days=data.returns_after(item['ids'],last_entry,item['entry'])
            execution_prior,_=drift(last,realized)
            daily_w=last
            for daily,date in zip(realized,days):
                daily_w,factor=drift(daily_w,daily[None,:]);nav*=float(factor)
                curve.append(dict(date=str(date.date()),nav=nav))
        with torch.set_grad_enabled(optimizer is not None):
            r=model(item['x']);mu=r['prediction'].flatten()
            if allocation=='equal_weight':w=torch.full_like(prior,1/len(prior))
            elif allocation=='minimum_variance':w=layer(torch.zeros_like(mu),item['root'],prior)
            else:w=layer(mu,item['root'],prior)
            trade=execute(execution_prior,w,b,s)
            net=trade['nav_factor']*(1+w@item['y'])
            if i==len(ep)-1:net=net*(1-s)  # Fully invested final sale; no extra purchase.
            loss=-torch.log(net)+anchor_weight*r['anchor_kl']
            if not torch.isfinite(loss):raise ValueError('Nonfinite decision loss')
            if optimizer is not None:
                optimizer.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
                optimizer.step()
        amount=nav*float(trade['cost'].detach());total_fee+=amount;nav*=float(trade['nav_factor'].detach())
        row=dict(date=item['entry'],nav=nav)
        if curve and curve[-1]['date']==item['entry']:curve[-1]=row
        else:curve.append(row)
        trades.append(dict(decision_date=item['date'],entry_date=item['entry'],fee_fraction=float(trade['cost'].detach()),fee_amount=amount,
                           buy_notional=float(trade['buy_notional'].detach()),sell_notional=float(trade['sell_notional'].detach())))
        if record:
            for permno,weight,pred,code in zip(item['ids'],w.detach().tolist(),mu.detach().tolist(),r['indices'].tolist()):
                weights.append(dict(decision_date=item['date'],permno=permno,weight=weight,prediction=pred,code=code))
        losses.append(float(loss.detach()));kls.append(float(r['anchor_kl'].detach()));agreements.append(float(r['assignment_agreement']))
        last=w.detach();last_entry=item['entry']
    realized,days=data.returns_after(ep[-1]['ids'],last_entry,ep[-1]['exit']);daily_w=last
    for daily,date in zip(realized,days):
        daily_w,factor=drift(daily_w,daily[None,:]);nav*=float(factor);curve.append(dict(date=str(date.date()),nav=nav))
    terminal=execute(daily_w,torch.zeros_like(last),b,s);amount=nav*float(terminal['cost']);total_fee+=amount;nav*=float(terminal['nav_factor']);curve[-1]['nav']=nav
    trades.append(dict(decision_date='final_liquidation',entry_date=ep[-1]['exit'],fee_fraction=float(terminal['cost']),fee_amount=amount,buy_notional=0.,sell_notional=float(terminal['sell_notional'])))
    metrics=daily_metrics([1.]+[r['nav'] for r in curve])
    metrics.update(mean_loss=float(np.mean(losses)),mean_anchor_kl=float(np.mean(kls)),assignment_agreement=float(np.mean(agreements)),
                   total_fee_per_initial_nav=total_fee,one_way_traded_notional=float(sum((r['buy_notional']+r['sell_notional'])/2 for r in trades)))
    return metrics,curve,trades,weights


def validation(model,data,cfg,**kwargs):
    # Validation currently has a single event-safe 2022–2024 episode. Never stitch across gaps.
    if len(data.cache['valid'])!=1:raise ValueError('Validation episodes need separate reporting, not artificial stitching')
    model.eval();return run_episode(model,data.cache['valid'][0],data,cfg,**kwargs)


def freeze_assert(model,before):
    for name,value in before.items():
        if name.startswith('reference.') or name=='online.vq.codebook.weight':
            if not torch.equal(value,model.state_dict()[name]):raise AssertionError('Frozen weights changed')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,default=ROOT/'configs/day6.json');args=parser.parse_args()
    cfg=json.loads(args.config.read_text());out=ROOT/cfg['output_dir'];out.mkdir(parents=True,exist_ok=True)
    sources=[ROOT/cfg['data_dir']/n for n in ['windows.npz','metadata.csv','daily_return_panel.csv','event_ledger.json']]+[ROOT/cfg['checkpoint']]
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    if (out/'config.json').exists():
        if json.loads((out/'config.json').read_text())!=cfg or json.loads((out/'input_hashes.json').read_text())!=hashes:raise ValueError('Changed inputs; choose new output_dir')
    else:
        (out/'config.json').write_text(json.dumps(cfg,indent=2));(out/'input_hashes.json').write_text(json.dumps(hashes,indent=2))
    torch.set_num_threads(2);data=ResearchData(ROOT/cfg['data_dir'])
    pd.DataFrame(data.exclusions).to_csv(out/'excluded_portfolio_dates.csv',index=False)
    episodes=[dict(split=s,episode=i,start=ep[0]['date'],last_exit=ep[-1]['exit'],decisions=len(ep),securities=len(ep[0]['ids'])) for s,eps in data.cache.items() for i,ep in enumerate(eps)]
    (out/'episodes.json').write_text(json.dumps(episodes,indent=2));rows=[]
    model,saved=load_day4(ROOT/cfg['checkpoint']);meta=saved['pretrained_metadata']
    if meta['features']!=data.a['features'].tolist():raise ValueError('Feature mismatch')
    np.testing.assert_allclose(meta['mean'],data.a['mean']);np.testing.assert_allclose(meta['std'],data.a['std'])
    for baseline,allocation in [('supervised_vq','model'),('equal_weight','equal_weight'),('minimum_variance','minimum_variance')]:
        metrics,curve,trades,weights=validation(model,data,cfg,allocation=allocation,record=True)
        dest=out/baseline;dest.mkdir(exist_ok=True)
        for name,values in [('daily_nav',curve),('trades',trades),('weights',weights)]:pd.DataFrame(values).to_csv(dest/f'{name}.csv',index=False)
        rows.append(dict(variant=baseline,**metrics));print(baseline,json.dumps(metrics),flush=True)
    for variant in cfg['variants']:
        dest=out/variant;dest.mkdir(exist_ok=True)
        if not (dest/'summary.json').exists():
            torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']);model,saved=load_day4(ROOT/cfg['checkpoint']);before=copy.deepcopy(model.state_dict())
            opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['learning_rate'],weight_decay=0)
            anchor=0. if variant=='no_anchor' else cfg['anchor_weight'];solver_cost=(0.,0.) if variant=='no_cost' else None
            train_cfg={**cfg,'buy_cost':0.,'sell_cost':0.} if variant=='no_cost' else cfg
            history=[];best=-float('inf');best_state=None;stale=0;best_epoch=0
            for epoch in range(1,cfg['epochs']+1):
                model.train();tm=[]
                for ep in data.cache['train']:
                    met,*_=run_episode(model,ep,data,train_cfg,optimizer=opt,anchor_weight=anchor,solver_cost=solver_cost);tm.append(met['mean_loss'])
                vm,*_=validation(model,data,cfg,anchor_weight=anchor,solver_cost=solver_cost)
                record=dict(epoch=epoch,train_mean_episode_loss=float(np.mean(tm)),**vm);history.append(record)
                print(variant,json.dumps(record),flush=True)
                if vm['net_return']>best:best=vm['net_return'];best_state=copy.deepcopy(model.state_dict());best_epoch=epoch;stale=0
                else:stale+=1
                if stale>=cfg['patience']:break
            model.load_state_dict(best_state);freeze_assert(model,before)
            vm,curve,trades,weights=validation(model,data,cfg,anchor_weight=anchor,solver_cost=solver_cost,record=True)
            torch.save({**saved,'state_dict':best_state,'best_epoch':best_epoch,'variant':variant,'selection':'validation net return; no holdout'},dest/'best_decision.pt')
            pd.DataFrame(history).to_csv(dest/'history.csv',index=False)
            for name,values in [('daily_nav',curve),('trades',trades),('weights',weights)]:pd.DataFrame(values).to_csv(dest/f'{name}.csv',index=False)
            (dest/'summary.json').write_text(json.dumps(dict(best_epoch=best_epoch,reference_and_codebook_unchanged=True,**vm),indent=2))
        summary=json.loads((dest/'summary.json').read_text());rows.append(dict(variant=variant,**summary))
    full,_=load_day4(out/'full/best_decision.pt');sensitivity=[]
    for bps in cfg['sensitivity_bps']:
        metrics,*_=validation(full,data,cfg,solver_cost=(bps/10000,bps/10000),actual_cost=(bps/10000,bps/10000))
        sensitivity.append(dict(bps_per_side=bps,**metrics))
    pd.DataFrame(rows).to_csv(out/'comparison.csv',index=False);pd.DataFrame(sensitivity).to_csv(out/'cost_sensitivity.csv',index=False)
    summary=dict(status='development_complete',evaluation_scored=False,full_history_portfolio_ready=False,
                 selection='3 epoch exploratory development; select by 2022–2024 validation net return',
                 training_episode_count=len(data.cache['train']),training_decisions=sum(map(len,data.cache['train'])),
                 validation_decisions=sum(map(len,data.cache['valid'])),seed=cfg['seed'],
                 limits=['Event-conditioned training episodes independently start in cash and liquidate; not full-history performance',
                         'No-cost ablation trains without fees but is evaluated with real 5bps fees; allocation solver also ignores fees',
                         'Daily Sharpe uses zero risk-free rate; dividends reinvested total-return asset proxy',
                         'Single seed and short development budget; no statistical significance or investment-performance claim',
                         'All variants share Day4 pretrained checkpoint; this is incremental adaptation, not from-scratch architecture comparison',
                         '2025–2026 holdout remains unscored because final-rights accounting is unresolved'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
