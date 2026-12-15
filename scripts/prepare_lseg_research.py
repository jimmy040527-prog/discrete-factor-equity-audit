"""Train-only scaling, date-purged labels, explicit unresolved event exclusions."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
FEATURES=['ret','price_return_adjusted','intraday','range','log_dollar_volume','volume_relative','momentum_5','volatility_20']


def features(g):
    f=pd.DataFrame(index=g.index)
    valid=(g[['open','high','low','close']]>0).all(axis=1)&(g.high>=g.low)
    f['ret']=g.ret
    # Provider-adjusted close handles more than splits (e.g. price-only spin-offs).
    f['price_return_adjusted']=g.adjusted_close.pct_change(fill_method=None)
    f['intraday']=(g.close/g.open-1).where(valid)
    f['range']=((g.high-g.low)/g.close).where(valid)
    f['log_dollar_volume']=np.log1p((g.close*g.volume).where(g.volume>=0))
    volume=g.cch_volume.where(g.cch_volume>=0)
    f['volume_relative']=volume/volume.rolling(20).mean().replace(0,np.nan)-1
    f['momentum_5']=(1+f.price_return_adjusted).rolling(5).apply(np.prod,raw=True)-1
    f['volatility_20']=g.ret.rolling(20).std()
    return f[FEATURES]


def assign_split(decision,exit_date,cfg):
    b1,b2=pd.Timestamp(cfg['train_end_exclusive']),pd.Timestamp(cfg['validation_end_exclusive'])
    if decision<b1:return 'train' if exit_date<b1 else 'purged'
    if decision<b2:return 'valid' if exit_date<b2 else 'purged'
    return 'evaluation'


def blocked_event(permno,decision,exit_date,events):
    return next((e for e in events if int(e['permno'])==int(permno)
                 and e['status']=='terminal_valuation_unresolved'
                 and decision<=pd.Timestamp(e['effective_date'])<=exit_date),None)


def fit_scaler(x,train):
    if not train.any():raise ValueError('No training samples')
    mean=x[train].mean(axis=(0,1));std=x[train].std(axis=(0,1))
    std=np.where(std<1e-8,1.,std)
    return mean,std


def build(cfg,root=ROOT):
    raw=root/cfg['raw_dir'];out=root/cfg['output_dir']
    if out.exists():raise FileExistsError('Use a new output_dir; existing dataset will not be overwritten')
    manifest=json.loads((raw/'manifest.json').read_text())
    if manifest['status']!='download_complete':raise ValueError('Finish/resume all 50 downloads first')
    universe=pd.read_csv(raw/'universe.csv',dtype={'instrument_permid':str,'quote_permid':str})
    calendar=pd.DatetimeIndex(pd.read_csv(raw/'calendar.csv',parse_dates=['date']).date)
    ledger=json.loads((root/cfg['events']).read_text());events=ledger['events']
    L,H,stride=cfg['lookback'],cfg['holding_sessions'],cfg['rebalance_stride']
    if stride!=H or L!=20:raise ValueError('Day3 protocol: 20-session history, consecutive 5-session holdings')
    first=int(calendar.searchsorted(pd.Timestamp(cfg['research_start'])))
    schedule=range(first,len(calendar)-H-1,stride)
    xs,ys,records,excluded,daily_panels,coverage=[],[],[],[],[],[]
    source_hashes={}
    for row in universe.itertuples():
        path=raw/str(row.permno)/'panel.csv'
        source_hashes[str(row.permno)]=hashlib.sha256(path.read_bytes()).hexdigest()
        stored=pd.read_csv(path,parse_dates=['date'])
        if stored.date.duplicated().any():raise ValueError('Duplicate dates')
        g=stored.set_index('date').reindex(calendar)
        extra=stored[~stored.date.isin(calendar)]
        if not extra.empty:raise ValueError('Quotes outside reference exchange calendar')
        feature=features(g);returns=g.ret
        coverage.append({'permno':int(row.permno),'ric':row.ric,'first':str(stored.date.min().date()),'last':str(stored.date.max().date()),'rows':len(stored)})
        daily_panels.append(pd.DataFrame({'date':calendar,'permno':int(row.permno),'ret':returns.to_numpy(),'quote_observed':g.close.notna().to_numpy()}))
        for t in schedule:
            if t<L-1 or not np.isfinite(g.close.iloc[t]):continue
            decision,entry,first_return,exit_date=calendar[t],calendar[t+1],calendar[t+2],calendar[t+H+1]
            event=blocked_event(row.permno,decision,exit_date,events)
            x=feature.iloc[t-L+1:t+1].to_numpy(float)
            future=returns.iloc[t+2:t+H+2].to_numpy(float)
            reason=None
            if event:reason='unvalued_terminal_entitlement'
            elif not np.isfinite(x).all():reason='missing_history'
            elif not np.isfinite(g.close.iloc[t+1]):reason='missing_entry_quote'
            elif len(future)!=H or not np.isfinite(future).all() or (future < -1).any():reason='missing_or_invalid_future_return'
            if reason:
                excluded.append({'permno':int(row.permno),'decision_date':str(decision.date()),'entry_date':str(entry.date()),'exit_date':str(exit_date.date()),'reason':reason})
                continue
            xs.append(x);ys.append(np.prod(1+future)-1)
            records.append((decision,entry,first_return,exit_date,int(row.permno),row.ric,row.instrument_permid,assign_split(decision,exit_date,cfg)))
    if not xs:raise ValueError('No windows')
    meta=pd.DataFrame(records,columns=['decision_date','entry_date','first_return_date','exit_date','permno','ric','instrument_permid','split'])
    order=meta.sort_values(['decision_date','permno']).index.to_numpy();meta=meta.iloc[order].reset_index(drop=True)
    xraw=np.stack(xs)[order];y=np.asarray(ys,dtype=np.float32)[order]
    train=meta.split.eq('train').to_numpy();mean,std=fit_scaler(xraw,train)
    x=((xraw-mean)/std).astype(np.float32)
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Nonfinite windows')
    if meta.permno.nunique()!=50:raise ValueError('One or more selected securities has no retained sample')
    out.mkdir(parents=True)
    np.savez_compressed(out/'windows.npz',X=x,X_raw=xraw.astype(np.float32),y=y,mean=mean,std=std,features=np.asarray(FEATURES))
    meta.to_csv(out/'metadata.csv',index=False)
    pd.DataFrame(excluded,columns=['permno','decision_date','entry_date','exit_date','reason']).to_csv(out/'excluded_windows.csv',index=False)
    pd.concat(daily_panels,ignore_index=True).to_csv(out/'daily_return_panel.csv',index=False)
    pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
    (out/'event_ledger.json').write_text(json.dumps(ledger,indent=2))
    (out/'config_snapshot.json').write_text(json.dumps(cfg,indent=2))
    summary={'shape':list(x.shape),'securities':int(meta.permno.nunique()),'splits':meta.split.value_counts().to_dict(),'excluded_windows':len(excluded),'exclusions_by_reason':pd.Series([r['reason'] for r in excluded],dtype=str).value_counts().to_dict(),'calendar':'exchange_calendars XNYS 4.13.4; observed quotes checked','scaler':'fit only on retained 2016-2021 LSEG training windows','supervised_training_ready':True,'portfolio_ready':False,'evaluation_scored':False,'unresolved_terminal_events':[e for e in events if e['status']=='terminal_valuation_unresolved'],'label':'buy close t+1, exit close t+6; compound total returns t+2..t+6; gross of costs','caveat':'Known unvalued terminal-crossing labels explicitly excluded, introducing event-conditioned sample selection. This is a development dataset, not a complete investable return ledger. No whole security removed.','source_hashes':source_hashes,'identity_source':'Fixed 2015 CRSP selection and one-time identifier bridge; market inputs LSEG; event facts SEC/issuer'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k not in ['source_hashes','unresolved_terminal_events']},indent=2))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=ROOT/'configs/lseg_research.json');a=p.parse_args()
    print('Saved:',build(json.loads(a.config.read_text())))
