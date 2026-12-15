"""Integration-only 20-session windows; frozen pre-2026 scaler, no model scoring."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
FEATURES=['ret','cch_price_return','intraday','range','log_dollar_volume','volume_relative','momentum_5','volatility_20']


def make_features(g):
    f=pd.DataFrame(index=g.index)
    f['ret']=g.ret
    f['cch_price_return']=g.cch_close.pct_change(fill_method=None)
    f['intraday']=g.close/g.open-1
    f['range']=(g.high-g.low)/g.close
    f['log_dollar_volume']=np.log1p(g.close*g.volume)
    v=g.cch_volume
    f['volume_relative']=v/v.rolling(20).mean().replace(0,np.nan)-1
    f['momentum_5']=(1+f.cch_price_return).rolling(5).apply(np.prod,raw=True)-1
    f['volatility_20']=g.ret.rolling(20).std()
    return f[FEATURES]


def build(raw,out,scaler_path):
    manifest=json.loads((raw/'manifest.json').read_text())
    if manifest['status']!='complete':
        raise ValueError('Need a completed download')
    files=sorted(raw.glob('*_with_warmup.csv'))
    if not files:
        raise ValueError('Missing warmup tables')
    groups={}
    for path in files:
        g=pd.read_csv(path,parse_dates=['date']).set_index('date').sort_index()
        if g.index.duplicated().any() or g.ric.nunique()!=1:
            raise ValueError('Duplicate dates or mixed securities')
        groups[str(g.ric.iloc[0])]=g
    first_g=next(iter(groups.values()))
    calendar=first_g.index
    if any(not g.index.equals(calendar) for g in groups.values()):
        raise ValueError('Different observed calendars; reconcile before making windows')
    cfg=json.loads((raw/'config.json').read_text())
    first=int(calendar.searchsorted(pd.Timestamp(cfg['panel_start'])))
    xs,ys,records=[],[],[]
    dropped=0
    for ric,g in groups.items():
        features=make_features(g)
        features.to_csv(out/f'{ric}_features.csv')
        for t in range(first,len(calendar)-6,5):
            if t<19:
                continue
            x=features.iloc[t-19:t+1].to_numpy(float)
            future=g.ret.iloc[t+2:t+7].to_numpy(float)
            if not np.isfinite(x).all():
                dropped+=1
                continue
            if len(future)!=5 or not np.isfinite(future).all() or (future < -1).any():
                raise ValueError('Invalid future returns; no zero filling')
            xs.append(x);ys.append(np.prod(1+future)-1)
            records.append((calendar[t],calendar[t+1],calendar[t+2],calendar[t+6],ric))
    if not xs:
        raise ValueError('No finite windows')
    meta=pd.DataFrame(records,columns=['decision_date','entry_date','first_return_date','exit_date','ric'])
    order=meta.sort_values(['decision_date','ric']).index.to_numpy()
    meta=meta.iloc[order].reset_index(drop=True)
    meta['split']='integration_only'
    xraw=np.stack(xs)[order]
    y=np.asarray(ys,dtype=np.float32)[order]
    scaler=np.load(scaler_path)
    old=['ret','retx','intraday','range','log_dollar_volume','volume_relative','momentum_5','volatility_20']
    if scaler['features'].tolist()!=old:
        raise ValueError('Unexpected frozen scaler feature order')
    mean,std=scaler['mean'],scaler['std']
    x=((xraw-mean)/std).astype(np.float32)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite windows')
    np.savez_compressed(out/'windows.npz',X=x,X_raw=xraw.astype(np.float32),y=y,mean=mean,std=std,features=np.asarray(FEATURES))
    meta.to_csv(out/'metadata.csv',index=False)
    summary={'shape':list(x.shape),'first_decision':str(meta.decision_date.min().date()),'last_decision':str(meta.decision_date.max().date()),'decision_dates':int(meta.decision_date.nunique()),'dropped_history':dropped,'scaler_source':str(scaler_path),'scaler_fit':'Existing CRSP 2016-2021 training windows only; no fitting on 2026','feature_mapping_caveat':'cch_price_return occupies retx position for shape check only; cross-provider equivalence not established','status':'integration_only','model_ready_for_research':False,'label':'close t+1 entry to close t+6 exit; compound total returns t+2..t+6; no costs','calendar':'identical observed sample calendars; exchange calendar audit pending','limits':['3 selected surviving securities, not research universe','No terminal proceeds or identifier mapping','Frozen CRSP scaler is for interface check; final same-provider training must fit its own train-only scaler','CCH captures capital changes; no general certification of all corporate events','Labels may be generated, but 2026 performance is not scored'],'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},'scaler_sha256':hashlib.sha256(scaler_path.read_bytes()).hexdigest()}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    return x,meta


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--scaler',type=Path,default=ROOT/'data/processed/weekly_v1/windows.npz')
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    build(a.input,a.output,a.scaler)


if __name__=='__main__':
    main()
