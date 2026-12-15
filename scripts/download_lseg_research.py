"""Resumable fixed-universe download. Raw replies and rejected stale returns retained."""
from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
import pandas as pd
import exchange_calendars as xc
import lseg.data as ld
from lseg.data.session import desktop
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.download_lseg import OHLCV,CLOSE_FIELDS,RETURN_FIELDS,normalize,quality
ROOT=Path(__file__).resolve().parents[1]


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def request(fn):
    for attempt in range(3):
        try:return fn()
        except Exception:
            if attempt==2:raise
            time.sleep(attempt+1)


def cached_history(path, fn):
    if path.exists():return pd.read_csv(path,index_col=0,parse_dates=True)
    value=request(fn);value.to_csv(path);return value


def return_reply(folder,ric,cfg):
    path=folder/'returns_original.csv'
    if path.exists():return pd.read_csv(path)
    def fetch(start,end):
        return request(lambda:ld.get_data([ric],RETURN_FIELDS,parameters={'SDate':start,'EDate':end,'Frq':'D'},header_type=ld.HeaderType.NAME))
    try:r=fetch(cfg['request_start'],cfg['end'])
    except Exception:
        parts=[]
        for year in range(pd.Timestamp(cfg['request_start']).year,pd.Timestamp(cfg['end']).year+1):
            part=folder/f'returns_{year}_original.csv'
            if part.exists():d=pd.read_csv(part)
            else:
                d=fetch(max(cfg['request_start'],f'{year}-01-01'),min(cfg['end'],f'{year}-12-31'))
                d.to_csv(part,index=False)
            parts.append(d)
        r=pd.concat(parts,ignore_index=True)
    r.to_csv(path,index=False);return r


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=ROOT/'configs/lseg_research.json');a=p.parse_args()
    cfg=json.loads(a.config.read_text());out=ROOT/cfg['raw_dir'];out.mkdir(parents=True,exist_ok=True)
    mapping=ROOT/cfg['universe'];identity=pd.read_csv(mapping,dtype={'instrument_permid':str,'quote_permid':str})
    if len(identity)!=50 or identity.instrument_permid.duplicated().any() or not identity.status.eq('resolved').all():raise ValueError('Need 50 resolved distinct securities')
    provenance={'config':cfg,'mapping_sha256':digest(mapping)}
    stamp=out/'request_snapshot.json'
    if stamp.exists() and json.loads(stamp.read_text())!=provenance:raise ValueError('Existing folder belongs to another request; use a new raw_dir')
    stamp.write_text(json.dumps(provenance,indent=2));identity.to_csv(out/'universe.csv',index=False)
    cal=xc.get_calendar(cfg['calendar'],start='2014-01-01',end='2027-12-31').sessions_in_range(cfg['request_start'],cfg['end'])
    pd.DataFrame({'date':cal}).to_csv(out/'calendar.csv',index=False)
    reports=[];s=desktop.Definition().get_session()
    try:
        s.open();ld.session.set_default(s)
        for number,row in enumerate(identity.itertuples(),1):
            folder=out/str(row.permno);folder.mkdir(exist_ok=True)
            try:
                if (folder/'complete.json').exists() and json.loads((folder/'complete.json').read_text()).get('schema_version')==2:
                    record=json.loads((folder/'complete.json').read_text())
                    if digest(folder/'panel.csv')!=record['panel_sha256']:raise ValueError('Cached panel hash mismatch')
                else:
                    h=cached_history(folder/'ohlcv_original.csv',lambda:ld.get_history(row.ric,fields=OHLCV,interval='1D',start=cfg['request_start'],end=cfg['end'],adjustments=['unadjusted']))
                    if h.empty:raise ValueError('Empty OHLCV')
                    adj=cached_history(folder/'cch_original.csv',lambda:ld.get_history(row.ric,fields=OHLCV,interval='1D',start=cfg['request_start'],end=cfg['end'],adjustments=['CCH']))
                    full=cached_history(folder/'full_adjusted_original.csv',lambda:ld.get_history(row.ric,fields=['TRDPRC_1'],interval='1D',start=cfg['request_start'],end=cfg['end'],adjustments=['exchangeCorrection','manualCorrection','CCH','CRE','RPO','RTS']))
                    # One pricing endpoint/quote for OHLC and adjusted close avoids
                    # mixing primary and composite closes or undated TR close replies.
                    c=pd.DataFrame({'Instrument':row.ric,'TR.CLOSEPRICE.DATE':h.index,
                                    'TR.CLOSEPRICE(ADJUSTED=0)':h.TRDPRC_1.to_numpy(),
                                    'TR.CLOSEPRICE(ADJUSTED=1)':full.TRDPRC_1.reindex(h.index).to_numpy()})
                    c.to_csv(folder/'normalized_close_inputs.csv',index=False)
                    r=return_reply(folder,row.ric,cfg)
                    # Only dates with actual quotes can supply daily trading returns.
                    calc=pd.to_datetime(r['TR.TOTALRETURN.CALCDATE'],utc=True).dt.tz_convert(None).dt.normalize()
                    quote_dates=pd.to_datetime(h.index,utc=True).tz_convert(None).normalize()
                    quoted=calc.isin(quote_dates)
                    r.loc[~quoted].to_csv(folder/'returns_outside_quote_dates.csv',index=False)
                    exact_close_duplicates=int(c.duplicated().sum())
                    panel=normalize(h,c.drop_duplicates(),r.loc[quoted],row.ric)
                    adjusted=adj[OHLCV].astype(float).copy();adjusted.columns=['cch_open','cch_high','cch_low','cch_close','cch_volume']
                    adjusted.index=pd.to_datetime(adjusted.index,utc=True).tz_convert(None).normalize()
                    if adjusted.index.duplicated().any():raise ValueError('Duplicate CCH dates')
                    panel=panel.join(adjusted)
                    factor=panel.cch_close/panel.close;positive=panel.volume>0
                    reciprocal=(factor*panel.cch_volume/panel.volume)[positive]
                    cch_factor_ok=bool(np.allclose(reciprocal,1,rtol=2e-5,atol=1e-8))
                    ohlc_factor_ok=all(np.allclose(panel['cch_'+v]/panel[v],factor,rtol=2e-5,atol=1e-8) for v in ['open','high','low'])
                    panel['permno']=row.permno;panel['instrument_permid']=row.instrument_permid;panel['quote_permid']=row.quote_permid
                    panel.to_csv(folder/'panel.csv')
                    q=quality(panel.drop(columns=['permno','instrument_permid','quote_permid']))
                    # Keep differences between primary and consolidated closes visible, not automatically fatal.
                    expected=cal[(cal>=panel.index.min())&(cal<=panel.index.max())]
                    record={'permno':int(row.permno),'ric':row.ric,'status':'downloaded','schema_version':2,'adjusted_close_source':'same quote historical pricing CCH/CRE/RPO/RTS + corrections','raw_close_field':'same raw quote; raw_close difference is zero by construction, not independent validation',**q,
                            'cch_reciprocal_ok':cch_factor_ok,'cch_ohlc_factors_ok':ohlc_factor_ok,
                            'missing_calendar_dates':expected.difference(panel.index).astype(str).tolist(),
                            'non_calendar_dates':panel.index.difference(cal).astype(str).tolist(),
                            'returns_outside_quotes':int((~quoted).sum()),'exact_close_duplicates_removed':exact_close_duplicates,'panel_sha256':digest(folder/'panel.csv')}
                    (folder/'complete.json').write_text(json.dumps(record,indent=2))
                reports.append(record)
                print(f'{number}/50 {row.permno} {row.ric}: {record["rows"]} rows; missing sessions {len(record["missing_calendar_dates"])}',flush=True)
            except Exception as e:
                record={'permno':int(row.permno),'ric':row.ric,'status':'error','error':str(e)[:500]};reports.append(record);print(f'{number}/50 ERROR {row.ric}: {e}',flush=True)
            (out/'coverage.json').write_text(json.dumps(reports,indent=2))
    finally:s.close()
    ok=len(reports)==50 and all(r['status']=='downloaded' for r in reports)
    (out/'manifest.json').write_text(json.dumps({'status':'download_complete' if ok else 'incomplete','securities':len(reports),'downloaded':sum(r['status']=='downloaded' for r in reports),'portfolio_ready':False,'reason':'Terminal payoffs must be independently resolved; missing histories never cash-filled','mapping_sha256':digest(mapping),'config':cfg},indent=2))
    print('Saved:',out,flush=True)
    if not ok:raise SystemExit('Some securities failed; inspect coverage.json and resume')


if __name__=='__main__':main()
