"""Stratified coverage evidence from a historical universe, never survivor-filtered."""
from pathlib import Path
import argparse
import json
import pandas as pd
import lseg.data as ld
from lseg.data.session import desktop
from scripts.download_lseg import OHLCV

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--per-group',type=int,default=10)
    a=p.parse_args()
    if not 1<=a.per_group<=30:
        raise ValueError('Use 1..30 per group for this audit')
    out=ROOT/'data/raw/lseg_universe_sample'/pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    s=desktop.Definition().get_session()
    results=[]
    try:
        s.open();ld.session.set_default(s)
        universe=ld.get_data(['.SPX'],['TR.IndexConstituentRIC','TR.IndexConstituentName'],parameters={'SDate':'2015-12-31','EDate':'2015-12-31'},header_type=ld.HeaderType.NAME)
        universe.to_csv(out/'universe_20151231.csv',index=False)
        universe=universe.rename(columns={'TR.INDEXCONSTITUENTRIC':'ric'})
        selected=[]
        for expired in [False,True]:
            group=universe[universe.ric.str.contains('^',regex=False)==expired].sort_values('ric').reset_index(drop=True)
            # Spread deterministic positions through the full alphabet, rather than pick familiar names.
            positions=[round(i*(len(group)-1)/max(a.per_group-1,1)) for i in range(a.per_group)]
            selected.extend(group.iloc[positions].ric.tolist())
        pd.DataFrame({'ric':selected}).to_csv(out/'selected.csv',index=False)
        calendar=ld.get_history('AAPL.O',fields=['TRDPRC_1'],interval='1D',start='2015-01-01',end='2026-12-11',adjustments=['unadjusted'])
        # Observable liquid-stock session proxy, not an independent exchange calendar.
        calendar.to_csv(out/'aapl_observed_calendar_proxy.csv')
        reference=ld.get_data(selected,['TR.CommonName','TR.RetireDate','TR.IsDelistedQuote','TR.ISIN'],header_type=ld.HeaderType.NAME)
        reference.to_csv(out/'reference.csv',index=False)
        for ric in selected:
            record={'ric':ric,'expired_ric':'^' in ric}
            try:
                h=ld.get_history(ric,fields=OHLCV,interval='1D',start='2015-01-01',end='2026-12-11',adjustments=['unadjusted'])
                h.to_csv(out/(ric+'_ohlcv.csv'))
                present=[field for field in OHLCV if field in h.columns]
                record.update(rows=len(h),first=str(h.index.min()),last=str(h.index.max()),missing_fields=sorted(set(OHLCV)-set(present)),missing_cells=int(h[present].isna().sum().sum()))
                if len(h):
                    expected=calendar.loc[h.index.min():h.index.max()].index
                    record['missing_observed_proxy_sessions']=len(expected.difference(h.index))
                    record['extra_sessions_vs_proxy']=len(h.index.difference(expected))
                    record['rows_by_year']={str(k):int(v) for k,v in h.groupby(h.index.year).size().items()}
            except Exception as e:
                record['error']=str(e)[:350]
            results.append(record)
            (out/'results.json').write_text(json.dumps(results,indent=2))
            print(json.dumps({k:v for k,v in record.items() if k!='rows_by_year'}),flush=True)
        print('Saved:',out,flush=True)
    finally:
        s.close()


if __name__=='__main__':
    main()
