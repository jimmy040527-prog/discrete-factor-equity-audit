"""Resolve securities separately from quotes; save evidence before any stitching."""
from pathlib import Path
import json
import pandas as pd
import lseg.data as ld
from lseg.data.session import desktop
ROOT=Path(__file__).resolve().parents[1]


def main():
    out=ROOT/'data/raw/lseg_identity_links'/pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    s=desktop.Definition().get_session()
    logs=[]
    def collect(name,fn):
        try:
            d=fn();d.to_csv(out/f'{name}.csv',index=True)
            row={'name':name,'rows':len(d),'columns':list(d.columns)}
        except Exception as e:row={'name':name,'error':str(e)[:350]}
        logs.append(row);(out/'results.json').write_text(json.dumps(logs,indent=2));print(json.dumps(row),flush=True)
    try:
        s.open();ld.session.set_default(s)
        for name,isin in [('hst','US44107P1049'),('bbby','US0758961009'),('meta','US30303M1027')]:
            collect(name+'_quotes',lambda isin=isin:ld.discovery.search(view=ld.discovery.Views.EQUITY_QUOTES,filter=f"IssueISIN eq '{isin}'",select='RIC,PermID,InstrumentPermID,IssueISIN,DocumentTitle',top=1000))
            collect(name+'_instruments',lambda isin=isin:ld.discovery.search(view=ld.discovery.Views.EQUITY_INSTRUMENTS,filter=f"IssueISIN eq '{isin}'",top=100))
        for ric in ['HST.OQ','HST.O']:
            collect(ric+'_history',lambda ric=ric:ld.get_history(ric,fields=['OPEN_PRC','HIGH_1','LOW_1','TRDPRC_1','ACVOL_UNS'],interval='1D',start='2015-01-01',end='2026-12-11',adjustments=['unadjusted']))
        print('Saved:',out)
    finally:s.close()


if __name__=='__main__':
    main()
