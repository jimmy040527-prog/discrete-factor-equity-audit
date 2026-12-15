"""Probe same-category deal fields and quote/instrument-level identity evidence."""
from pathlib import Path
import json
import pandas as pd
import lseg.data as ld
from lseg.data.session import desktop
ROOT=Path(__file__).resolve().parents[1]


def main():
    out=ROOT/'data/raw/lseg_settlement_audit'/pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    s=desktop.Definition().get_session()
    log=[]
    def capture(name,fn):
        try:
            d=fn();d.to_csv(out/f'{name}.csv',index=True)
            r={'name':name,'rows':len(d),'columns':list(d.columns)}
        except Exception as e:
            r={'name':name,'error':str(e)[:350]}
        log.append(r);(out/'results.json').write_text(json.dumps(log,indent=2));print(json.dumps(r),flush=True)
    try:
        s.open();ld.session.set_default(s)
        fields=['TR.MnAAnnDate','TR.MnADateUnconditional','TR.MnAOfferPricePerShare','TR.MnAStatus','TR.MNASynopsis']
        for ric,start,end in [('APOL.OQ^B17','2016-02-01','2017-03-01'),('WORK.N^G21','2020-11-01','2021-08-01'),('CELG.OQ^K19','2019-01-01','2019-12-01')]:
            capture(ric+'_deals',lambda ric=ric,start=start,end=end:ld.get_data([ric],fields,parameters={'SDate':start,'EDate':end},header_type=ld.HeaderType.NAME))
        for name,isin in [('bbby','US0758961009'),('meta','US30303M1027'),('celgene','US1510201049')]:
            capture(name+'_identities',lambda isin=isin:ld.discovery.search(filter=f"IssueISIN eq '{isin}'",select='BusinessEntity,DocumentTitle,PermID,PI,RIC,IssueISIN',top=100))
        capture('spx_tr_price_access',lambda:ld.get_data(['.SPX'],['TR.ClosePrice.Date','TR.ClosePrice'],parameters={'SDate':'2026-12-01','EDate':'2026-12-11','Frq':'D'},header_type=ld.HeaderType.NAME))
        capture('spy_history_access',lambda:ld.get_history('SPY.P',fields=['TRDPRC_1'],interval='1D',start='2026-12-01',end='2026-12-11'))
        print('Saved:',out)
    finally:s.close()


if __name__=='__main__':
    main()
