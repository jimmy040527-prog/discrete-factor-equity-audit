"""Restrict each component query to one target/date deal, avoiding company-history row joins."""
from pathlib import Path
import json
import pandas as pd
import lseg.data as ld
from lseg.data.session import desktop
from scripts.audit_lseg_consideration import FIELDS
ROOT=Path(__file__).resolve().parents[1]


def main():
    out=ROOT/'data/raw/lseg_deal_components'/pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    s=desktop.Definition().get_session();logs=[]
    try:
        s.open();ld.session.set_default(s)
        cases=[('APOL.OQ^B17','20160208','20160209'),('WORK.N^G21','20201201','20201202'),('CELG.OQ^K19','20190103','20190104')]
        for ric,start,end in cases:
            try:
                identity=ld.discovery.convert_symbols([ric],from_symbol_type='RIC')
                identity.to_csv(out/(ric+'_issuer.csv'),index=False)
                issuer=str(identity.IssuerOAPermID.iloc[0])
                screen=f'SCREEN(U(IN(DEALS)),IN(TR.MnATargetPermId,"{issuer}"),BETWEEN(TR.MnAAnnDate,{start},{end}))'
                fields=['TR.MnASDCDealNumber','TR.MNADealId','TR.MnATarget','TR.MnATargetPermId','TR.MnAAcquiror','TR.MnADateUnconditional','TR.MnAStatus']+FIELDS
                d=ld.get_data([screen],fields,header_type=ld.HeaderType.NAME)
                d.to_csv(out/(ric+'_deal_components.csv'),index=False)
                record={'ric':ric,'screen':screen,'rows':len(d),'columns':list(d.columns)}
            except Exception as e:record={'ric':ric,'error':str(e)[:450]}
            logs.append(record);(out/'results.json').write_text(json.dumps(logs,indent=2));print(json.dumps(record),flush=True)
        print('Saved:',out)
    finally:s.close()


if __name__=='__main__':main()
