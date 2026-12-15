"""Fields discovered in Workspace DIB, tested without assuming row alignment."""
from pathlib import Path
import json
import pandas as pd
import lseg.data as ld
from lseg.data.session import desktop
ROOT=Path(__file__).resolve().parents[1]
FIELDS=['TR.MnAConsidOfferedCategory','TR.MnAConsidAcqInstrumentId','TR.MnAConsidAcqQuoteId','TR.MnAConsidPricePerShare','TR.MnAConsidExchRatio','TR.MnAConsidAmount','TR.MnAConsidOffNum','TR.MnAConsidTarInstrumentId','TR.MnAConsidTarQuoteId','TR.MnAConsidEndDate','TR.MnAConsidCurrency','TR.MnAFinalConsiderationStructure']


def main():
    out=ROOT/'data/raw/lseg_consideration_audit'/pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    s=desktop.Definition().get_session();records=[]
    try:
        s.open();ld.session.set_default(s)
        for ric,start,end in [('APOL.OQ^B17','2016-02-01','2017-03-01'),('WORK.N^G21','2020-11-01','2021-08-01'),('CELG.OQ^K19','2019-01-01','2019-12-01')]:
            try:
                d=ld.get_data([ric],FIELDS,parameters={'SDate':start,'EDate':end},header_type=ld.HeaderType.NAME)
                d.to_csv(out/(ric+'_components.csv'),index=False)
                record={'ric':ric,'rows':len(d),'nonmissing':d.replace('',pd.NA).notna().sum().astype(int).to_dict()}
            except Exception as e:record={'ric':ric,'error':str(e)[:350]}
            records.append(record);(out/'results.json').write_text(json.dumps(records,indent=2));print(json.dumps(record),flush=True)
        print('Saved:',out)
    finally:s.close()


if __name__=='__main__':main()
