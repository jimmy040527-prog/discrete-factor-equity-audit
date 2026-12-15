"""Historical constituent and terminal-event follow-up probes."""
from pathlib import Path
import json
import pandas as pd
import lseg.data as ld
from lseg.data.session import desktop
ROOT=Path(__file__).resolve().parents[1]


def main():
    out=ROOT/'data/raw/lseg_coverage_followup'/pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    records=[]
    s=desktop.Definition().get_session()
    def get(name,universe,fields,params=None):
        try:
            d=ld.get_data(universe=universe,fields=fields,parameters=params,header_type=ld.HeaderType.NAME)
            d.to_csv(out/f'{name}.csv',index=False)
            rec={'name':name,'rows':len(d),'nonmissing':d.notna().sum().astype(int).to_dict()}
        except Exception as e:
            rec={'name':name,'error':str(e)[:250]}
        records.append(rec);print(json.dumps(rec),flush=True)
        (out/'results.json').write_text(json.dumps(records,indent=2))
    try:
        s.open();ld.session.set_default(s)
        for date in ['2015-12-31','2016-01-04','2020-01-02','2026-01-02']:
            get('spx_'+date,['.SPX'],['TR.IndexConstituentRIC','TR.IndexConstituentName'],{'SDate':date,'EDate':date})
        get('historical_chain_iso',['0#.SPX(2015-12-31)'],['TR.RIC','TR.CommonName'])
        for ric,start,end in [('CELG.OQ^K19','2019-11-18','2019-11-29'),('BBBY.OQ^E23','2023-04-28','2023-05-10'),('APOL.OQ^B17','2017-01-30','2017-02-10')]:
            get(ric.replace('.','_').replace('^','_')+'_dated_returns',[ric],['TR.TotalReturn.Date','TR.TotalReturn.CalcDate','TR.TotalReturn'],{'SDate':start,'EDate':end,'Frq':'D'})
        get('terminal_capital_events',['CELG.OQ^K19','WORK.N^G21','APOL.OQ^B17','BBBY.OQ^E23'],['TR.CAEffectiveDate','TR.CACorpActDesc'],{'SDate':'2017-01-01','EDate':'2023-12-31'})
        get('identifier_fields',['AAPL.O','CELG.OQ^K19','WORK.N^G21'],['TR.RIC','TR.ISIN','TR.SEDOL','TR.PermID'])
        get('bankruptcy_otc',['BBBYQ.PK^I23'],['TR.CommonName','TR.RetireDate','TR.ISIN'])
        print('Saved:',out)
    finally:
        s.close()


if __name__=='__main__':
    main()
