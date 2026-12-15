"""Evidence collection, not certification of survivorship-free data coverage."""
from pathlib import Path
import json
import pandas as pd
import lseg.data as ld
from lseg.data.session import desktop

ROOT=Path(__file__).resolve().parents[1]


def main():
    out=ROOT/'data/raw/lseg_coverage_audit'/pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    log=[]
    s=desktop.Definition().get_session()
    def collect(name,fn):
        try:
            df=fn()
            df.to_csv(out/f'{name}.csv')
            record={'name':name,'rows':len(df),'nonmissing':{str(k):int(v) for k,v in df.notna().sum().items()}}
            if isinstance(df.index,pd.DatetimeIndex) and len(df):
                record.update(first=str(df.index.min()),last=str(df.index.max()))
            log.append(record)
            print(json.dumps(record),flush=True)
            return df
        except Exception as exc:
            record={'name':name,'error_type':type(exc).__name__,'message':str(exc)[:350]}
            log.append(record);print(json.dumps(record),flush=True)
        finally:
            (out/'results.json').write_text(json.dumps(log,indent=2))
    try:
        s.open();ld.session.set_default(s)
        for year in [2015,2020,2026]:
            collect(f'spx_constituents_{year}',lambda year=year:ld.get_data(universe=[f'0#.SPX({year}0102)'],fields=['TR.RIC','TR.CommonName'],header_type=ld.HeaderType.NAME))
        for ric in ['AAPL.O','MSFT.O','NVDA.O']:
            tag=ric.replace('.','_')
            collect(tag+'_long_history',lambda ric=ric:ld.get_history(ric,fields=['OPEN_PRC','HIGH_1','LOW_1','TRDPRC_1','ACVOL_UNS'],interval='1D',start='2015-01-01',end='2026-12-11',adjustments=['unadjusted']))
            collect(tag+'_long_returns',lambda ric=ric:ld.get_data(universe=[ric],fields=['TR.TotalReturn.CalcDate','TR.TotalReturn'],parameters={'SDate':'2015-01-01','EDate':'2026-12-11','Frq':'D'},header_type=ld.HeaderType.NAME))
        for ric,start,end in [('APOL.OQ^B17','2017-01-01','2017-03-31'),('WORK.N^G21','2021-06-01','2021-08-31'),('CELG.OQ^K19','2019-10-01','2019-12-31'),('BBBY.OQ^E23','2023-04-01','2023-06-30')]:
            tag=ric.replace('.','_').replace('^','_')
            collect(tag+'_reference',lambda ric=ric:ld.get_data(universe=[ric],fields=['TR.CommonName','TR.RetireDate','TR.IsDelistedQuote','TR.InstrumentPermID','TR.ISIN'],header_type=ld.HeaderType.NAME))
            collect(tag+'_ohlcv',lambda ric=ric,start=start,end=end:ld.get_history(ric,fields=['OPEN_PRC','HIGH_1','LOW_1','TRDPRC_1','ACVOL_UNS'],interval='1D',start=start,end=end,adjustments=['unadjusted']))
            collect(tag+'_returns',lambda ric=ric,start=start,end=end:ld.get_data(universe=[ric],fields=['TR.TotalReturn.CalcDate','TR.TotalReturn'],parameters={'SDate':start,'EDate':end,'Frq':'D'},header_type=ld.HeaderType.NAME))
        print('Saved:',out,flush=True)
    finally:
        s.close()


if __name__=='__main__':
    main()
