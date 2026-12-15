"""Resolve original securities via dated CUSIPs, then select a documented US quote."""
from pathlib import Path
import json
import re
import pandas as pd
import lseg.data as ld
from lseg.data.session import desktop
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.map_lseg_universe import cusip9
ROOT=Path(__file__).resolve().parents[1]


def select_quote(quotes, preferred_suffix):
    q=quotes.copy()
    pattern=r'\.(?:K|O|N|OQ)(?:\^[A-L][0-9]{2})?$'
    q=q[q.RIC.fillna('').str.contains(pattern,regex=True)]
    q=q[~q.RIC.str.contains('_w',regex=False)]
    if q.empty:raise ValueError('No eligible US quote')
    for suffix in [preferred_suffix]+[s for s in ['.K','.O','.N','.OQ'] if s!=preferred_suffix]:
        match=q[q.RIC.str.contains(re.escape(suffix)+r'(?:\^[A-L][0-9]{2})?$',regex=True)]
        if match.empty:continue
        active=match[~match.RIC.str.contains('^',regex=False)]
        if len(active):match=active
        if match.InstrumentPermID.nunique()!=1 or len(match)!=1:
            raise ValueError('Ambiguous quote selection: '+','.join(match.RIC))
        return match.iloc[0]
    raise ValueError('No quote selected')


def main():
    raw=ROOT/'data/raw/crsp_top50_2015'
    out=ROOT/'data/raw/lseg_top50_mapping'
    out.mkdir(exist_ok=True,parents=True)
    ids=pd.read_csv(raw/'identifiers_20151231.csv',dtype={'ncusip':str})
    history=pd.read_csv(raw/'identifier_history_2015_2024.csv',dtype={'ncusip':str})
    candidates=pd.read_csv(out/'mapping_candidates.csv',dtype={'IssueISIN':str})
    overrides=json.loads((ROOT/'configs/lseg_identity_overrides.json').read_text())
    result=[];s=desktop.Definition().get_session()
    try:
        s.open();ld.session.set_default(s)
        for _,row in ids.iterrows():
            record={'permno':int(row.permno),'selection_ticker':row.ticker,'selection_name':row.comnam,'selection_cusip':cusip9(row.ncusip)}
            try:
                candidate=candidates.loc[candidates.permno.eq(row.permno)].iloc[0]
                isin=candidate.IssueISIN
                if pd.isna(isin):
                    latest=history[history.permno.eq(row.permno)].sort_values('namedt').iloc[-1]
                    conversion=ld.discovery.convert_symbols([cusip9(latest.ncusip)],from_symbol_type='CUSIP')
                    conversion.to_csv(out/f'{int(row.permno)}_later_cusip_conversion.csv')
                    isin=conversion.IssueISIN.iloc[0]
                    record['bridge_cusip']=cusip9(latest.ncusip)
                    record['bridge_reason']='Same CRSP PERMNO identifier history; not ticker-name matching'
                override=overrides.get(str(int(row.permno)))
                if override:
                    isin=override['successor_isin']
                    record['bridge_reason']=override['reason']
                    record['bridge_source']=override['source']
                    record['bridge_effective_date']=override['effective_date']
                cache=out/f'{int(row.permno)}_quotes.csv'
                if override:cache=out/f'{int(row.permno)}_{isin}_quotes.csv'
                if cache.exists():q=pd.read_csv(cache,dtype=str)
                else:
                    q=ld.discovery.search(view=ld.discovery.Views.EQUITY_QUOTES,filter=f"IssueISIN eq '{isin}'",select='RIC,PermID,InstrumentPermID,IssueISIN,DocumentTitle',top=1000)
                    q.to_csv(cache,index=False)
                chosen=select_quote(q,'.O' if int(row.exchcd)==3 else '.K')
                record.update(ric=chosen.RIC,quote_permid=str(chosen.PermID),instrument_permid=str(chosen.InstrumentPermID),isin=chosen.IssueISIN,status='resolved',quote_policy='prefer selected-market US consolidated K/O; fixed quote per security; fallback N/OQ only if absent')
            except Exception as e:record.update(status='unresolved',reason=str(e)[:350])
            result.append(record)
            pd.DataFrame(result).to_csv(out/'universe_lseg.csv',index=False)
            print(record['permno'],record.get('ric'),record['status'],flush=True)
    finally:s.close()
    frame=pd.DataFrame(result)
    if len(frame)!=50 or not frame.status.eq('resolved').all() or frame.instrument_permid.duplicated().any():
        raise ValueError('Not all 50 securities uniquely resolved; inspect universe_lseg.csv')
    print('PASS: 50 distinct securities mapped. Saved:',out/'universe_lseg.csv')


if __name__=='__main__':main()
