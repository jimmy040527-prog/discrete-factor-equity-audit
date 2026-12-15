"""Bridge fixed CRSP securities using security CUSIPs, never ticker names alone."""
from pathlib import Path
import json
import pandas as pd
import lseg.data as ld
from lseg.data.session import desktop
ROOT=Path(__file__).resolve().parents[1]


def cusip9(value):
    value=str(value).strip().upper()
    if len(value)!=8:raise ValueError('Need 8-character historical CUSIP')
    total=0
    for i,ch in enumerate(value):
        n=int(ch) if ch.isdigit() else ord(ch)-ord('A')+10
        if i%2:n*=2
        total+=n//10+n%10
    return value+str((10-total%10)%10)


def main():
    source=ROOT/'data/raw/crsp_top50_2015/identifiers_20151231.csv'
    ids=pd.read_csv(source,dtype={'ncusip':str})
    ids['cusip9']=ids.ncusip.map(cusip9)
    out=ROOT/'data/raw/lseg_top50_mapping'
    out.mkdir(parents=True,exist_ok=True)
    s=desktop.Definition().get_session()
    try:
        s.open();ld.session.set_default(s)
        response=ld.discovery.convert_symbols(ids.cusip9.tolist(),from_symbol_type='CUSIP')
        response.to_csv(out/'conversion_original.csv',index=True)
        response=response.reset_index().rename(columns={'index':'requested_cusip'})
        if 'requested_cusip' not in response:
            raise ValueError('Unexpected conversion index schema')
        result=ids.merge(response,left_on='cusip9',right_on='requested_cusip',how='left',validate='one_to_one')
        result.to_csv(out/'mapping_candidates.csv',index=False)
        print(result[['permno','ticker','cusip9','RIC','IssueISIN']].to_string(index=False))
        print('Unresolved:',int(result.RIC.isna().sum()))
    finally:s.close()


if __name__=='__main__':main()
