"""Preserve quote and security identities separately; do not select or splice prices."""
from pathlib import Path
import argparse
import json
import pandas as pd


def normalize_registry(frames):
    required=['RIC','PermID','InstrumentPermID','IssueISIN']
    tables=[]
    for frame in frames:
        if not set(required).issubset(frame.columns):
            raise ValueError('Need quote PermID AND InstrumentPermID; issuer ID is insufficient')
        selected=frame[required].copy()
        selected=selected[selected.RIC.fillna('').str.contains(r'\.(?:N|O|OQ|PK|PQ)(?:\^|$)',regex=True)]
        if selected[required].isna().any().any() or (selected[required]=='').any().any():
            raise ValueError('Missing US quote identity; manual review required')
        tables.append(selected)
    result=pd.concat(tables,ignore_index=True).drop_duplicates()
    if result.RIC.duplicated().any() or result.PermID.duplicated().any():
        raise ValueError('Conflicting quote identities')
    result=result.rename(columns={'RIC':'ric','PermID':'quote_permid','InstrumentPermID':'instrument_permid','IssueISIN':'isin'})
    return result.sort_values(['instrument_permid','ric']).reset_index(drop=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    files=sorted(a.input.glob('*_quotes.csv'))
    if not files:raise ValueError('No quote discovery files')
    result=normalize_registry([pd.read_csv(f,dtype=str) for f in files])
    a.output.mkdir(parents=True,exist_ok=False)
    result.to_csv(a.output/'quote_registry.csv',index=False)
    (a.output/'manifest.json').write_text(json.dumps({'rows':len(result),'instruments':result.instrument_permid.nunique(),'source_files':[str(f) for f in files],'status':'identity evidence only; no automatic venue selection or price splicing'},indent=2))
    print(result.to_string(index=False))


if __name__=='__main__':main()
