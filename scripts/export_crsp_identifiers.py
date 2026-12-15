"""One-time identifier bridge; no replacement of the historical selection."""
from pathlib import Path
import builtins
import getpass
import pandas as pd
import wrds
ROOT=Path(__file__).resolve().parents[1]


def no_prompt(*args,**kwargs):
    raise RuntimeError('WRDS login needs user interaction; no password stored by this script')


def main():
    builtins.input=no_prompt
    getpass.getpass=no_prompt
    universe=pd.read_csv(ROOT/'data/raw/crsp_top50_2015/universe.csv')
    ids=','.join(str(int(v)) for v in universe.permno)
    db=wrds.Connection(wrds_username='jimmy_jin',verbose=False)
    try:
        d=db.raw_sql(f'''SELECT permno, permco, namedt, nameenddt, ncusip, ticker,
            comnam, shrcd, exchcd, shrcls FROM crsp_a_stock.stocknames
            WHERE permno IN ({ids}) AND namedt <= '2015-12-31'
            AND (nameenddt >= '2015-12-31' OR nameenddt IS NULL)
            ORDER BY permno,namedt''')
        if len(d)!=50 or d.permno.duplicated().any():
            raise ValueError('Identifier snapshot is not one-to-one with 50 securities')
        out=ROOT/'data/raw/crsp_top50_2015/identifiers_20151231.csv'
        d.to_csv(out,index=False)
        print(d[['permno','ticker','comnam','ncusip']].to_string(index=False))
        print('Saved:',out)
        history=db.raw_sql(f"""SELECT permno,permco,namedt,nameenddt,ncusip,ticker,comnam,shrcd,exchcd,shrcls
            FROM crsp_a_stock.stocknames WHERE permno IN ({ids})
            AND namedt <= '2024-12-31' AND (nameenddt >= '2015-12-31' OR nameenddt IS NULL)
            ORDER BY permno,namedt""")
        root_history=ROOT/'data/raw/crsp_top50_2015/identifier_history_2015_2024.csv'
        history.to_csv(root_history,index=False)
        print('Identifier history saved:',root_history)
    finally:db.close()


if __name__=='__main__':main()
