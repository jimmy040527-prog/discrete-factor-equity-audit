"""Empirical split audit: compare raw and CCH-adjusted OHLCV on identical dates."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import lseg.data as ld
from lseg.data.session import desktop
from scripts.download_lseg import OHLCV

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT/'data/raw/lseg_split_audit'/pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=False)
    s = desktop.Definition().get_session()
    results=[]
    try:
        s.open()
        ld.session.set_default(s)
        for ric,start,end,event in [('AAPL.O','2020-08-24','2020-09-04','2020-08-31'),('NVDA.O','2024-06-03','2024-06-14','2024-06-10')]:
            raw=ld.get_history(ric,fields=OHLCV,interval='1D',start=start,end=end,adjustments=['unadjusted'])
            adj=ld.get_history(ric,fields=OHLCV,interval='1D',start=start,end=end,adjustments=['CCH'])
            raw.to_csv(out/f'{ric}_raw.csv'); adj.to_csv(out/f'{ric}_cch.csv')
            if not raw.index.equals(adj.index) or raw.empty or raw.isna().any().any() or adj.isna().any().any():
                raise ValueError('Unaligned/missing audit data')
            ratio=adj[OHLCV].astype(float)/raw[OHLCV].astype(float)
            ratio.columns=['open_ratio','high_ratio','low_ratio','close_ratio','volume_ratio']
            ratio['price_volume_product']=ratio.close_ratio*ratio.volume_ratio
            ratio.to_csv(out/f'{ric}_ratios.csv')
            if not np.allclose(ratio[['open_ratio','high_ratio','low_ratio']].to_numpy(),ratio.close_ratio.to_numpy()[:,None],rtol=2e-5,atol=1e-8):
                raise ValueError('OHLC adjustment factors inconsistent')
            if not np.allclose(ratio.price_volume_product,1,rtol=2e-5):
                raise ValueError('Price/volume factors are not reciprocal')
            before=ratio.loc[ratio.index < pd.Timestamp(event)].iloc[-1]
            after=ratio.loc[ratio.index >= pd.Timestamp(event)].iloc[0]
            result={'ric':ric,'event':event,'before_price_ratio':float(before.close_ratio),'before_volume_ratio':float(before.volume_ratio),'after_price_ratio':float(after.close_ratio),'after_volume_ratio':float(after.volume_ratio),'factor_jump':float(after.close_ratio/before.close_ratio),'reciprocal_check':True}
            results.append(result);print(json.dumps(result),flush=True)
    finally:
        s.close()
    (out/'summary.json').write_text(json.dumps(results,indent=2))
    print('Saved:',out)


if __name__=='__main__':
    import sys
    # Run as python -m scripts.audit_lseg_splits from project root.
    main()
