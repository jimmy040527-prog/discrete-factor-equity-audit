from pathlib import Path
import sys
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('lseg.data')
from scripts.download_lseg import normalize, OHLCV, CLOSE_FIELDS, RETURN_FIELDS


def samples():
    dates = pd.date_range('2026-01-01', periods=2)
    h = pd.DataFrame([[100,102,99,101,1000],[101,103,100,102,1200]],index=dates,columns=OHLCV)
    c = pd.DataFrame([['X',dates[1],102,51],['X',dates[0],101,50.5]],columns=['Instrument']+[f.upper() for f in CLOSE_FIELDS])
    r = pd.DataFrame([['X',dates[1],dates[1],2.0],['X',dates[0],dates[0],1.0]],columns=['Instrument']+[f.upper() for f in RETURN_FIELDS])
    return h,c,r


def test_date_alignment_units_and_missing():
    h,c,r = samples()
    p = normalize(h,c,r,'X')
    assert p.ret.tolist() == [0.01,0.02]
    assert pd.isna(p.price_return_adjusted.iloc[0])
    assert p.price_return_adjusted.iloc[1] == pytest.approx(51/50.5-1)
    missing = normalize(h,c,r.iloc[:1],'X')
    assert pd.isna(missing.ret.iloc[0])


def test_duplicate_dates_rejected():
    h,c,r = samples()
    with pytest.raises(ValueError,match='duplicate'):
        normalize(h,c,pd.concat([r,r]),'X')


def test_split_adjustment_and_future_causality():
    import numpy as np
    from scripts.prepare_lseg_windows import make_features
    dates=pd.bdate_range('2025-10-01',periods=65)
    adjusted=np.linspace(100,110,65)
    factor=np.where(np.arange(65)<40,4.,1.)
    g=pd.DataFrame({'close':adjusted*factor,'open':adjusted*factor*.99,
                    'high':adjusted*factor*1.01,'low':adjusted*factor*.98,
                    'volume':1000/factor,'cch_close':adjusted,'cch_volume':1000.,
                    'ret':pd.Series(adjusted).pct_change().to_numpy()},index=dates)
    f=make_features(g)
    assert f.volume_relative.iloc[40]==pytest.approx(0)
    assert f.cch_price_return.iloc[40]==pytest.approx(adjusted[40]/adjusted[39]-1)
    assert f.log_dollar_volume.iloc[39]==pytest.approx(np.log1p(adjusted[39]*1000))
    changed=g.copy();changed.iloc[55:]=changed.iloc[55:]*2
    pd.testing.assert_frame_equal(f.iloc[:55],make_features(changed).iloc[:55])


def test_stale_delisted_returns_rejected():
    h,c,r = samples()
    r.loc[0, 'TR.TOTALRETURN.DATE'] = pd.Timestamp('2025-12-31')
    with pytest.raises(ValueError, match='Stale return'):
        normalize(h,c,r,'X')
