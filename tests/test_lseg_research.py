from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.prepare_lseg_research import assign_split,blocked_event,fit_scaler,features
from scripts.map_lseg_universe import cusip9


def test_cusip_checksum_and_share_classes():
    assert cusip9('03783310')=='037833100'
    assert cusip9('08467010')=='084670108'
    assert cusip9('08467070')=='084670702'


def test_splits_and_terminal_exclusions():
    cfg={'train_end_exclusive':'2022-01-01','validation_end_exclusive':'2025-01-01'}
    for decision,exit_date,expected in [('2021-12-28','2022-01-05','purged'),('2024-12-30','2025-01-08','purged'),('2023-01-03','2023-01-11','valid'),('2025-01-02','2025-01-10','evaluation')]:
        assert assign_split(pd.Timestamp(decision),pd.Timestamp(exit_date),cfg)==expected
    event={'permno':1,'status':'terminal_valuation_unresolved','effective_date':'2019-11-20'}
    assert blocked_event(1,pd.Timestamp('2019-11-18'),pd.Timestamp('2019-11-25'),[event])==event
    assert blocked_event(2,pd.Timestamp('2019-11-18'),pd.Timestamp('2019-11-25'),[event]) is None
    # A known future event cannot remove a stock's entire pre-event history.
    assert blocked_event(1,pd.Timestamp('2019-01-02'),pd.Timestamp('2019-01-10'),[event]) is None


def test_scaler_does_not_fit_validation_or_evaluation():
    x=np.arange(4*20*8,dtype=float).reshape(4,20,8)
    mask=np.array([True,True,False,False])
    mean,std=fit_scaler(x,mask)
    x[~mask]=1e10
    mean2,std2=fit_scaler(x,mask)
    np.testing.assert_array_equal(mean,mean2);np.testing.assert_array_equal(std,std2)


def test_feature_causality_and_split_volume():
    dates=pd.bdate_range('2020-01-01',periods=70)
    price=np.linspace(100,110,70);factor=np.where(np.arange(70)<40,4.,1.)
    g=pd.DataFrame({'open':price*factor*.99,'high':price*factor*1.01,'low':price*factor*.98,'close':price*factor,'volume':1000/factor,'cch_volume':1000.,'adjusted_close':price,'ret':pd.Series(price).pct_change().to_numpy()},index=dates)
    f=features(g)
    assert f.volume_relative.iloc[40]==0
    assert abs(f.price_return_adjusted.iloc[40])<.01
    changed=g.copy();changed.iloc[60:]=changed.iloc[60:]*2
    pd.testing.assert_frame_equal(f.iloc[:60],features(changed).iloc[:60])
