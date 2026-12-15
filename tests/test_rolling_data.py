import numpy as np
import pandas as pd
from training.rolling_data import purged_masks,train_scaler


def test_fold_purges_labels_at_both_boundaries_and_excludes_holdout():
    m=pd.DataFrame(dict(decision_date=['2019-12-20','2019-12-30','2020-01-03','2020-12-30','2021-01-04','2021-12-30','2025-01-02'],
                        exit_date=['2019-12-30','2020-01-08','2020-01-13','2021-01-08','2021-01-14','2022-01-10','2025-01-12']))
    masks=purged_masks(m,2021)
    assert np.flatnonzero(masks['train']).tolist()==[0]
    assert np.flatnonzero(masks['valid']).tolist()==[2]
    assert np.flatnonzero(masks['outer']).tolist()==[4]


def test_future_raw_features_cannot_change_training_scaler():
    rng=np.random.default_rng(5);raw=rng.normal(size=(8,20,3));fit=np.arange(8)<4
    before=train_scaler(raw,fit);raw[~fit]=1e12;after=train_scaler(raw,fit)
    np.testing.assert_array_equal(before[0],after[0]);np.testing.assert_array_equal(before[1],after[1])
