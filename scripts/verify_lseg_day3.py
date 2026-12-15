"""Independent stored-data audit and checkpoint reload; no held-out model scoring."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from models.gru_vq import GRUVQPredictor


def main():
    cfg=json.loads((ROOT/'configs/lseg_research.json').read_text())
    data=ROOT/cfg['output_dir'];raw=ROOT/cfg['raw_dir']
    a=np.load(data/'windows.npz');meta=pd.read_csv(data/'metadata.csv',parse_dates=['decision_date','entry_date','first_return_date','exit_date'])
    calendar=pd.DatetimeIndex(pd.read_csv(raw/'calendar.csv',parse_dates=['date']).date)
    expected=np.empty(len(meta))
    for sid,group in meta.groupby('permno'):
        daily=pd.read_csv(raw/str(sid)/'panel.csv',parse_dates=['date']).set_index('date')
        for row in group.itertuples():
            earned=daily.loc[(daily.index>row.entry_date)&(daily.index<=row.exit_date),'ret'].to_numpy(float)
            assert len(earned)==5 and np.isfinite(earned).all()
            expected[row.Index]=np.prod(1+earned)-1
            t=calendar.get_loc(row.decision_date)
            assert row.entry_date==calendar[t+1] and row.first_return_date==calendar[t+2] and row.exit_date==calendar[t+6]
    np.testing.assert_allclose(a['y'],expected,rtol=1e-6,atol=1e-8)
    train=meta.split.eq('train').to_numpy()
    np.testing.assert_allclose(a['mean'],a['X_raw'][train].astype(float).mean(axis=(0,1)),rtol=1e-6,atol=1e-7)
    np.testing.assert_allclose(a['std'],a['X_raw'][train].astype(float).std(axis=(0,1)),rtol=1e-6,atol=1e-7)
    assert np.isfinite(a['X']).all() and np.isfinite(a['y']).all()
    b1,b2=pd.Timestamp('2022-01-01'),pd.Timestamp('2025-01-01')
    assert (meta.loc[meta.split.eq('train'),'exit_date']<b1).all()
    valid=meta.loc[meta.split.eq('valid')]
    assert (valid.decision_date>=b1).all() and (valid.exit_date<b2).all()
    assert (meta.loc[meta.split.eq('evaluation'),'decision_date']>=b2).all()
    excluded=pd.read_csv(data/'excluded_windows.csv')
    assert len(excluded)==2 and excluded.reason.eq('unvalued_terminal_entitlement').all()
    assert meta.permno.nunique()==50
    checkpoint=ROOT/'outputs/day3_gru_vq_lseg/best_gru_vq.pt'
    saved=torch.load(checkpoint,weights_only=True,map_location='cpu')
    assert saved['features']==a['features'].tolist()
    model=GRUVQPredictor(saved['n_features'],saved['hidden_dim'],saved['num_codes'],saved['commitment_weight'])
    model.load_state_dict(saved['state_dict']);model.eval()
    # Only validation inputs are used for a reload check; evaluation targets stay unscored.
    indices=np.flatnonzero(meta.split.eq('valid').to_numpy())[:3]
    with torch.no_grad():output=model(torch.from_numpy(a['X'][indices]))
    assert output['prediction'].shape==(3,1) and torch.isfinite(output['prediction']).all()
    report={'label_windows_independently_checked':len(meta),'securities':50,'train_only_scaler_verified':True,'timing_and_purging_verified':True,'checkpoint_reload_forward_shape':[3,1],'evaluation_scored':False,'portfolio_ready':False,'excluded_unvalued_event_windows':2}
    (data/'verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
