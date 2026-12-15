"""Check timing, causal features, scaling, and independently reconstructed labels."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from prepare_data import make_features


def load():
    cfg = json.loads((ROOT / 'configs/base.json').read_text())
    out = ROOT / cfg['output_dir']
    a = np.load(out / 'windows.npz')
    m = pd.read_csv(out / 'metadata.csv', parse_dates=['decision_date', 'entry_date', 'first_return_date', 'exit_date'])
    return cfg, out, a, m


def test_timing_splits_and_scaling():
    cfg, out, a, m = load()
    assert (m.decision_date < m.entry_date).all()
    assert (m.entry_date < m.first_return_date).all()
    assert (m.first_return_date <= m.exit_date).all()
    schedule = m[['decision_date', 'entry_date', 'exit_date']].drop_duplicates().sort_values('decision_date')
    assert np.array_equal(schedule.exit_date.to_numpy()[:-1], schedule.entry_date.to_numpy()[1:])
    assert (m.loc[m.split == 'train', 'exit_date'] < pd.Timestamp(cfg['train_end_exclusive'])).all()
    assert (m.loc[m.split == 'valid', 'exit_date'] < pd.Timestamp(cfg['validation_end_exclusive'])).all()
    x = a['X']; assert np.isfinite(x).all() and np.isfinite(a['y']).all()
    xt = x[m.split.eq('train').to_numpy()]
    # Accumulate in float64: float32 reduction over many windows loses precision.
    np.testing.assert_allclose(xt.mean(axis=(0, 1), dtype=np.float64), 0, atol=2e-7)
    np.testing.assert_allclose(xt.std(axis=(0, 1), dtype=np.float64), 1, atol=2e-7)


def test_labels_and_network():
    cfg, out, a, m = load()
    daily = pd.read_csv(out / 'daily_return_panel.csv', parse_dates=['date'])
    sample = list(np.linspace(0, len(m)-1, 25, dtype=int))
    # Include observations surrounding the known terminal payoff.
    sample += list(m.index[(m.permno == 11552) & (m.decision_date > '2019-10-01') & (m.decision_date < '2019-11-20')])
    for j in sample:
        row = m.iloc[j]
        r = daily.loc[(daily.permno == row.permno) & (daily.date > row.entry_date) & (daily.date <= row.exit_date), 'return_total']
        assert len(r) == cfg['holding_sessions']
        np.testing.assert_allclose(a['y'][j], np.prod(1+r.to_numpy())-1, atol=1e-7)
    first = m.decision_date.min()
    x = torch.from_numpy(a['X'][m.decision_date.eq(first).to_numpy()])
    model = nn.Sequential(nn.Flatten(), nn.Linear(160, 32), nn.ReLU(), nn.Linear(32, 1))
    y = model(x)
    assert y.shape == (len(x), 1) and torch.isfinite(y).all()


def test_features_do_not_use_future():
    cfg, _, _, _ = load()
    df = pd.read_csv(ROOT / cfg['raw_dir'] / 'daily.csv', parse_dates=['date'])
    g = df[df.permno == 14593].set_index('date').sort_index().iloc[:100].copy()
    baseline = make_features(g)
    changed = g.copy()
    changed.iloc[70:, changed.columns.get_loc('ret')] = 0.5
    changed.iloc[70:, changed.columns.get_loc('retx')] = 0.5
    changed.iloc[70:, changed.columns.get_loc('vol')] *= 10
    changed.iloc[70:, changed.columns.get_loc('prc')] *= 2
    pd.testing.assert_frame_equal(baseline.iloc[:70], make_features(changed).iloc[:70])
