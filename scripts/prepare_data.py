"""Day 1: lagged execution, non-overlapping holding periods, train-only scaling."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

FEATURES = ['ret', 'retx', 'intraday', 'range', 'log_dollar_volume',
            'volume_relative', 'momentum_5', 'volatility_20']
ROOT = Path(__file__).resolve().parents[1]


def make_features(g):
    """Every feature at t uses observations at or before t."""
    g = g.copy()
    valid = (g[['prc', 'openprc', 'bidlo', 'askhi']] > 0).all(axis=1)
    g['intraday'] = (g.prc / g.openprc - 1).where(valid)
    g['range'] = ((g.askhi - g.bidlo) / g.prc).where(valid & (g.askhi >= g.bidlo))
    g['log_dollar_volume'] = np.log1p((g.prc.abs() * g.vol).where(g.vol >= 0))
    v = (g.vol * g.cfacshr).where((g.vol >= 0) & (g.cfacshr > 0))
    g['volume_relative'] = v / v.rolling(20).mean().replace(0, np.nan) - 1
    g['momentum_5'] = (1 + g.retx).rolling(5).apply(np.prod, raw=True) - 1
    g['volatility_20'] = g.ret.rolling(20).std()
    return g[FEATURES]


def partition(meta, cfg):
    split = np.full(len(meta), 'purged', dtype=object)
    b1, b2 = pd.Timestamp(cfg['train_end_exclusive']), pd.Timestamp(cfg['validation_end_exclusive'])
    split[(meta.decision_date < b1) & (meta.exit_date < b1)] = 'train'
    split[(meta.decision_date >= b1) & (meta.decision_date < b2) & (meta.exit_date < b2)] = 'valid'
    split[meta.decision_date >= b2] = 'evaluation'
    return split


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(cfg, root=ROOT):
    raw_dir, out = root / cfg['raw_dir'], root / cfg['output_dir']
    source = ['daily.csv', 'universe.csv', 'delistings.csv']
    hashes = {name: file_hash(raw_dir / name) for name in source}
    daily = pd.read_csv(raw_dir / 'daily.csv', parse_dates=['date'])
    universe = pd.read_csv(raw_dir / 'universe.csv', parse_dates=['selection_date'])
    events = pd.read_csv(raw_dir / 'delistings.csv', parse_dates=['dlstdt'])
    if daily.duplicated(['permno', 'date']).any():
        raise ValueError('Duplicate PERMNO-date records')
    if set(daily.permno) != set(universe.permno):
        raise ValueError('Universe and observations disagree')
    if universe.selection_date.max() >= pd.Timestamp(cfg['research_start']):
        raise ValueError('Universe selection must precede research start')
    numeric = ['prc', 'openprc', 'bidlo', 'askhi', 'vol', 'ret', 'retx', 'cfacshr']
    for col in numeric:
        daily[col] = pd.to_numeric(daily[col], errors='coerce')
    calendar = pd.DatetimeIndex(sorted(daily.date.unique()))
    terminals = events[~events.dlstcd.isin([100, 150, 160, 170])].set_index('permno')
    if terminals.index.duplicated().any():
        raise ValueError('Multiple terminal events need manual handling')
    first = int(calendar.searchsorted(pd.Timestamp(cfg['research_start'])))
    L, H, stride = cfg['lookback'], cfg['holding_sessions'], cfg['rebalance_stride']
    if stride != H:
        raise ValueError('v1 requires non-overlapping, consecutive holding intervals')
    schedule = [t for t in range(first, len(calendar) - H - 1, stride)
                if calendar[t + H + 1] <= pd.Timestamp(cfg['research_end'])]
    xs, labels, records, audits, panel = [], [], [], [], []
    dropped = {'history': 0, 'future': 0}
    for permno, original in daily.groupby('permno', sort=True):
        g = original.set_index('date').sort_index().reindex(calendar)
        exit_event = None
        if permno in terminals.index:
            event = terminals.loc[permno]
            exit_event = pd.Timestamp(event.dlstdt)
            if exit_event not in calendar or not np.isfinite(g.loc[exit_event, 'ret']):
                raise ValueError('Terminal event date is not aligned with a daily return')
            if not np.isfinite(event.dlret) or not np.isfinite(event.dlretx):
                raise ValueError('Missing terminal payoff; do not assume zero')
            old = float(g.loc[exit_event, 'ret'])
            g.loc[exit_event, 'ret'] = (1 + old) * (1 + event.dlret) - 1
            g.loc[exit_event, 'retx'] = (1 + g.loc[exit_event, 'retx']) * (1 + event.dlretx) - 1
            audits.append({'permno': int(permno), 'date': str(exit_event.date()),
                           'code': int(event.dlstcd), 'daily_ret': old,
                           'dlret': float(event.dlret), 'combined_ret': float(g.loc[exit_event, 'ret'])})
        feature_frame = make_features(g)
        a = feature_frame.to_numpy(float)
        realised = g.ret.copy()
        if exit_event is not None:
            realised.loc[realised.index > exit_event] = cfg['cash_return']
        # Keep a daily audit panel; active_at_close is not a future input.
        p = pd.DataFrame({'date': calendar, 'permno': int(permno),
                          'return_total': realised.to_numpy(),
                          'observed': g.prc.notna().to_numpy()})
        panel.append(p)
        for t in schedule:
            if t < L - 1 or not np.isfinite(g.prc.iloc[t]):
                continue
            if exit_event is not None and calendar[t] >= exit_event:
                continue
            x = a[t-L+1:t+1]
            # Decision after close t; buy at close t+1. First earned return is t+2.
            future = realised.iloc[t+2:t+H+2].to_numpy(float)
            if not np.isfinite(x).all():
                dropped['history'] += 1
                continue
            if len(future) != H or not np.isfinite(future).all() or (future < -1).any():
                dropped['future'] += 1
                continue
            # If a security terminates before the scheduled purchase, allocation stays in cash.
            if exit_event is not None and exit_event <= calendar[t+1]:
                future = np.zeros(H)
            xs.append(x)
            labels.append(np.prod(1 + future) - 1)
            records.append((calendar[t], calendar[t+1], calendar[t+2], calendar[t+H+1], int(permno)))
    meta = pd.DataFrame(records, columns=['decision_date', 'entry_date', 'first_return_date', 'exit_date', 'permno'])
    order = meta.sort_values(['decision_date', 'permno']).index.to_numpy()
    meta = meta.iloc[order].reset_index(drop=True)
    x, y = np.stack(xs)[order], np.asarray(labels, np.float32)[order]
    meta['split'] = partition(meta, cfg)
    train = meta.split.eq('train').to_numpy()
    mean, std = x[train].mean(axis=(0, 1)), x[train].std(axis=(0, 1))
    std = np.where(std < 1e-8, 1, std)
    x = ((x - mean) / std).astype(np.float32)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Non-finite processed data')
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'windows.npz', X=x, y=y, mean=mean, std=std, features=np.asarray(FEATURES))
    meta.to_csv(out / 'metadata.csv', index=False)
    # Daily panel is for risk estimates and independent label verification, not direct future inputs.
    pd.concat(panel, ignore_index=True).to_csv(out / 'daily_return_panel.csv', index=False)
    pd.DataFrame(audits).to_csv(out / 'terminal_audit.csv', index=False)
    quality = {'raw_missing_counts': daily[numeric].isna().sum().astype(int).to_dict(),
               'nonpositive_close': int((daily.prc <= 0).sum()),
               'negative_volume': int((daily.vol < 0).sum()),
               'returns_below_minus_one': int((daily.ret < -1).sum())}
    (out / 'quality.json').write_text(json.dumps(quality, indent=2))
    summary = {'shape': list(x.shape), 'splits': meta.split.value_counts().to_dict(),
               'decision_dates': int(meta.decision_date.nunique()),
               'date_example': meta.iloc[0].astype(str).to_dict(), 'dropped': dropped,
               'terminal_events': audits, 'source_sha256': hashes,
               'evaluation_status': cfg['evaluation_status'], 'calendar_status': cfg['calendar_status'],
               'assumptions': ['Fixed historical security universe, not dynamic S&P 500',
                               'Next-session close execution, no intraday fill model',
                               'Terminal payoff treated as cash immediately, then zero cash return',
                               'Terminal before purchase means failed purchase and cash allocation',
                               'Gross labels exclude costs; buy/sell rates are recorded for portfolio stage',
                               'Risk model, turnover ledger, and cost charging are not yet implemented']}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    (out / 'config_snapshot.json').write_text(json.dumps(cfg, indent=2))
    print(json.dumps(summary, indent=2))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/base.json')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    print('Saved to:', build(cfg))
