"""Small, sequential Desktop API downloads with explicit fields and audit files."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import numpy as np
import pandas as pd
import lseg.data as ld
from lseg.data.session import desktop

ROOT = Path(__file__).resolve().parents[1]
OHLCV = ['OPEN_PRC', 'HIGH_1', 'LOW_1', 'TRDPRC_1', 'ACVOL_UNS']
CLOSE_FIELDS = ['TR.ClosePrice.Date', 'TR.ClosePrice(Adjusted=0)', 'TR.ClosePrice(Adjusted=1)']
RETURN_FIELDS = ['TR.TotalReturn.CalcDate', 'TR.TotalReturn.Date', 'TR.TotalReturn']


def dated_table(frame, fields, names):
    """Normalize NAME headers; reject missing schema or duplicate dates."""
    frame = frame.rename(columns={c: str(c).upper() for c in frame.columns})
    fields = [f.upper() for f in fields]
    expected = ['INSTRUMENT'] + fields
    if not set(expected).issubset(frame.columns):
        raise ValueError(f'Unexpected response columns: {list(frame.columns)}')
    result = frame[fields].copy()
    result.columns = names
    result['date'] = pd.to_datetime(result.date, utc=True).dt.tz_convert(None).dt.normalize()
    if result.date.isna().any() or result.date.duplicated().any():
        raise ValueError('Invalid or duplicate source dates')
    return result.set_index('date').sort_index()


def normalize(history, closes, returns, ric):
    if not set(OHLCV).issubset(history.columns):
        raise ValueError('Missing OHLCV response fields')
    h = history[OHLCV].copy()
    h.columns = ['open', 'high', 'low', 'close', 'volume']
    h.index = pd.to_datetime(h.index, utc=True).tz_convert(None).normalize()
    h.index.name = 'date'
    if h.index.duplicated().any():
        raise ValueError('Duplicate history dates')
    c = dated_table(closes, CLOSE_FIELDS, ['date', 'raw_close', 'adjusted_close'])
    r = dated_table(returns, RETURN_FIELDS, ['date', 'source_date', 'ret'])
    source_dates = pd.to_datetime(r.source_date, utc=True).dt.tz_convert(None).dt.normalize()
    if source_dates.isna().any() or not (source_dates.to_numpy() == r.index.to_numpy()).all():
        raise ValueError('Stale return: source date differs from calculation date; terminal handling required')
    r = r.drop(columns='source_date')
    c = c.apply(pd.to_numeric, errors='coerce')
    r['ret'] = pd.to_numeric(r.ret, errors='coerce') / 100
    # Keep the warm-up boundary NaN; never turn missing returns into zero.
    c['price_return_adjusted'] = c.adjusted_close.pct_change(fill_method=None)
    panel = h.join(c).join(r).sort_index()
    panel['ric'] = ric
    return panel


def quality(panel):
    numeric = panel.drop(columns='ric').astype(float)
    values = numeric.to_numpy()
    return {
        'rows': len(panel), 'first': str(panel.index.min().date()),
        'last': str(panel.index.max().date()),
        'missing': {k: int(v) for k, v in numeric.isna().sum().items()},
        'infinite_values': int(np.isinf(values).sum()),
        'nonpositive_prices': int((numeric[['open','high','low','close','raw_close','adjusted_close']] <= 0).any(axis=1).sum()),
        'negative_volume': int((numeric.volume < 0).sum()),
        'ohlc_invalid': int(((numeric.high < numeric[['open','low','close']].max(axis=1)) | (numeric.low > numeric[['open','high','close']].min(axis=1))).sum()),
        'raw_close_max_difference': float((numeric.close - numeric.raw_close).abs().max()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=ROOT/'configs/lseg_sample.json')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if pd.Timestamp(cfg['request_start']) >= pd.Timestamp(cfg['panel_start']) or pd.Timestamp(cfg['panel_start']) > pd.Timestamp(cfg['end']):
        raise ValueError('Need request_start < panel_start <= end')
    if len(set(cfg['rics'])) != len(cfg['rics']) or not cfg['rics']:
        raise ValueError('Empty or duplicate RIC list')
    if any(not re.fullmatch(r'[A-Za-z0-9._^=-]+', ric) for ric in cfg['rics']):
        raise ValueError('Invalid filename characters in RIC')
    out = ROOT/(args.output or Path(cfg['output_dir'])/pd.Timestamp.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    (out/'config.json').write_text(json.dumps(cfg, indent=2))
    session = desktop.Definition(app_key=os.environ.get('LSEG_APP_KEY')).get_session()
    panels, reports = [], []
    try:
        session.open()
        ld.session.set_default(session)
        for ric in cfg['rics']:
            params = {'SDate': cfg['request_start'], 'EDate': cfg['end'], 'Frq':'D'}
            history = ld.get_history(universe=ric, fields=OHLCV, interval='1D', start=cfg['request_start'], end=cfg['end'], adjustments=['unadjusted'])
            cch = ld.get_history(universe=ric, fields=OHLCV, interval='1D', start=cfg['request_start'], end=cfg['end'], adjustments=['CCH'])
            closes = ld.get_data(universe=[ric], fields=CLOSE_FIELDS, parameters=params, header_type=ld.HeaderType.NAME)
            returns = ld.get_data(universe=[ric], fields=RETURN_FIELDS, parameters=params, header_type=ld.HeaderType.NAME)
            for name, frame in [('ohlcv',history),('ohlcv_cch',cch),('closes',closes),('returns',returns)]:
                frame.to_csv(out/f'{ric}_{name}_original.csv', index=True)
            panel = normalize(history, closes, returns, ric)
            adjusted = cch[OHLCV].astype(float).copy()
            adjusted.columns = ['cch_open','cch_high','cch_low','cch_close','cch_volume']
            adjusted.index = pd.to_datetime(adjusted.index, utc=True).tz_convert(None).normalize()
            if adjusted.index.duplicated().any():
                raise ValueError('Duplicate CCH dates')
            panel = panel.join(adjusted)
            factors = panel.cch_close / panel.close
            positive_volume = panel.volume > 0
            if not np.allclose((factors * panel.cch_volume / panel.volume)[positive_volume], 1, rtol=2e-5):
                raise ValueError('Nonreciprocal CCH price/volume factors')
            for field in ['open','high','low']:
                if not np.allclose(panel['cch_'+field] / panel[field], factors, rtol=2e-5):
                    raise ValueError('Inconsistent CCH OHLC factors')
            panel.to_csv(out/f'{ric}_with_warmup.csv')
            panel = panel.loc[cfg['panel_start']:cfg['end']]
            if panel.empty:
                raise ValueError('Empty panel: '+ric)
            report = {'ric':ric, **quality(panel)}
            reports.append(report)
            (out/'quality.json').write_text(json.dumps(reports,indent=2))
            if any(report['missing'].values()) or any(report[k] for k in ['infinite_values','nonpositive_prices','negative_volume','ohlc_invalid']) or report['raw_close_max_difference'] > 1e-6:
                raise ValueError('Quality check failed: '+ric+'; inspect quality.json')
            panels.append(panel.reset_index())
            print(ric, 'OK:', len(panel), 'rows', flush=True)
    finally:
        session.close()
    result = pd.concat(panels, ignore_index=True)
    result.to_csv(out/'daily_panel.csv',index=False)
    dates = [set(p.date) for p in panels]
    manifest = {'status':'complete','rows':len(result), 'identical_observed_date_sets':all(d == dates[0] for d in dates),
                'ret_units':'decimal: TR.TotalReturn / 100', 'ohlcv_adjustments':['unadjusted'], 'cch_fields_adjustments':['CCH'],
                'price_return_adjusted':'TR.ClosePrice(Adjusted=1) pct_change; not certified CRSP retx equivalent',
                'model_ready':False,'limits':['Selected sample only; not historical universe','Exchange calendar and corporate action volume audit pending','No terminal proceeds or CRSP identifier mapping','No training or evaluation performed'],
                'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.glob('*.csv'))}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Saved:',out)


if __name__ == '__main__':
    main()
