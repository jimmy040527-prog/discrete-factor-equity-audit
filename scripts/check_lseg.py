"""Read-only LSEG Desktop API check; Workspace must be running and signed in."""
from pathlib import Path
import argparse
import json
import os
import pandas as pd
import lseg.data as ld
from lseg.data.session import desktop

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ric', default='AAPL.O')
    parser.add_argument('--start', default='2026-12-01')
    parser.add_argument('--end', default='2026-12-11')
    args = parser.parse_args()
    # Explicit Desktop session avoids accidentally using a cloud/platform login.
    session = desktop.Definition(app_key=os.environ.get('LSEG_APP_KEY')).get_session()
    try:
        session.open()
        ld.session.set_default(session)
        df = ld.get_history(
            universe=args.ric,
            fields=['OPEN_PRC', 'HIGH_1', 'LOW_1', 'TRDPRC_1', 'ACVOL_UNS'],
            interval='1D', start=args.start, end=args.end,
            adjustments=['unadjusted'],
        )
        if df.empty or df.isna().any().any():
            raise ValueError('Empty response or missing OHLCV fields; inspect permissions and dates.')
        out = ROOT / 'data/raw/lseg_local_check'
        out.mkdir(parents=True, exist_ok=True)
        stamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S_%f')
        path = out / f'{args.ric}_{stamp}.csv'
        df.to_csv(path)
        report = {'ric': args.ric, 'rows': len(df), 'first': str(df.index.min()),
                  'last': str(df.index.max()), 'missing': int(df.isna().sum().sum()),
                  'session': 'workspace desktop', 'adjustments': ['unadjusted'],
                  'saved_to': str(path)}
        path.with_suffix('.json').write_text(json.dumps(report, indent=2))
        print('LOCAL LSEG API OK')
        print(json.dumps(report, indent=2))
        print(df.tail(3).to_string())
    finally:
        session.close()


if __name__ == '__main__':
    main()
