"""Download a fixed, historically selected CRSP development universe."""
from pathlib import Path
import json

import pandas as pd
import wrds


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / 'data/raw/crsp_top50_2015'
    out.mkdir(parents=True, exist_ok=True)
    db = wrds.Connection()
    try:
        # Use membership/classification effective at the selection date.
        # EXISTS avoids duplicating observations if name intervals overlap.
        universe = db.raw_sql("""
            SELECT m.permno, m.permco, m.date AS selection_date,
                   ABS(m.prc) AS price, m.shrout,
                   ABS(m.prc) * m.shrout AS market_cap_thousands
            FROM crsp_a_stock.msf AS m
            WHERE m.date = (
                SELECT MAX(date) FROM crsp_a_stock.msf
                WHERE date >= '2015-12-01' AND date <= '2015-12-31'
            )
              AND m.prc IS NOT NULL AND ABS(m.prc) > 0
              AND m.shrout > 0
              AND EXISTS (
                  SELECT 1 FROM crsp_a_stock.stocknames AS n
                  WHERE n.permno = m.permno
                    AND n.namedt <= m.date
                    AND (n.nameenddt >= m.date OR n.nameenddt IS NULL)
                    AND n.shrcd IN (10, 11)
                    AND n.exchcd IN (1, 2, 3)
              )
            ORDER BY market_cap_thousands DESC, m.permno
            LIMIT 50
        """, date_cols=['selection_date'])
        if len(universe) != 50 or universe.permno.duplicated().any():
            raise ValueError('Expected 50 unique securities; inspect selection query.')
        universe.to_csv(out / 'universe.csv', index=False)
        ids = ','.join(str(int(v)) for v in universe.permno)
        # 2015 is warm-up history; the intended research period starts in 2016.
        daily = db.raw_sql(f"""
            SELECT permno, permco, date, openprc, bidlo, askhi, prc,
                   vol, ret, retx, shrout, cfacpr, cfacshr
            FROM crsp_a_stock.dsf
            WHERE permno IN ({ids})
              AND date BETWEEN '2015-01-01' AND '2024-12-31'
            ORDER BY permno, date
        """, date_cols=['date'])
        if daily.empty or daily.duplicated(['permno', 'date']).any():
            raise ValueError('Empty or duplicate daily data.')
        daily.to_csv(out / 'daily.csv', index=False)
        coverage = daily.groupby('permno').agg(
            observations=('date', 'size'), first_date=('date', 'min'), last_date=('date', 'max'))
        coverage.to_csv(out / 'coverage.csv')
        print('\n=== Historical universe ===')
        print(universe.head().to_string(index=False))
        print('\n=== Daily data ===')
        print('Rows:', len(daily), '| Securities:', daily.permno.nunique())
        print('Dates:', daily.date.min(), 'to', daily.date.max())
        # Store delisting events separately. Never assume an absent final return is zero.
        delisting_status = 'not_downloaded'
        try:
            events = db.raw_sql(f"""
                SELECT permno, dlstdt, dlstcd, dlret, dlretx
                FROM crsp_a_stock.dsedelist
                WHERE permno IN ({ids})
                  AND dlstdt BETWEEN '2016-01-01' AND '2024-12-31'
                ORDER BY permno, dlstdt
            """, date_cols=['dlstdt'])
            events.to_csv(out / 'delistings.csv', index=False)
            delisting_status = f'downloaded_{len(events)}_events'
            print('Delisting events:', len(events))
        except Exception as exc:
            print('Delisting download unavailable:', str(exc))
            print('Daily files are saved; resolve delisting data before performance evaluation.')
        manifest = {
            'selection': '50 largest eligible security PERMNOs at December 2015 month-end',
            'universe': 'fixed historical selection; not historical S&P 500 membership',
            'unit': 'security, not company; multiple share classes may be included',
            'warmup_year': 2015, 'research_start': '2016-01-01',
            'research_end': '2024-12-31', 'delistings': delisting_status,
            'price_policy': 'raw CRSP fields preserved; negative price flags not silently removed',
            'limitations': ['No daily readjustment of universe',
                           'Delisting events not yet merged into returns',
                           'No Alpha158/JKP conversion yet',
                           'Calendar, split adjustments and future split boundaries still to be validated']}
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        print('\nSaved to:', out)
        print('Keep securities with early end dates; do not filter for survival to 2024.')
    finally:
        db.close()


if __name__ == '__main__':
    main()
