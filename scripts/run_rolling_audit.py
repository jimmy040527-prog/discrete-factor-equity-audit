"""Verify saved nested audit, or explicitly run/resume all locked experiments."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--train',action='store_true');args=p.parse_args()
    cfg=json.loads((ROOT/'configs/rolling_audit.json').read_text());out=ROOT/cfg['output_dir']
    if args.train:
        subprocess.run([sys.executable,'-m','training.run_rolling_audit'],cwd=ROOT,check=True)
        subprocess.run([sys.executable,'scripts/report_rolling_audit.py'],cwd=ROOT,check=True)
    for manifest in ['input_hashes.json','workflow_hashes.json','artifact_hashes.json']:
        for name,digest in json.loads((out/manifest).read_text()).items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError(f'Inputs/code/results changed: {name}')
    report=json.loads((out/'verification.json').read_text())
    if report['evaluation_scored'] or report['pair_count']!=12:raise ValueError('Audit scope changed')
    subprocess.run([sys.executable,'-m','pytest','tests/test_rolling_data.py','tests/test_rolling_report.py','-q','-p','no:cacheprovider'],cwd=ROOT,check=True)
    print('Verified all 12 rolling pairs and source/result hashes; holdout remains unscored.')
if __name__=='__main__':main()
