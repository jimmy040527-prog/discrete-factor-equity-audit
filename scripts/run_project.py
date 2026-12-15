"""One local entry point. Uses cached licensed data; does not call LSEG or score holdout."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
def run(*args):subprocess.run([sys.executable,*args],cwd=ROOT,check=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--train',action='store_true',help='Run/resume development experiments, then audit');args=p.parse_args()
    run('scripts/run_day45.py')
    source=ROOT/'outputs/day6_decision';report=ROOT/'outputs/day7_report'
    if (report/'code_hashes.json').exists():
        for name,digest in json.loads((report/'code_hashes.json').read_text()).items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError(f'Code changed; archive report and choose a fresh experiment output: {name}')
    if args.train:run('-m','training.train_decision');run('scripts/finalize_day7.py')
    if not (report/'verification.json').exists():raise RuntimeError('Run --train once with licensed local data')
    if json.loads((source/'config.json').read_text())!=json.loads((ROOT/'configs/day6.json').read_text()):raise ValueError('Development config changed')
    for filename in ['input_hashes.json']:
        for name,digest in json.loads((source/filename).read_text()).items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError(f'Input changed: {name}')
    for name,digest in json.loads((report/'artifact_hashes.json').read_text()).items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError(f'Result changed: {name}')
    saved=json.loads((report/'verification.json').read_text())
    if hashlib.sha256((ROOT/'outputs/day3_gru_lseg/best_gru.pt').read_bytes()).hexdigest()!=saved['gru_checkpoint_sha256']:raise ValueError('GRU comparator input changed')
    if saved['evaluation_scored'] or saved['full_history_portfolio_ready']:raise ValueError('Unexpected research-scope change')
    run('-m','pytest','tests','-q','-p','no:cacheprovider')
    print('Verified development pipeline and result hashes. Read outputs/day7_report/results.txt. Holdout unscored.')
if __name__=='__main__':main()
