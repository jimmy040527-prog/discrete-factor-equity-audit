"""Run/resume new trials explicitly, or verify cached artifacts without retraining."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
def run(*args):subprocess.run([sys.executable,*args],cwd=ROOT,check=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--train',action='store_true');a=p.parse_args()
    cfg=json.loads((ROOT/'configs/residual_trial.json').read_text());out=ROOT/cfg['output_dir']
    if (out/'code_hashes.json').exists():
        for name,digest in json.loads((out/'code_hashes.json').read_text()).items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError(f'Code changed, use a fresh output directory: {name}')
    if a.train:
        run('-m','training.train_residual_trial');run('scripts/try_frozen_residual.py');run('-m','training.train_trust_correction');run('scripts/report_residual_trial.py')
    for file in ['input_hashes.json','artifact_hashes.json','code_hashes.json']:
        for name,digest in json.loads((out/file).read_text()).items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError(f'Input/result changed: {name}')
    report=json.loads((out/'verification.json').read_text())
    if report['evaluation_scored']:raise ValueError('Unexpected holdout scoring')
    run('-m','pytest','tests/test_residual_vq.py','-q','-p','no:cacheprovider')
    print('Residual trials verified; read outputs/residual_trial_v1/results.txt. Original model preserved.')
if __name__=='__main__':main()
