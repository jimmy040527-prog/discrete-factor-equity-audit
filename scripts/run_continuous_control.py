"""Verify the locked paired experiment, or explicitly resume its unchanged protocol."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--train',action='store_true');args=p.parse_args()
    cfg=json.loads((ROOT/'configs/continuous_control.json').read_text());out=ROOT/cfg['output_dir']
    if args.train:subprocess.run([sys.executable,'-m','training.train_continuous_control'],cwd=ROOT,check=True)
    for manifest in ['input_hashes.json','artifact_hashes.json']:
        for name,digest in json.loads((out/manifest).read_text()).items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError(f'Input/protocol/result changed: {name}')
    lock=json.loads((out/'protocol_lock.json').read_text())
    source=ROOT/'notes/continuous_control_protocol.txt'
    if hashlib.sha256(source.read_bytes()).hexdigest()!=lock['protocol_sha256']:raise ValueError('Locked protocol changed')
    report=json.loads((out/'verification.json').read_text())
    if report['parameter_counts']!={'continuous':32,'discrete':32} or report['evaluation_scored']:raise ValueError('Experiment scope changed')
    subprocess.run([sys.executable,'-m','pytest','tests/test_matched_correction.py','-q','-p','no:cacheprovider'],cwd=ROOT,check=True)
    print('Verified fixed-budget paired control, protocol lock and saved artifacts; heldout remains unscored.')
if __name__=='__main__':main()
