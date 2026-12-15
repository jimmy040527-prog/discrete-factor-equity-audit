"""Repeatable Day 3 data + baseline + VQ development workflow. No Day 4 code."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable,*args],cwd=ROOT,check=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--download',action='store_true',help='Resume/validate the 50-security download; needs signed-in Workspace')
    parser.add_argument('--skip-training',action='store_true')
    args=parser.parse_args()
    cfg=json.loads((ROOT/'configs/lseg_research.json').read_text())
    raw=ROOT/cfg['raw_dir'];data=ROOT/cfg['output_dir']
    if args.download:run('-m','scripts.download_lseg_research')
    if not (raw/'manifest.json').exists() or json.loads((raw/'manifest.json').read_text())['status']!='download_complete':
        raise RuntimeError('Run again with --download while Workspace is signed in')
    if (data/'summary.json').exists():
        if json.loads((data/'config_snapshot.json').read_text())!=cfg:raise RuntimeError('Dataset configuration changed; choose a new output_dir')
        summary=json.loads((data/'summary.json').read_text())
        for sid,value in summary['source_hashes'].items():
            if hashlib.sha256((raw/sid/'panel.csv').read_bytes()).hexdigest()!=value:raise RuntimeError('Source changed; rebuild into a new output_dir')
        if json.loads((data/'event_ledger.json').read_text())!=json.loads((ROOT/cfg['events']).read_text()):raise RuntimeError('Event ledger changed; rebuild dataset')
    else:run('-m','scripts.prepare_lseg_research')
    if not args.skip_training:
        digest=hashlib.sha256((data/'windows.npz').read_bytes()).hexdigest()
        for config,module in [('configs/gru_lseg.json','training.train_gru'),('configs/gru_vq_lseg.json','training.train_gru_vq')]:
            path=ROOT/config;model_cfg=json.loads(path.read_text());out=ROOT/model_cfg['output_dir']
            if (out/'summary.json').exists():
                if (out/'data_sha256.txt').read_text()!=digest or json.loads((out/'config.json').read_text())!=model_cfg:
                    raise RuntimeError('Old run differs from current data/config; use a new output_dir')
                print('Verified completed run:',out,flush=True)
            else:run('-m',module,'--config',str(path))
    print('Day3 workflow complete. Supervised development only; unvalued terminal events still block portfolio evaluation.')


if __name__=='__main__':main()
