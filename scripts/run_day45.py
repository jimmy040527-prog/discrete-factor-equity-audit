"""Resume completed Day4/5 outputs only after verifying configuration and input hashes."""
from pathlib import Path
import hashlib,json,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    for day,command in [(4,['-m','training.train_anchor']),(5,['scripts/run_day5.py'])]:
        cfg=json.loads((ROOT/f'configs/day{day}.json').read_text());out=ROOT/cfg['output_dir']
        if out.exists():
            if not (out/'summary.json').exists():raise RuntimeError(f'Day{day} incomplete output; inspect before resuming')
            if json.loads((out/'config.json').read_text())!=cfg:raise RuntimeError('Config changed; use fresh output directory')
            if day==4:
                expected=[(ROOT/cfg['data_dir']/'windows.npz',out/'data_sha256.txt'),(ROOT/cfg['pretrained'],out/'pretrained_sha256.txt')]
                for source,record in expected:
                    if sha(source)!=record.read_text().strip():raise RuntimeError('Day4 input changed')
            else:
                for source,digest in json.loads((out/'input_hashes.json').read_text()).items():
                    if sha(ROOT/source)!=digest:raise RuntimeError('Day5 input changed')
            print(f'Day{day}: verified saved result; skipped rerun',flush=True)
        else:subprocess.run([sys.executable,*command],cwd=ROOT,check=True)
if __name__=='__main__':main()
