"""Build a code-and-aggregate-results archive, never vendor data or fitted weights."""
from pathlib import Path
import hashlib,json,re,shutil,subprocess,tempfile,zipfile
ROOT=Path(__file__).resolve().parents[1]


def main():
    out=ROOT/'exports';out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='decision-vq-public-') as temp:
        package=Path(temp)/'decision-vq-study';package.mkdir()
        candidates=[]
        for dirname in ['models','training','portfolio','scripts','configs','tests']:
            candidates.extend(p for p in (ROOT/dirname).rglob('*') if p.is_file() and p.suffix in ['.py','.json'])
        candidates.extend(ROOT.glob('requirements*.txt'))
        for name in ['rolling_audit_protocol.txt','continuous_control_protocol.txt','novelty_boundary.txt']:
            candidates.append(ROOT/'notes'/name)
        candidates.extend(p for p in (ROOT/'research/frozen_gru_vq').rglob('*') if p.is_file() and p.suffix in ['.md','.txt','.csv','.png'])
        secret=re.compile(r'''(?i)(?<![a-z0-9_])['"]?(password|api[_-]?key|app[_-]?key|access[_-]?token|client[_-]?secret)['"]?\s*[:=]\s*['"]([^'"]{8,})['"]''')
        credential=re.compile(r'(?:gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})')
        for path in candidates:
            relative=path.relative_to(ROOT)
            if '__pycache__' in path.parts:continue
            if path.suffix!='.png':
                text=path.read_text()
                if credential.search(text):raise ValueError(f'Credential-like literal in {relative}; no value printed')
                for key,value in secret.findall(text):
                    placeholder=any(word in value.lower() for word in ['example','placeholder','your_','dummy','lseg_app_key','change_me']) or value.isidentifier() and value.isupper()
                    if not placeholder:raise ValueError(f'Potential credential literal in {relative}; no value printed')
            target=package/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        shutil.copyfile(ROOT/'README.github.md',package/'README.md')
        (package/'.gitignore').write_text('data/\noutputs/\n.local/\nexports/\n.env\n.env.*\n__pycache__/\n*.pyc\n*.pt\n*.npz\n*.pkl\n')
        for path in package.rglob('*'):
            if path.is_file() and path.suffix in ['.pt','.pkl','.npz','.ckpt']:raise AssertionError('Private model/data in public archive')
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        files={str(p.relative_to(package)):hashlib.sha256(p.read_bytes()).hexdigest() for p in package.rglob('*') if p.is_file()}
        (package/'BUNDLE_MANIFEST.json').write_text(json.dumps(dict(source_commit=commit,files=files,vendor_data_included=False,fitted_weights_included=False,credential_scan='no detected literals; allowlist export'),indent=2))
        path=out/'decision-vq-study.zip'
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as archive:
            for file in sorted(package.rglob('*')):
                if file.is_file():archive.write(file,file.relative_to(Path(temp)))
        print('Shareable archive:',path);print('Files:',len(files),'| licensed datasets:0 | fitted weights:0 | remote upload: no')
if __name__=='__main__':main()
