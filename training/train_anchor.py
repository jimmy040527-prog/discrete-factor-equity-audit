"""Day4 supervised adaptation smoke/development run; holdout never scored."""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset,DataLoader
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from models.anchored_vq import load_day3


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,default=ROOT/'configs/day4.json');args=parser.parse_args()
    cfg=json.loads(args.config.read_text());out=ROOT/cfg['output_dir']
    if out.exists():raise FileExistsError('Choose a fresh output_dir; no overwrites')
    torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']);torch.set_num_threads(2)
    data=ROOT/cfg['data_dir'];a=np.load(data/'windows.npz');m=pd.read_csv(data/'metadata.csv')
    model,saved=load_day3(ROOT/cfg['pretrained'],cfg['temperature'])
    if saved['features']!=a['features'].tolist():raise ValueError('Pretraining feature mismatch')
    np.testing.assert_allclose(saved['mean'],a['mean']);np.testing.assert_allclose(saved['std'],a['std'])
    reference_before=copy.deepcopy(model.reference.state_dict())
    codebook_before=model.online.vq.codebook.weight.detach().clone()
    def loader(split,shuffle):
        mask=m.split.eq(split).to_numpy()
        return DataLoader(TensorDataset(torch.from_numpy(a['X'][mask]),torch.from_numpy(a['y'][mask]).reshape(-1,1)),batch_size=cfg['batch_size'] if shuffle else 512,shuffle=shuffle)
    train,valid=loader('train',True),loader('valid',False)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    history=[];best=None;best_mse=float('inf');stale=0;best_epoch=0
    for epoch in range(1,cfg['max_epochs']+1):
        model.train();totals=np.zeros(3);n=0
        for x,y in train:
            opt.zero_grad();r=model(x)
            mse=(r['prediction']-y).square().mean();loss=mse+cfg['anchor_weight']*r['anchor_kl']
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],cfg['gradient_clip'],error_if_nonfinite=True);opt.step()
            totals+=np.array([mse.item(),r['anchor_kl'].item(),r['assignment_agreement'].item()])*len(x);n+=len(x)
        model.eval();vm=vk=agree=0.;nv=0
        with torch.no_grad():
            for x,y in valid:
                r=model(x);vm+=(r['prediction']-y).square().sum().item();vk+=r['anchor_kl'].item()*len(x);agree+=r['assignment_agreement'].item()*len(x);nv+=len(x)
        row=dict(epoch=epoch,train_mse=totals[0]/n,train_anchor_kl=totals[1]/n,train_assignment_agreement=totals[2]/n,valid_mse=vm/nv,valid_anchor_kl=vk/nv,valid_assignment_agreement=agree/nv)
        history.append(row);print(json.dumps(row),flush=True)
        if row['valid_mse']<best_mse:
            best_mse=row['valid_mse'];best=copy.deepcopy(model.state_dict());best_epoch=epoch;stale=0
        else:stale+=1
        if stale>=cfg['patience']:break
    model.load_state_dict(best)
    assert all(torch.equal(value,model.reference.state_dict()[name]) for name,value in reference_before.items())
    assert torch.equal(codebook_before,model.online.vq.codebook.weight)
    assert all(p.grad is None for p in model.reference.parameters())
    model.eval();predictions=[];codes=[];refs=[]
    with torch.no_grad():
        for x,_ in valid:
            r=model(x);predictions.extend(r['prediction'].ravel().tolist());codes.extend(r['indices'].tolist());refs.extend(r['reference_indices'].tolist())
    result=m.loc[m.split.eq('valid'),['decision_date','entry_date','exit_date','permno']].copy()
    result['prediction']=predictions;result['code_index']=codes;result['reference_code_index']=refs
    counts=np.bincount(codes,minlength=saved['num_codes'])
    out.mkdir(parents=True)
    pd.DataFrame(history).to_csv(out/'history.csv',index=False);result.to_csv(out/'validation_predictions.csv',index=False)
    pd.DataFrame({'code_index':range(saved['num_codes']),'count':counts}).to_csv(out/'code_usage.csv',index=False)
    selection=next(row for row in history if row['epoch']==best_epoch)
    summary={**selection,'best_epoch':best_epoch,'reference_unchanged':True,'codebook_unchanged':True,'validation_active_codes':int((counts>0).sum()),'evaluation_scored':False,'purpose':'supervised adaptation check; decision-focused training comes later'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'config.json').write_text(json.dumps(cfg,indent=2))
    (out/'data_sha256.txt').write_text(hashlib.sha256((data/'windows.npz').read_bytes()).hexdigest())
    (out/'pretrained_sha256.txt').write_text(hashlib.sha256((ROOT/cfg['pretrained']).read_bytes()).hexdigest())
    torch.save({'state_dict':best,'pretrained_metadata':{k:v for k,v in saved.items() if k!='state_dict'},'temperature':cfg['temperature'],'best_epoch':best_epoch},out/'best_anchor.pt')
    torch.save(model.reference.state_dict(),out/'frozen_reference.pt')
    print(json.dumps(summary,indent=2));print('Saved:',out)


if __name__=='__main__':main()
