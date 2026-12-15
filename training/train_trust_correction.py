"""One conservative secondary trial: frozen GRU, small penalized decision correction."""
from pathlib import Path
import sys,json,copy,hashlib
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.residual_vq import ResidualVQGRU,load_pretrained_gru
from portfolio.optimizer import CostAwarePortfolio
from portfolio.ledger import drift,execute
from training.train_decision import ResearchData,validation
from training.train_residual_trial import prediction_metrics,save_tables
from scripts.finalize_day7 import audit_saved_ledger


def train_episode(model,ep,data,cfg,opt,strength):
    layer=CostAwarePortfolio(len(ep[0]['ids']),cfg['max_weight'],cfg['risk_aversion'],cfg['buy_cost'],cfg['sell_cost'])
    last=torch.zeros(len(ep[0]['ids']),dtype=torch.double);entry=None;losses=[];penalties=[]
    for i,item in enumerate(ep):
        if entry is None:prior=last;execution=last
        else:
            known,_=data.returns_after(item['ids'],entry,item['date']);prior,_=drift(last,known)
            realized,_=data.returns_after(item['ids'],entry,item['entry']);execution,_=drift(last,realized)
        r=model(item['x']);w=layer(r['prediction'].flatten(),item['root'],prior)
        trade=execute(execution,w,cfg['buy_cost'],cfg['sell_cost']);factor=trade['nav_factor']*(1+w@item['y'])
        if i==len(ep)-1:factor=factor*(1-cfg['sell_cost'])
        decision=-torch.log(factor);penalty=strength*r['correction'].square().mean();loss=decision+penalty
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.correction.parameters(),1.,error_if_nonfinite=True);opt.step()
        losses.append(float(decision.detach()));penalties.append(float(penalty.detach()));last=w.detach();entry=item['entry']
    return dict(train_decision_loss=float(np.mean(losses)),train_prediction_penalty=float(np.mean(penalties)))


def main():
    torch.set_num_threads(2);cfg=json.loads((ROOT/'configs/residual_trial.json').read_text());out=ROOT/cfg['output_dir'];dest=out/'frozen_trust1000'
    strength=1000.;seed=42;dest.mkdir(exist_ok=True)
    inputs=[Path(__file__),ROOT/'models/residual_vq.py',ROOT/cfg['checkpoint'],out/'codebook_s42.npz',ROOT/'configs/residual_trial.json']
    hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs}
    if (dest/'summary.json').exists():
        if json.loads((dest/'input_hashes.json').read_text())!=hashes:raise ValueError('Inputs changed')
        print((dest/'summary.json').read_text());return
    data=ResearchData(ROOT/cfg['data_dir']);base,saved=load_pretrained_gru(ROOT/cfg['checkpoint']);book=np.load(out/'codebook_s42.npz')
    model=ResidualVQGRU(base,torch.from_numpy(book['centers']),torch.from_numpy(book['mean']),torch.from_numpy(book['std']),True);model.base.requires_grad_(False)
    before=copy.deepcopy(model.state_dict());opt=torch.optim.AdamW(model.correction.parameters(),lr=cfg['learning_rate'],weight_decay=0)
    vm,*_=validation(model,data,cfg,anchor_weight=0);vm.update(prediction_metrics(model,data));history=[dict(epoch=0,**vm)]
    best=vm['net_return'];best_epoch=0;best_state=copy.deepcopy(model.state_dict())
    for epoch in range(1,cfg['epochs']+1):
        model.train();train=[train_episode(model,ep,data,cfg,opt,strength) for ep in data.cache['train']]
        vm,*_=validation(model,data,cfg,anchor_weight=0);vm.update(prediction_metrics(model,data))
        row=dict(epoch=epoch,**{key:float(np.mean([r[key] for r in train])) for key in train[0]},**vm);history.append(row)
        print('frozen_trust1000',json.dumps(row),flush=True)
        if vm['net_return']>best:best=vm['net_return'];best_epoch=epoch;best_state=copy.deepcopy(model.state_dict())
    for key,value in before.items():
        if key!='correction.weight' and not torch.equal(value,model.state_dict()[key]):raise AssertionError('Frozen value changed')
    torch.save(dict(state_dict=model.state_dict(),pretrained=saved,seed=seed,use_residual=True,method='frozen_trust',strength=strength),dest/'final.pt')
    final_metrics=history[-1];model.load_state_dict(best_state)
    vm,curve,trades,weights=validation(model,data,cfg,anchor_weight=0,record=True);vm.update(prediction_metrics(model,data));save_tables(dest,curve,trades,weights)
    audit_saved_ledger(dest,data.panel,cfg['buy_cost'],cfg['sell_cost'])
    torch.save(dict(state_dict=model.state_dict(),pretrained=saved,seed=seed,use_residual=True,method='frozen_trust',strength=strength,best_epoch=best_epoch),dest/'best.pt')
    pd.DataFrame(history).to_csv(dest/'history.csv',index=False)
    summary=dict(variant='frozen_trust1000',codebook_seed=seed,best_epoch=best_epoch,strength=strength,
                 method='Frozen GRU + decision loss + 1000 times mean squared forecast correction',
                 evaluation_scored=False,**vm,final_epoch_metrics=final_metrics)
    (dest/'input_hashes.json').write_text(json.dumps(hashes,indent=2));(dest/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
