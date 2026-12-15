"""Conservative secondary trial: freeze GRU; fit one regularized discrete correction."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
from sklearn.linear_model import Ridge
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.residual_vq import ResidualVQGRU,load_pretrained_gru
from training.train_decision import ResearchData,validation
from training.train_residual_trial import prediction_metrics,save_tables
from scripts.finalize_day7 import audit_saved_ledger


def main():
    torch.set_num_threads(2);cfg=json.loads((ROOT/'configs/residual_trial.json').read_text());out=ROOT/cfg['output_dir'];dest=out/'frozen_gru_ridge1000'
    if not (out/'codebook_s42.npz').exists():raise RuntimeError('Fit train-only codebooks first')
    dest.mkdir(exist_ok=True);data=ResearchData(ROOT/cfg['data_dir']);base,saved=load_pretrained_gru(ROOT/cfg['checkpoint']);book=np.load(out/'codebook_s42.npz')
    model=ResidualVQGRU(base,torch.from_numpy(book['centers']),torch.from_numpy(book['mean']),torch.from_numpy(book['std']),True)
    model.base.requires_grad_(False);model.eval();mask=data.meta.split.eq('train').to_numpy();features=[];forecast=[]
    with torch.no_grad():
        for x in torch.from_numpy(data.a['X'][mask]).split(512):
            z=model.base.encoder(x);q,_=model.assign(z);features.append(q.numpy());forecast.append(model.base.head(z).flatten().numpy())
    features=np.concatenate(features);target=data.a['y'][mask].reshape(-1)-np.concatenate(forecast)
    # One chosen shrinkage coefficient, no validation grid or best-alpha search.
    fit=Ridge(alpha=1000.,fit_intercept=False).fit(features,target)
    with torch.no_grad():model.correction.weight.copy_(torch.from_numpy(fit.coef_[None,:]))
    vm,curve,trades,weights=validation(model,data,cfg,anchor_weight=0,record=True);vm.update(prediction_metrics(model,data));save_tables(dest,curve,trades,weights)
    audit=audit_saved_ledger(dest,data.panel,cfg['buy_cost'],cfg['sell_cost'])
    if abs(audit['net_return']-vm['net_return'])>1e-9:raise AssertionError('Independent ledger verification failed')
    torch.save(dict(state_dict=model.state_dict(),pretrained=saved,seed=42,use_residual=True,method='frozen_gru_ridge',ridge_alpha=1000.),dest/'best.pt')
    summary=dict(variant='frozen_gru_ridge1000',codebook_seed=42,train_samples=len(features),ridge_alpha=1000.,
                 method='Train-only MSE ridge on residual labels; frozen base/centers; not decision-focused fitting',
                 evaluation_scored=False,**vm)
    (dest/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
