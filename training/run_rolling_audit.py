"""Nested annual audit with fresh scalers, independently initialized GRUs and codebooks."""
from pathlib import Path
from datetime import datetime,timezone
from types import SimpleNamespace
import argparse,copy,hashlib,json,sys
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader,TensorDataset
from sklearn.cluster import KMeans
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.gru import GRUPredictor
from models.matched_correction import MatchedCorrectionGRU
from training.rolling_data import RollingSource,RollingData
from training.train_decision import run_episode
from training.train_trust_correction import train_episode
from training.train_residual_trial import prediction_metrics,save_tables
from scripts.finalize_day7 import audit_saved_ledger


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_digest(state):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def evaluate(model,fold,cfg,role,record=False):
    model.eval();metrics,curve,trades,weights=run_episode(model,fold.cache[role][0],fold,cfg,anchor_weight=0,record=record)
    metrics.update(prediction_metrics(model,SimpleNamespace(cache={'valid':fold.cache[role]})))
    return metrics,curve,trades,weights


def fit_gru(fold,cfg,seed,dest):
    path=dest/'teacher.pt';summary=dest/'teacher_summary.json'
    if summary.exists():
        saved=torch.load(path,map_location='cpu',weights_only=True);model=GRUPredictor(8,cfg['hidden_dim']);model.load_state_dict(saved['state_dict']);model.eval()
        return model,saved
    torch.manual_seed(seed);np.random.seed(seed);model=GRUPredictor(8,cfg['hidden_dim'])
    initial_hash=tensor_digest(model.state_dict());tr=fold.meta.split.eq('train').to_numpy();va=fold.meta.split.eq('valid').to_numpy()
    x=torch.from_numpy(fold.a['X'][tr]);y=torch.from_numpy(fold.a['y'][tr]).reshape(-1,1)
    vx=torch.from_numpy(fold.a['X'][va]);vy=torch.from_numpy(fold.a['y'][va]).reshape(-1,1)
    gen=torch.Generator().manual_seed(seed)
    loader=DataLoader(TensorDataset(x,y),batch_size=cfg['base_batch_size'],shuffle=True,generator=gen)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['base_learning_rate'],weight_decay=cfg['base_weight_decay'])
    best=float('inf');best_state=None;best_epoch=0;stale=0;history=[]
    for epoch in range(1,cfg['base_max_epochs']+1):
        model.train();total=0.
        for bx,by in loader:
            opt.zero_grad();loss=(model(bx)-by).square().mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite base loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step();total+=loss.item()*len(bx)
        model.eval();error=0.
        with torch.no_grad():
            for start in range(0,len(vx),512):error+=(model(vx[start:start+512])-vy[start:start+512]).square().sum().item()
        mse=error/len(vx);row=dict(epoch=epoch,fit_mse=total/len(x),inner_mse=mse);history.append(row)
        print(f'fold{fold.outer_year} seed{seed} GRU '+json.dumps(row),flush=True)
        if mse<best:best=mse;best_state=copy.deepcopy(model.state_dict());best_epoch=epoch;stale=0
        else:stale+=1
        if stale>=cfg['base_patience']:break
    model.load_state_dict(best_state);model.eval()
    saved=dict(state_dict=best_state,n_features=8,hidden_dim=cfg['hidden_dim'],features=fold.a['features'],mean=fold.a['mean'].tolist(),std=fold.a['std'].tolist(),
               seed=seed,outer_year=fold.outer_year,base_best_epoch=best_epoch,initial_state_sha256=initial_hash)
    torch.save(saved,path);pd.DataFrame(history).to_csv(dest/'teacher_history.csv',index=False)
    summary.write_text(json.dumps(dict(best_epoch=best_epoch,inner_mse=best,epochs_ran=len(history),initial_state_sha256=initial_hash,checkpoint_sha256=sha(path)),indent=2))
    return model,saved


def fit_book(base,fold,cfg,dest):
    path=dest/'codebook.npz'
    if path.exists():return dict(np.load(path))
    z=[];tr=fold.meta.split.eq('train').to_numpy()
    with torch.no_grad():
        for batch in torch.from_numpy(fold.a['X'][tr]).split(512):z.append(base.encoder(batch).numpy())
    z=np.concatenate(z);mean=z.mean(0);std=np.maximum(z.std(0),1e-6)
    fit=KMeans(cfg['num_codes'],n_init=cfg['kmeans_n_init'],random_state=cfg['codebook_seed']).fit((z-mean)/std)
    np.savez(path,centers=fit.cluster_centers_,mean=mean,std=std,fit_samples=len(z))
    return dict(np.load(path))


def model_from(base,book,mode):
    return MatchedCorrectionGRU(base,torch.from_numpy(book['centers']),torch.from_numpy(book['mean']),torch.from_numpy(book['std']),mode)


def audit_eval(model,fold,cfg,role,directory):
    metrics,curve,trades,weights=evaluate(model,fold,cfg,role,True);directory.mkdir(exist_ok=True,parents=True)
    save_tables(directory,curve,trades,weights);audit=audit_saved_ledger(directory,fold.panel,cfg['buy_cost'],cfg['sell_cost'])
    if abs(audit['net_return']-metrics['net_return'])>1e-9:raise AssertionError('Independent ledger mismatch')
    return metrics,audit


def run_pair(base,saved,book,fold,cfg,seed,dest):
    initial=model_from(base,book,'continuous');inner,*_=evaluate(initial,fold,cfg,'valid')
    baseline,audit=audit_eval(initial,fold,cfg,'outer',dest/'baseline')
    (dest/'baseline/summary.json').write_text(json.dumps(dict(outer=baseline,inner=inner,audit=audit),indent=2))
    rows=[dict(year=fold.outer_year,seed=seed,mode='baseline',rule='baseline',selected_epoch=0,**baseline)]
    for mode in cfg['correction_modes']:
        d=dest/mode;d.mkdir(exist_ok=True)
        if not (d/'summary.json').exists():
            torch.manual_seed(seed);model=model_from(base,book,mode);before=copy.deepcopy(model.state_dict())
            if sum(p.numel() for p in model.parameters() if p.requires_grad)!=cfg['hidden_dim']:raise AssertionError('Head parameter mismatch')
            item=fold.cache['train'][0][0]
            with torch.no_grad():torch.testing.assert_close(model(item['x'])['prediction'],initial(item['x'])['prediction'],atol=1e-7,rtol=1e-7)
            opt=torch.optim.AdamW(model.correction.parameters(),lr=cfg['learning_rate'],weight_decay=0)
            best=inner['net_return'];best_epoch=0;best_state=copy.deepcopy(model.state_dict());history=[dict(epoch=0,**inner)]
            for epoch in range(1,cfg['correction_epochs']+1):
                model.train();train=[train_episode(model,ep,fold,cfg,opt,cfg['strength']) for ep in fold.cache['train']]
                metric,*_=evaluate(model,fold,cfg,'valid')
                row=dict(epoch=epoch,**{key:float(np.mean([r[key] for r in train])) for key in train[0]},**metric);history.append(row)
                print(f'fold{fold.outer_year} seed{seed} {mode} INNER '+json.dumps(row),flush=True)
                if metric['net_return']>best:best=metric['net_return'];best_epoch=epoch;best_state=copy.deepcopy(model.state_dict())
            for key,value in before.items():
                if key!='correction.weight' and not torch.equal(value,model.state_dict()[key]):raise AssertionError('Frozen weights changed')
            final_state=copy.deepcopy(model.state_dict());outputs={}
            # Checkpoint choice is finalized above using INNER only, before outer candidate inference.
            for rule,state,epoch in [('selected',best_state,best_epoch),('fixed',final_state,cfg['correction_epochs'])]:
                model.load_state_dict(state);torch.save(dict(state_dict=state,pretrained=saved,mode=mode,epoch=epoch,selection='inner year only'),d/f'{rule}.pt')
                metric,audit=audit_eval(model,fold,cfg,'outer',d/rule)
                checkpoint=torch.load(d/f'{rule}.pt',map_location='cpu',weights_only=True)
                reloaded=model_from(base,book,mode);reloaded.load_state_dict(checkpoint['state_dict'])
                reloaded_metric,*_=evaluate(reloaded,fold,cfg,'outer')
                if abs(reloaded_metric['net_return']-metric['net_return'])>1e-9:raise AssertionError('Reload mismatch')
                outputs[rule]=dict(selected_epoch=epoch,outer=metric,audit=audit)
            pd.DataFrame(history).to_csv(d/'inner_history.csv',index=False)
            (d/'summary.json').write_text(json.dumps(dict(frozen_unchanged=True,trainable_parameters=cfg['hidden_dim'],selection_year=fold.outer_year-1,**outputs),indent=2))
        summary=json.loads((d/'summary.json').read_text())
        for rule in ['selected','fixed']:rows.append(dict(year=fold.outer_year,seed=seed,mode=mode,rule=rule,selected_epoch=summary[rule]['selected_epoch'],**summary[rule]['outer']))
    return rows


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,default=ROOT/'configs/rolling_audit.json');args=parser.parse_args()
    cfg=json.loads(args.config.read_text());out=ROOT/cfg['output_dir'];out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    data=ROOT/cfg['data_dir'];protocol=ROOT/'notes/rolling_audit_protocol.txt'
    paths=[data/n for n in ['windows.npz','metadata.csv','daily_return_panel.csv','event_ledger.json']]+[args.config,protocol,Path(__file__),ROOT/'training/rolling_data.py',ROOT/'models/gru.py',ROOT/'models/matched_correction.py',ROOT/'models/residual_vq.py',ROOT/'training/train_trust_correction.py',ROOT/'training/train_decision.py',ROOT/'portfolio/optimizer.py',ROOT/'portfolio/ledger.py',ROOT/'portfolio/risk.py',ROOT/'scripts/finalize_day7.py']
    hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}
    if (out/'input_hashes.json').exists():
        if json.loads((out/'input_hashes.json').read_text())!=hashes:raise ValueError('Inputs/protocol/code changed; use a fresh output_dir')
    else:
        (out/'input_hashes.json').write_text(json.dumps(hashes,indent=2));(out/'config.json').write_text(json.dumps(cfg,indent=2))
        (out/'protocol_lock.json').write_text(json.dumps(dict(locked_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=sha(protocol),config_sha256=sha(args.config),note='No old pretrained weights or old global scaler reused'),indent=2))
    source=RollingSource(data);rows=[];all_initial_hashes=[]
    for year in cfg['outer_years']:
        fold=RollingData(source,year,cfg['fit_start']);fold_dir=out/f'year{year}';fold_dir.mkdir(exist_ok=True)
        (fold_dir/'split_audit.json').write_text(json.dumps(fold.audit,indent=2));pd.DataFrame(fold.exclusions).to_csv(fold_dir/'excluded_dates.csv',index=False)
        np.savez(fold_dir/'feature_scaler.npz',mean=fold.a['mean'],std=fold.a['std'])
        for seed in cfg['pretraining_seeds']:
            d=fold_dir/f'seed{seed}';d.mkdir(exist_ok=True)
            if (d/'run_summary.json').exists():
                ready=json.loads((d/'run_summary.json').read_text());rows.extend(ready['rows']);all_initial_hashes.append(dict(year=year,seed=seed,sha256=ready['initial_state_sha256']));continue
            base,saved=fit_gru(fold,cfg,seed,d);book=fit_book(base,fold,cfg,d)
            run_rows=run_pair(base,saved,book,fold,cfg,seed,d);rows.extend(run_rows)
            (d/'run_summary.json').write_text(json.dumps(dict(initial_state_sha256=saved['initial_state_sha256'],rows=run_rows),indent=2))
            all_initial_hashes.append(dict(year=year,seed=seed,sha256=saved['initial_state_sha256']))
            pd.DataFrame(rows).to_csv(out/'completed_runs.csv',index=False)
            print('COMPLETED',year,seed,json.dumps([{k:r[k] for k in ['mode','rule','selected_epoch','net_return','daily_sharpe_rf_zero','max_drawdown']} for r in run_rows]),flush=True)
    for year in cfg['outer_years']:
        if len({r['sha256'] for r in all_initial_hashes if r['year']==year})!=len(cfg['pretraining_seeds']):raise AssertionError('Seeds did not change initialization')
    pd.DataFrame(rows).to_csv(out/'all_runs.csv',index=False);(out/'initializations.json').write_text(json.dumps(all_initial_hashes,indent=2))
    (out/'training_complete.json').write_text(json.dumps(dict(status='complete',pairs=len(all_initial_hashes),evaluation_scored=False,full_history_portfolio_ready=False),indent=2))
    print('All rolling pairs complete:',len(all_initial_hashes),flush=True)
if __name__=='__main__':main()
