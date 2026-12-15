"""Prespecified matched GRU vs zero-initialized VQ correction; validation only."""
from pathlib import Path
import argparse,copy,hashlib,json,sys
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.residual_vq import ResidualVQGRU,load_pretrained_gru
from training.train_decision import ResearchData,run_episode,validation
from scripts.finalize_day7 import audit_saved_ledger


def save_tables(dest,curve,trades,weights):
    for name,rows in [('daily_nav',curve),('trades',trades),('weights',weights)]:
        pd.DataFrame(rows).to_csv(dest/f'{name}.csv',index=False)


def prediction_metrics(model,data):
    pred=[];label=[];rankic=[];correction=[];baseline=[];counts=[]
    model.eval()
    with torch.no_grad():
        for ep in data.cache['valid']:
            for item in ep:
                r=model(item['x']);p=r['prediction'].flatten().numpy();y=item['y'].numpy()
                pred.extend(p);label.extend(y);correction.extend(r['correction'].flatten().numpy());baseline.extend(r['continuous_prediction'].flatten().numpy())
                rankic.append(pd.Series(p).rank().corr(pd.Series(y).rank()))
                counts.append(r['indices'].unique().numel())
    return dict(validation_mse=float(np.mean((np.array(pred)-label)**2)),mean_rankic=float(np.nanmean(rankic)),
                correction_rms=float(np.sqrt(np.mean(np.array(correction)**2))),continuous_score_rms=float(np.sqrt(np.mean(np.array(baseline)**2))),
                mean_daily_active_codes=float(np.mean(counts)))


def verify_frozen(model,before):
    for name,value in before.items():
        if name.startswith('reference.') or name in ['centers','latent_mean','latent_std']:
            if not torch.equal(value,model.state_dict()[name]):raise AssertionError(f'Frozen value changed: {name}')


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=ROOT/'configs/residual_trial.json');args=p.parse_args()
    cfg=json.loads(args.config.read_text());out=ROOT/cfg['output_dir'];out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    files=[ROOT/cfg['data_dir']/n for n in ['windows.npz','metadata.csv','daily_return_panel.csv','event_ledger.json']]+[ROOT/cfg['checkpoint']]
    code=[Path(__file__),ROOT/'models/residual_vq.py',ROOT/'training/train_decision.py',ROOT/'portfolio/optimizer.py',ROOT/'portfolio/ledger.py',ROOT/'portfolio/risk.py']
    hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files+code}
    if (out/'config.json').exists():
        if json.loads((out/'config.json').read_text())!=cfg or json.loads((out/'input_hashes.json').read_text())!=hashes:raise ValueError('Changed config/source/input: use a fresh output_dir')
    else:
        (out/'config.json').write_text(json.dumps(cfg,indent=2));(out/'input_hashes.json').write_text(json.dumps(hashes,indent=2))
    data=ResearchData(ROOT/cfg['data_dir']);base,saved=load_pretrained_gru(ROOT/cfg['checkpoint']);base.eval()
    if saved['features']!=data.a['features'].tolist():raise ValueError('Feature mismatch')
    np.testing.assert_allclose(saved['mean'],data.a['mean']);np.testing.assert_allclose(saved['std'],data.a['std'])
    latent=[]
    # Only TRAIN samples go into codebook/scaler fitting. No holdout feature encoding.
    with torch.no_grad():
        for batch in torch.from_numpy(data.a['X'][data.meta.split.eq('train').to_numpy()]).split(512):
            latent.append(base.encoder(batch).numpy())
    latent=np.concatenate(latent);mean=latent.mean(0);std=np.maximum(latent.std(0),1e-6);normalized=(latent-mean)/std
    books={}
    for seed in cfg['codebook_seeds']:
        path=out/f'codebook_s{seed}.npz'
        if path.exists():centers=np.load(path)['centers']
        else:
            fit=KMeans(cfg['num_codes'],n_init=cfg['kmeans_n_init'],random_state=seed).fit(normalized)
            centers=fit.cluster_centers_;np.savez(path,centers=centers,mean=mean,std=std,fit_samples=len(latent))
        books[seed]=torch.from_numpy(centers)
    def create(seed,residual):
        return ResidualVQGRU(base,books[seed],torch.from_numpy(mean),torch.from_numpy(std),residual)
    initial=create(cfg['codebook_seeds'][0],False)
    im,curve,trades,weights=validation(initial,data,cfg,anchor_weight=0,record=True)
    im.update(prediction_metrics(initial,data));initial_out=out/'initial_gru';initial_out.mkdir(exist_ok=True);save_tables(initial_out,curve,trades,weights)
    audit_saved_ledger(initial_out,data.panel,cfg['buy_cost'],cfg['sell_cost'])
    rows=[dict(variant='initial_gru',codebook_seed=-1,best_epoch=0,**im)];fixed=[]
    runs=[('gru_dfl',cfg['codebook_seeds'][0],False)]+[(f'residual_s{s}',s,True) for s in cfg['codebook_seeds']]
    for name,seed,residual in runs:
        dest=out/name;dest.mkdir(exist_ok=True)
        if not (dest/'summary.json').exists():
            torch.manual_seed(seed);model=create(seed,residual);before=copy.deepcopy(model.state_dict())
            # All variants begin with bitwise-identical pretrained forecasts, not random VQ forecasts.
            with torch.no_grad():
                x=data.cache['train'][0][0]['x'];torch.testing.assert_close(model(x)['prediction'],base(x),rtol=0,atol=0)
            opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['learning_rate'],weight_decay=0)
            best=im['net_return'];best_state=copy.deepcopy(model.state_dict());best_epoch=0;history=[dict(epoch=0,**im)]
            for epoch in range(1,cfg['epochs']+1):
                model.train();train=[]
                for ep in data.cache['train']:
                    met,*_=run_episode(model,ep,data,cfg,optimizer=opt,anchor_weight=0);train.append(met['mean_loss'])
                vm,*_=validation(model,data,cfg,anchor_weight=0);vm.update(prediction_metrics(model,data))
                history.append(dict(epoch=epoch,train_mean_episode_loss=float(np.mean(train)),**vm))
                print(name,json.dumps(history[-1]),flush=True)
                if vm['net_return']>best:best=vm['net_return'];best_state=copy.deepcopy(model.state_dict());best_epoch=epoch
            verify_frozen(model,before)
            final_metrics=history[-1];torch.save(dict(state_dict=model.state_dict(),pretrained=saved,seed=seed,use_residual=residual),dest/'final.pt')
            model.load_state_dict(best_state);vm,curve,trades,weights=validation(model,data,cfg,anchor_weight=0,record=True);vm.update(prediction_metrics(model,data))
            verify_frozen(model,before);save_tables(dest,curve,trades,weights)
            audit=audit_saved_ledger(dest,data.panel,cfg['buy_cost'],cfg['sell_cost'])
            if abs(audit['net_return']-vm['net_return'])>1e-9:raise AssertionError('Independent NAV verification failed')
            torch.save(dict(state_dict=model.state_dict(),pretrained=saved,seed=seed,use_residual=residual,best_epoch=best_epoch),dest/'best.pt')
            pd.DataFrame(history).to_csv(dest/'history.csv',index=False)
            (dest/'summary.json').write_text(json.dumps(dict(variant=name,codebook_seed=seed,best_epoch=best_epoch,
                frozen_values_unchanged=True,**vm,final_epoch_metrics=final_metrics),indent=2))
        summary=json.loads((dest/'summary.json').read_text());final=summary.pop('final_epoch_metrics');rows.append(summary);fixed.append(dict(variant=name,codebook_seed=seed,**final))
    pd.DataFrame(rows).to_csv(out/'selected_comparison.csv',index=False);pd.DataFrame(fixed).to_csv(out/'fixed_budget_comparison.csv',index=False)
    primary=next(r for r in rows if r['variant']=='residual_s42');control=next(r for r in rows if r['variant']=='gru_dfl')
    result=dict(status='complete',primary_codebook_seed=42,primary_selected_delta_vs_gru_dfl=primary['net_return']-control['net_return'],
                primary_selected_delta_vs_initial_gru=primary['net_return']-im['net_return'],
                primary_residual_best_epoch=primary['best_epoch'],evaluation_scored=False,full_history_portfolio_ready=False,
                selection='Validation selection among epochs 0–3. Report fixed epoch3 separately. Seed42 primary;43/44 codebook sensitivity, not independent training seeds.',
                limits=['Same already validation-selected pretrained GRU for all variants; exploratory validation reuse, no independent test claim',
                        'Both arms use no KL to isolate the added discrete correction; reference encoder is diagnostic only',
                        'KMeans/scaler fit only train representations; codebooks frozen during decision adaptation',
                        'Same event-conditioned train episodes/validation ledger as Day6; terminal rights unresolved'])
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
