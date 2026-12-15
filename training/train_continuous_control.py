"""Locked paired ablation: same frozen GRU, only continuous vs discrete correction differs."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,copy,hashlib,json,subprocess,sys
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.residual_vq import load_pretrained_gru
from models.matched_correction import MatchedCorrectionGRU
from training.train_decision import ResearchData,validation
from training.train_trust_correction import train_episode
from training.train_residual_trial import prediction_metrics,save_tables
from scripts.finalize_day7 import audit_saved_ledger
from scripts.report_residual_trial import paired_block_interval


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def load_matched(path):
    saved=torch.load(path,map_location='cpu',weights_only=True);meta=saved['pretrained']
    from models.gru import GRUPredictor
    base=GRUPredictor(meta['n_features'],meta['hidden_dim']);base.load_state_dict(meta['state_dict']);state=saved['state_dict']
    model=MatchedCorrectionGRU(base,state['centers'],state['latent_mean'],state['latent_std'],saved['mode'])
    model.load_state_dict(state);return model


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=ROOT/'configs/continuous_control.json');args=p.parse_args()
    cfg=json.loads(args.config.read_text());out=ROOT/cfg['output_dir'];out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    protocol=ROOT/'notes/continuous_control_protocol.txt'
    inputs=[ROOT/cfg['data_dir']/n for n in ['windows.npz','metadata.csv','daily_return_panel.csv','event_ledger.json']]+[ROOT/cfg['checkpoint'],ROOT/cfg['codebook'],args.config,protocol]
    code=[Path(__file__),ROOT/'models/matched_correction.py',ROOT/'models/residual_vq.py',ROOT/'training/train_trust_correction.py',ROOT/'training/train_decision.py',ROOT/'portfolio/optimizer.py',ROOT/'portfolio/ledger.py',ROOT/'portfolio/risk.py',ROOT/'scripts/finalize_day7.py',ROOT/'scripts/report_residual_trial.py']
    hashes={str(f.relative_to(ROOT)):digest(f) for f in inputs+code}
    if (out/'input_hashes.json').exists():
        if json.loads((out/'input_hashes.json').read_text())!=hashes:raise ValueError('Inputs/protocol/code changed; choose a fresh output_dir')
    else:
        (out/'config.json').write_text(json.dumps(cfg,indent=2));(out/'input_hashes.json').write_text(json.dumps(hashes,indent=2))
        (out/'protocol_lock.json').write_text(json.dumps(dict(locked_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=digest(protocol),
          config_sha256=digest(args.config),scope='Locked before new continuous-control evaluations; earlier discrete results and validation reuse already known'),indent=2))
    data=ResearchData(ROOT/cfg['data_dir']);base,saved=load_pretrained_gru(ROOT/cfg['checkpoint']);base.eval();book=np.load(ROOT/cfg['codebook'])
    if saved['features']!=data.a['features'].tolist():raise ValueError('Feature mismatch')
    np.testing.assert_allclose(saved['mean'],data.a['mean']);np.testing.assert_allclose(saved['std'],data.a['std'])
    tr=data.meta.split.eq('train').to_numpy();latent=[]
    with torch.no_grad():
        for batch in torch.from_numpy(data.a['X'][tr]).split(512):latent.append(base.encoder(batch).numpy())
    latent=np.concatenate(latent)
    np.testing.assert_allclose(book['mean'],latent.mean(0),atol=1e-6);np.testing.assert_allclose(book['std'],np.maximum(latent.std(0),1e-6),atol=1e-6)
    if int(book['fit_samples'])!=len(latent):raise ValueError('Codebook fit-sample count mismatch')
    def create(mode):return MatchedCorrectionGRU(base,torch.from_numpy(book['centers']),torch.from_numpy(book['mean']),torch.from_numpy(book['std']),mode)
    control=create('continuous');initial,curve,trades,weights=validation(control,data,cfg,anchor_weight=0,record=True);initial.update(prediction_metrics(control,data))
    d=out/'baseline';d.mkdir(exist_ok=True);save_tables(d,curve,trades,weights);audit_saved_ledger(d,data.panel,cfg['buy_cost'],cfg['sell_cost'])
    fixed=[dict(variant='baseline',epoch=0,**initial)];selected=[dict(variant='baseline',epoch=0,**initial)];audits={};parameter_counts={}
    for mode in cfg['modes']:
        d=out/mode;d.mkdir(exist_ok=True)
        if not (d/'summary.json').exists():
            torch.manual_seed(cfg['seed']);model=create(mode);before=copy.deepcopy(model.state_dict())
            parameter_counts[mode]=sum(p.numel() for p in model.parameters() if p.requires_grad)
            for item in [data.cache['train'][0][0],data.cache['valid'][0][0]]:
                with torch.no_grad():torch.testing.assert_close(model(item['x'])['prediction'],base(item['x']),rtol=0,atol=0)
            opt=torch.optim.AdamW(model.correction.parameters(),lr=cfg['learning_rate'],weight_decay=0)
            history=[dict(epoch=0,**initial)];best=initial['net_return'];best_epoch=0;best_state=copy.deepcopy(model.state_dict())
            for epoch in range(1,cfg['epochs']+1):
                model.train();train=[train_episode(model,ep,data,cfg,opt,cfg['strength']) for ep in data.cache['train']]
                vm,*_=validation(model,data,cfg,anchor_weight=0);vm.update(prediction_metrics(model,data))
                row=dict(epoch=epoch,**{key:float(np.mean([r[key] for r in train])) for key in train[0]},**vm);history.append(row)
                print(mode,json.dumps(row),flush=True)
                if vm['net_return']>best:best=vm['net_return'];best_epoch=epoch;best_state=copy.deepcopy(model.state_dict())
            for key,value in before.items():
                if key!='correction.weight' and not torch.equal(value,model.state_dict()[key]):raise AssertionError('Frozen state changed')
            final_metrics=history[-1]
            for label,state,epoch in [('final',copy.deepcopy(model.state_dict()),cfg['epochs']),('best',best_state,best_epoch)]:
                model.load_state_dict(state)
                torch.save(dict(state_dict=state,pretrained=saved,mode=mode,epoch=epoch),d/f'{label}.pt')
                ledger=d/label;ledger.mkdir(exist_ok=True)
                vm,curve,trades,weights=validation(model,data,cfg,anchor_weight=0,record=True);save_tables(ledger,curve,trades,weights)
                audit_saved_ledger(ledger,data.panel,cfg['buy_cost'],cfg['sell_cost'])
            model.load_state_dict(best_state);best_metrics=next(row for row in history if row['epoch']==best_epoch)
            pd.DataFrame(history).to_csv(d/'history.csv',index=False)
            (d/'summary.json').write_text(json.dumps(dict(mode=mode,trainable_parameters=parameter_counts[mode],frozen_values_unchanged=True,
               fixed_epoch3=final_metrics,selected=best_metrics),indent=2))
        summary=json.loads((d/'summary.json').read_text());parameter_counts[mode]=summary['trainable_parameters']
        fixed.append(dict(variant=mode,**summary['fixed_epoch3']));selected.append(dict(variant=mode,**summary['selected']))
        for label,metrics in [('final',summary['fixed_epoch3']),('best',summary['selected'])]:
            reloaded=load_matched(d/f'{label}.pt');vm,*_=validation(reloaded,data,cfg,anchor_weight=0)
            if abs(vm['net_return']-metrics['net_return'])>1e-9:raise AssertionError('Checkpoint reload mismatch')
            audits[mode+'_'+label]=audit_saved_ledger(d/label,data.panel,cfg['buy_cost'],cfg['sell_cost'])
    if len(set(parameter_counts.values()))!=1:raise AssertionError('Trainable parameter count mismatch')
    pd.DataFrame(fixed).to_csv(out/'fixed_epoch3.csv',index=False);pd.DataFrame(selected).to_csv(out/'selected_exploratory.csv',index=False)
    primary=paired_block_interval(out/'discrete/final/daily_nav.csv',out/'continuous/final/daily_nav.csv')
    secondary=paired_block_interval(out/'discrete/best/daily_nav.csv',out/'continuous/best/daily_nav.csv')
    paired={label:next(r for r in rows if r['variant']=='discrete')['net_return']-next(r for r in rows if r['variant']=='continuous')['net_return'] for label,rows in [('fixed_epoch3',fixed),('selected_exploratory',selected)]}
    tests=subprocess.run([sys.executable,'-m','pytest','tests','-q','-p','no:cacheprovider'],cwd=ROOT,capture_output=True,text=True)
    (out/'tests.txt').write_text(tests.stdout+tests.stderr);tests.check_returncode()
    report=dict(status='verified',parameter_counts=parameter_counts,paired_cumulative_return_differences=paired,
                primary_interval=primary,secondary_interval=secondary,ledger_audits=audits,tests=tests.stdout.strip(),
                evaluation_scored=False,full_history_portfolio_ready=False,protocol_sha256=digest(protocol),
                limits=['Exploratory reused validation; common GRU was selected using the same validation set',
                       'One pretrained GRU and one codebook seed; not independent repeated training',
                       'Epoch3 is primary; best epoch0–3 is secondary and selection-biased',
                       'Trainable head parameters matched, not total storage/compute',
                       'Unvalued terminal rights still block full-history/holdout portfolio evaluation'])
    (out/'verification.json').write_text(json.dumps(report,indent=2))
    cols=['variant','epoch','net_return','annualized_return','daily_sharpe_rf_zero','max_drawdown','mean_rankic','correction_rms']
    lines=['CONTINUOUS VS DISCRETE: locked exploratory mechanism ablation','Primary: fixed epoch3',pd.DataFrame(fixed)[cols].to_string(index=False),'',
           'Secondary: selected by validation return among epochs0–3',pd.DataFrame(selected)[cols].to_string(index=False),'',
           json.dumps(dict(paired_return_differences=paired,primary_interval=primary,secondary_interval=secondary),indent=2),
           'No first-use/novelty claim follows from this test. Test years remain unscored. See notes/novelty_boundary.txt.']
    (out/'results.txt').write_text('\n'.join(lines)+'\n')
    manifest={str(f.relative_to(ROOT)):digest(f) for f in sorted(out.rglob('*')) if f.is_file() and f.name!='artifact_hashes.json'}
    (out/'artifact_hashes.json').write_text(json.dumps(manifest,indent=2));print('\n'.join(lines),flush=True)
if __name__=='__main__':main()
