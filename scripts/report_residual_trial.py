"""Audit all selected/fixed-budget candidates; report paired validation diagnostics."""
from pathlib import Path
import hashlib,json,subprocess,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from models.residual_vq import load_residual_checkpoint
from training.train_decision import ResearchData,validation
from scripts.finalize_day7 import audit_saved_ledger
from training.train_residual_trial import prediction_metrics,save_tables


def paired_block_interval(first,second,block=20,draws=2000,seed=77):
    a=pd.read_csv(first);b=pd.read_csv(second)
    if a.date.tolist()!=b.date.tolist():raise ValueError('Unaligned daily NAV')
    ar=np.diff(np.r_[1.,a.nav])/np.r_[1.,a.nav][:-1];br=np.diff(np.r_[1.,b.nav])/np.r_[1.,b.nav][:-1]
    diff=ar-br;n=len(diff);rng=np.random.default_rng(seed);boot=[]
    for _ in range(draws):
        starts=rng.integers(0,n-block+1,size=(n+block-1)//block)
        sample=np.concatenate([diff[s:s+block] for s in starts])[:n];boot.append(sample.mean()*252)
    return dict(annualized_mean_daily_return_difference=float(diff.mean()*252),
                percentile95=[float(v) for v in np.quantile(boot,[.025,.975])],block_sessions=block,draws=draws,
                warning='Exploratory paired validation interval; selection and repeated validation reuse are not corrected')


def main():
    torch.set_num_threads(2);cfg=json.loads((ROOT/'configs/residual_trial.json').read_text());out=ROOT/cfg['output_dir']
    if not (out/'summary.json').exists():raise RuntimeError('Finish training first')
    for name,digest in json.loads((out/'input_hashes.json').read_text()).items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError('Input/code changed')
    data=ResearchData(ROOT/cfg['data_dir']);audits={};frozen_selected=pd.read_csv(out/'selected_comparison.csv');fixed=[]
    for name in ['frozen_gru_ridge1000','frozen_trust1000']:
        path=out/name/'summary.json'
        if path.exists():
            extra=json.loads(path.read_text());extra.pop('final_epoch_metrics',None)
            if 'best_epoch' not in extra:extra['best_epoch']=np.nan
            frozen_selected=pd.concat([frozen_selected,pd.DataFrame([extra])],ignore_index=True)
    frozen_selected.to_csv(out/'all_selected_comparison.csv',index=False)
    for row in frozen_selected.itertuples():
        dest=out/row.variant;audits[row.variant]=audit_saved_ledger(dest,data.panel,cfg['buy_cost'],cfg['sell_cost'])
        if abs(audits[row.variant]['net_return']-row.net_return)>1e-9:raise ValueError('Selected result mismatch')
        if row.variant in ['initial_gru','frozen_gru_ridge1000']:continue
        model,_=load_residual_checkpoint(dest/'final.pt');metrics,curve,trades,weights=validation(model,data,cfg,anchor_weight=0,record=True)
        metrics.update(prediction_metrics(model,data));final=dest/'final_ledger';final.mkdir(exist_ok=True);save_tables(final,curve,trades,weights)
        audit=audit_saved_ledger(final,data.panel,cfg['buy_cost'],cfg['sell_cost'])
        if abs(audit['net_return']-metrics['net_return'])>1e-9:raise ValueError('Fixed-budget result mismatch')
        original=pd.read_csv(dest/'history.csv').iloc[-1]
        if abs(original.net_return-metrics['net_return'])>1e-9:raise ValueError('Reloaded checkpoint mismatch')
        fixed.append(dict(variant=row.variant,codebook_seed=row.codebook_seed,**metrics));audits[row.variant+'_final']=audit
    pd.DataFrame(fixed).to_csv(out/'fixed_budget_verified.csv',index=False)
    selected=paired_block_interval(out/'residual_s42/daily_nav.csv',out/'gru_dfl/daily_nav.csv')
    final=paired_block_interval(out/'residual_s42/final_ledger/daily_nav.csv',out/'gru_dfl/final_ledger/daily_nav.csv')
    secondary_intervals={}
    if (out/'frozen_trust1000/summary.json').exists():
        secondary_intervals['trust_selected_vs_initial']=paired_block_interval(out/'frozen_trust1000/daily_nav.csv',out/'initial_gru/daily_nav.csv')
        secondary_intervals['trust_epoch3_vs_initial']=paired_block_interval(out/'frozen_trust1000/final_ledger/daily_nav.csv',out/'initial_gru/daily_nav.csv')
    tests=subprocess.run([sys.executable,'-m','pytest','tests','-q','-p','no:cacheprovider'],cwd=ROOT,capture_output=True,text=True)
    (out/'tests.txt').write_text(tests.stdout+tests.stderr);tests.check_returncode()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(10,9),sharex=True);ax=axes[0]
    for variant in frozen_selected.variant:
        curve=pd.read_csv(out/variant/'daily_nav.csv');ax.plot(pd.to_datetime(curve.date),curve.nav,label=variant,linewidth=1.3)
    ax.set(title='Exploratory validation: GRU + discrete correction (5 bps per side)',xlabel='Date',ylabel='Net NAV; initial wealth = 1')
    ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.2)
    ax=axes[1]
    for row in fixed:
        curve=pd.read_csv(out/row['variant']/'final_ledger/daily_nav.csv');ax.plot(pd.to_datetime(curve.date),curve.nav,label=row['variant'],linewidth=1.3)
    curve=pd.read_csv(out/'initial_gru/daily_nav.csv');ax.plot(pd.to_datetime(curve.date),curve.nav,label='initial_gru',color='black',linestyle='--')
    ax.set(title='Fixed epoch3: retain failures, no checkpoint selection',xlabel='Date',ylabel='Net NAV; initial wealth = 1')
    ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'validation_nav.png',dpi=180);plt.close(fig)
    cols=['variant','best_epoch','net_return','annualized_return','daily_sharpe_rf_zero','max_drawdown','mean_rankic']
    lines=['Matched GRU vs residual-VQ development trial','',frozen_selected[cols].to_string(index=False),'',
           'Fixed budget: exactly 3 decision-training epochs (not selected by return)',pd.DataFrame(fixed)[['variant','net_return','mean_rankic','correction_rms']].to_string(index=False),'',
           'Seed42 is the prespecified primary codebook. 43/44 are codebook sensitivity checks, not independent GRU training seeds.',
           'Both matched arms share pretrained GRU, chronological training, costs, risk, optimizer, and no KL.',
           'Codebook and latent normalization use TRAIN samples only; zero-initialized correction preserves initial GRU.',
           'Selected checkpoints include epoch0: best_epoch0 means adaptation failed to beat the original forecast.',
           'Selected and fixed-budget daily NAV and fees independently reconstructed; checkpoint reload verified.',
           'Exploratory paired block intervals (annualized arithmetic daily difference, not CAGR spread):',
           json.dumps(dict(selected=selected,fixed_budget=final,secondary=secondary_intervals),indent=2),
           'Secondary frozen_gru_ridge1000: frozen GRU, train-only residual MSE with one ridge strength (1000).',
           'Secondary frozen_trust1000: frozen GRU, decision loss + 1000 times squared forecast correction.',
           'Secondary trials were added after observing weaknesses in unrestricted adaptation; exploratory, not preregistered.',
           'Validation has been reused for development; no independent significance or deployment claim.',
           'No 2025–2026 holdout scoring. Celgene/WBA terminal rights remain unresolved.']
    (out/'results.txt').write_text('\n'.join(lines)+'\n')
    report=dict(status='verified',selected_interval=selected,fixed_budget_interval=final,secondary_intervals=secondary_intervals,ledger_audits=audits,
                tests=tests.stdout.strip(),evaluation_scored=False,full_history_portfolio_ready=False)
    (out/'verification.json').write_text(json.dumps(report,indent=2))
    manifest={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(out.rglob('*')) if f.is_file() and f.name not in ['artifact_hashes.json','code_hashes.json']}
    (out/'artifact_hashes.json').write_text(json.dumps(manifest,indent=2))
    source_paths=[ROOT/'models/residual_vq.py',ROOT/'training/train_residual_trial.py',ROOT/'training/train_trust_correction.py',ROOT/'scripts/try_frozen_residual.py',ROOT/'scripts/report_residual_trial.py',ROOT/'scripts/run_residual_trial.py',ROOT/'tests/test_residual_vq.py',ROOT/'configs/residual_trial.json',ROOT/'requirements-experiments.txt']
    (out/'code_hashes.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},indent=2));print('\n'.join(lines),flush=True)
if __name__=='__main__':main()
