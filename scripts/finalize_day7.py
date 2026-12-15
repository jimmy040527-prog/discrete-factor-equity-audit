"""Independent saved-ledger audit, baseline, plots and reproducibility report."""
from pathlib import Path
import sys,json,hashlib,subprocess
import numpy as np
import pandas as pd
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.train_decision import ResearchData,validation,daily_metrics
from models.gru import GRUPredictor


def audit_saved_ledger(directory,panel,buy_cost,sell_cost):
    weights=pd.read_csv(directory/'weights.csv');curve=pd.read_csv(directory/'daily_nav.csv');trades=pd.read_csv(directory/'trades.csv')
    if weights.empty:raise ValueError('Missing allocations')
    targets={str(date):g.set_index('permno').weight.sort_index() for date,g in weights.groupby('decision_date')}
    ids=next(iter(targets.values())).index.tolist()
    if weights.weight.min() < -1e-8 or weights.weight.max()>.1+1e-7:raise ValueError('Weight bounds fail')
    sums=weights.groupby('decision_date').weight.sum().to_numpy();np.testing.assert_allclose(sums,1,atol=1e-7)
    execution={r.entry_date:r.decision_date for r in trades.itertuples() if r.decision_date!='final_liquidation'}
    begin=curve.date.iloc[0];end=curve.date.iloc[-1];days=panel.loc[begin:end,ids]
    if list(days.index.strftime('%Y-%m-%d'))!=curve.date.tolist():raise ValueError('Ledger skips trading dates')
    holdings=np.zeros(len(ids));cash=1.;values=[];fees=[]
    for day,row in days.iterrows():
        date=str(day.date())
        if values:
            held=holdings>0
            if not np.isfinite(row.to_numpy()[held]).all():raise ValueError('Unobserved held return')
            holdings[held]*=1+row.to_numpy()[held]
        if date in execution:
            target=targets[execution[date]].reindex(ids).to_numpy();nav=cash+holdings.sum();lo=0.;hi=nav
            # Independent currency-level equation, without torch or production ledger.
            for _ in range(80):
                after=(lo+hi)/2;delta=after*target-holdings
                fee=buy_cost*np.maximum(delta,0).sum()+sell_cost*np.maximum(-delta,0).sum()
                if after+fee>nav:hi=after
                else:lo=after
            fees.append(fee);holdings=after*target;cash=0.
        nav=cash+holdings.sum()
        if date==end:
            fee=sell_cost*holdings.sum();fees.append(fee);nav-=fee
        values.append(nav)
    np.testing.assert_allclose(values,curve.nav,rtol=1e-9,atol=1e-10)
    np.testing.assert_allclose(fees,trades.fee_amount,rtol=1e-8,atol=1e-10)
    return dict(max_nav_error=float(np.max(np.abs(np.asarray(values)-curve.nav.to_numpy()))),trading_dates=len(values),trades=len(fees),**daily_metrics([1.]+values))


class GRUAdapter(nn.Module):
    def __init__(self,base):super().__init__();self.base=base
    def forward(self,x):
        p=self.base(x)
        return dict(prediction=p,anchor_kl=p.new_zeros(()),assignment_agreement=p.new_ones(()),indices=torch.full((len(x),),-1,dtype=torch.long))


def main():
    torch.set_num_threads(2);cfg=json.loads((ROOT/'configs/day6.json').read_text());source=ROOT/cfg['output_dir']
    if not (source/'summary.json').exists():raise RuntimeError('Finish Day6 before finalizing')
    for name,digest in json.loads((source/'input_hashes.json').read_text()).items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed Day6 input')
    data=ResearchData(ROOT/cfg['data_dir']);out=ROOT/'outputs/day7_report';out.mkdir(exist_ok=True)
    # Existing supervised continuous-GRU comparator, not a matched DFL ablation.
    p=ROOT/'outputs/day3_gru_lseg/best_gru.pt';saved=torch.load(p,map_location='cpu',weights_only=True)
    if saved['features']!=data.a['features'].tolist():raise ValueError('GRU feature mismatch')
    np.testing.assert_allclose(saved['mean'],data.a['mean']);np.testing.assert_allclose(saved['std'],data.a['std'])
    base=GRUPredictor(saved['n_features'],saved['hidden_dim']);base.load_state_dict(saved['state_dict'])
    dest=source/'supervised_gru';dest.mkdir(exist_ok=True)
    metrics,curve,trades,weights=validation(GRUAdapter(base),data,cfg,record=True)
    for name,rows in [('daily_nav',curve),('trades',trades),('weights',weights)]:pd.DataFrame(rows).to_csv(dest/f'{name}.csv',index=False)
    comparison=pd.read_csv(source/'comparison.csv');comparison=comparison.loc[comparison.variant.ne('supervised_gru')]
    comparison=pd.concat([comparison,pd.DataFrame([dict(variant='supervised_gru',**metrics)])],ignore_index=True);comparison.to_csv(out/'comparison.csv',index=False)
    for variant in comparison.variant:
        if variant in ['equal_weight','minimum_variance']:continue
        scores=pd.read_csv(source/variant/'weights.csv')[['decision_date','permno','prediction']]
        valid=data.meta.loc[data.meta.split.eq('valid'),['decision_date','permno']].copy()
        valid['label']=data.a['y'][data.meta.split.eq('valid').to_numpy()].reshape(-1)
        joined=scores.merge(valid,on=['decision_date','permno'],validate='one_to_one')
        if len(joined)!=len(valid):raise ValueError('Prediction coverage mismatch')
        mse=float(np.mean((joined.prediction-joined.label)**2))
        rics=[g.prediction.rank().corr(g.label.rank()) for _,g in joined.groupby('decision_date') if g.prediction.nunique()>1 and g.label.nunique()>1]
        comparison.loc[comparison.variant.eq(variant),'validation_prediction_mse']=mse
        comparison.loc[comparison.variant.eq(variant),'validation_mean_rankic']=float(np.mean(rics)) if rics else np.nan
    comparison.to_csv(out/'comparison.csv',index=False)
    audit={}
    reference=torch.load(ROOT/cfg['checkpoint'],map_location='cpu',weights_only=True)['state_dict']
    for variant in comparison.variant:
        audit[variant]=audit_saved_ledger(source/variant,data.panel,cfg['buy_cost'],cfg['sell_cost'])
        row=comparison.loc[comparison.variant.eq(variant)].iloc[0]
        for key in ['net_return','annualized_return','daily_sharpe_rf_zero','max_drawdown']:
            if abs(audit[variant][key]-row[key])>1e-9:raise AssertionError('Reported metric mismatch')
        if variant in cfg['variants']:
            state=torch.load(source/variant/'best_decision.pt',map_location='cpu',weights_only=True)['state_dict']
            for key,value in reference.items():
                if key.startswith('reference.') or key=='online.vq.codebook.weight':
                    if not torch.equal(value,state[key]):raise AssertionError('Frozen weights changed')
    # A failed unit test aborts publication of the completed report.
    test=subprocess.run([sys.executable,'-m','pytest','tests','-q','-p','no:cacheprovider'],cwd=ROOT,capture_output=True,text=True)
    (out/'tests.txt').write_text(test.stdout+test.stderr);test.check_returncode()
    deps=subprocess.run([sys.executable,'-m','pip','check'],cwd=ROOT,capture_output=True,text=True)
    (out/'dependencies.txt').write_text(deps.stdout+deps.stderr);deps.check_returncode()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,5))
    for variant in comparison.variant:
        curve=pd.read_csv(source/variant/'daily_nav.csv');ax.plot(pd.to_datetime(curve.date),curve.nav,label=variant,linewidth=1.3)
    ax.set(title='Development validation: 2022–2024 (5 bps per side)',ylabel='Net asset value; initial wealth = 1',xlabel='Date')
    ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'validation_nav.png',dpi=180);plt.close(fig)
    lines=['Day6–Day7 development results (NOT holdout evidence)','',comparison[['variant','net_return','annualized_return','daily_sharpe_rf_zero','max_drawdown']].to_string(index=False),'',
           'Shared Day4 checkpoint; full/no_anchor/no_cost are matched incremental adaptations.',
           'Three development epochs, one seed (42). Validation selects checkpoints; results may overfit validation.',
           'No-cost model learns without fees; ALL rows above pay actual 5bps per side.',
           'Supervised GRU is a contextual comparator, separately pretrained, not a matched ablation.',
           'Training: two independently funded event-safe episodes; one event-crossing decision date excluded.',
           'Validation: 149 decisions, 49 currently observable securities; 2022-01-10 to 2024-12-27.',
           'Daily Sharpe assumes zero risk-free rate. Total-return asset proxy; no taxes/cash yield.',
           'All saved daily NAV paths and fees independently reconstructed in currency holdings.',
           '2025–2026 holdout is NOT scored. Celgene/WBA rights still block full-history accounting.',
           'These results do not establish novelty, statistical significance or deployable profitability.']
    (out/'results.txt').write_text('\n'.join(lines)+'\n')
    report=dict(status='development_pipeline_complete',independent_ledger_audit=audit,tests=test.stdout.strip(),
                evaluation_scored=False,full_history_portfolio_ready=False,
                unresolved=['Celgene historical CVR terminal valuation','WBA nontransferable DAP terminal valuation'],
                input_hashes=json.loads((source/'input_hashes.json').read_text()),
                gru_checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    (out/'verification.json').write_text(json.dumps(report,indent=2))
    artifacts={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source.rglob('*')) if p.is_file()}
    (out/'artifact_hashes.json').write_text(json.dumps(artifacts,indent=2))
    code_paths=sorted(set(ROOT.glob('models/*.py'))|set(ROOT.glob('portfolio/*.py'))|set(ROOT.glob('training/*.py'))|set(ROOT.glob('tests/*.py'))|set(ROOT.glob('requirements*.txt'))|set(ROOT.glob('configs/*.json'))|{ROOT/'scripts/run_project.py',ROOT/'scripts/finalize_day7.py'})
    (out/'code_hashes.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in code_paths},indent=2));print('\n'.join(lines),flush=True);print(test.stdout,flush=True)
if __name__=='__main__':main()
