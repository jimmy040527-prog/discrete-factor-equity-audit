"""Report every year/initialization and audit outer ledgers; no best-seed selection."""
from pathlib import Path
import hashlib,json,subprocess,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.rolling_data import RollingSource,purged_masks,train_scaler
from scripts.finalize_day7 import audit_saved_ledger


def stratified_block_interval(daily_by_year,block=20,draws=2000,seed=81):
    # Input already averages paired differences over the shared-market seeds.
    # Resample within each year, never create artificial blocks across annual cash resets.
    rng=np.random.default_rng(seed);values={str(k):np.asarray(v,dtype=float) for k,v in daily_by_year.items()}
    if any(len(v)<block or not np.isfinite(v).all() for v in values.values()):raise ValueError('Invalid daily difference stratum')
    boot=[]
    for _ in range(draws):
        sampled=[]
        for v in values.values():
            n=len(v);starts=rng.integers(0,n-block+1,size=(n+block-1)//block)
            sampled.append(np.concatenate([v[start:start+block] for start in starts])[:n])
        boot.append(np.concatenate(sampled).mean()*252)
    return dict(annualized_mean_daily_difference=float(np.concatenate(list(values.values())).mean()*252),
                percentile95=[float(x) for x in np.quantile(boot,[.025,.975])],block_sessions=block,draws=draws,
                warning='Historical development audit; shared-market seeds averaged, no independent-test or multiple-selection correction')


def paired_daily(first,second):
    a=pd.read_csv(first);b=pd.read_csv(second)
    if a.date.tolist()!=b.date.tolist():raise ValueError('Date alignment mismatch')
    def returns(v):
        wealth=np.r_[1.,v];return wealth[1:]/wealth[:-1]-1
    return a.date.tolist(),returns(a.nav.to_numpy())-returns(b.nav.to_numpy())


def main():
    cfg=json.loads((ROOT/'configs/rolling_audit.json').read_text());out=ROOT/cfg['output_dir']
    if not (out/'training_complete.json').exists():raise RuntimeError('Finish all rolling runs first')
    for name,digest in json.loads((out/'input_hashes.json').read_text()).items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:raise ValueError(f'Input/code changed: {name}')
    source=RollingSource(ROOT/cfg['data_dir']);runs=pd.read_csv(out/'all_runs.csv');expected=len(cfg['outer_years'])*len(cfg['pretraining_seeds'])
    if len(runs)!=expected*5:raise ValueError('Incomplete model/selection grid')
    audits={};comparisons=[];init_hashes={};fold_audits={}
    for year in cfg['outer_years']:
        fd=out/f'year{year}';masks=purged_masks(source.meta,year,cfg['fit_start']);mean,std=train_scaler(source.raw,masks['train']);stored=np.load(fd/'feature_scaler.npz')
        np.testing.assert_array_equal(mean,stored['mean']);np.testing.assert_array_equal(std,stored['std'])
        split=json.loads((fd/'split_audit.json').read_text());fold_audits[year]=split
        if split['train']['last_exit']>=f'{year-1}-01-01' or split['valid']['last_exit']>=f'{year}-01-01' or split['outer']['last_exit']>=f'{year+1}-01-01':raise ValueError('Temporal boundary failure')
        for seed in cfg['pretraining_seeds']:
            d=fd/f'seed{seed}';teacher=json.loads((d/'teacher_summary.json').read_text());history=pd.read_csv(d/'teacher_history.csv')
            if teacher['best_epoch']!=int(history.loc[history.inner_mse.idxmin(),'epoch']):raise ValueError('Teacher not selected by inner MSE')
            init_hashes[f'{year}_{seed}']=teacher['initial_state_sha256']
            baseline_row=runs.loc[(runs.year==year)&(runs.seed==seed)&runs['mode'].eq('baseline')].iloc[0]
            audits[f'{year}_{seed}_baseline']=audit_saved_ledger(d/'baseline',source.panel,cfg['buy_cost'],cfg['sell_cost'])
            if abs(audits[f'{year}_{seed}_baseline']['net_return']-baseline_row.net_return)>1e-9:raise ValueError('Baseline outer return mismatch')
            for mode in cfg['correction_modes']:
                summary=json.loads((d/mode/'summary.json').read_text());h=pd.read_csv(d/mode/'inner_history.csv')
                chosen=int(h.loc[h.net_return.idxmax(),'epoch'])
                if summary['selected']['selected_epoch']!=chosen or summary['selection_year']!=year-1:raise ValueError('Correction selection not inner-only')
                if not summary['frozen_unchanged'] or summary['trainable_parameters']!=32:raise ValueError('Frozen/head parity failure')
                for rule in ['selected','fixed']:
                    metric=runs.loc[(runs.year==year)&(runs.seed==seed)&runs['mode'].eq(mode)&runs.rule.eq(rule)].iloc[0]
                    audit=audit_saved_ledger(d/mode/rule,source.panel,cfg['buy_cost'],cfg['sell_cost']);audits[f'{year}_{seed}_{mode}_{rule}']=audit
                    if abs(audit['net_return']-metric.net_return)>1e-9:raise ValueError('Reported outer return mismatch')
                    comparisons.append(dict(year=year,seed=seed,rule=rule,mode=mode,selected_epoch=int(metric.selected_epoch),
                        baseline_return=baseline_row.net_return,candidate_return=metric.net_return,
                        return_difference=metric.net_return-baseline_row.net_return,sharpe_difference=metric.daily_sharpe_rf_zero-baseline_row.daily_sharpe_rf_zero,
                        drawdown_difference=metric.max_drawdown-baseline_row.max_drawdown,
                        fee_difference=metric.total_fee_per_initial_nav-baseline_row.total_fee_per_initial_nav))
        if len({init_hashes[f'{year}_{seed}'] for seed in cfg['pretraining_seeds']})!=len(cfg['pretraining_seeds']):raise ValueError('GRU initializations not distinct')
    comparisons=pd.DataFrame(comparisons);comparisons.to_csv(out/'paired_runs.csv',index=False)
    yearly=comparisons.groupby(['year','rule','mode']).agg(mean_baseline_return=('baseline_return','mean'),mean_candidate_return=('candidate_return','mean'),
        mean_return_difference=('return_difference','mean'),minimum_difference=('return_difference','min'),maximum_difference=('return_difference','max'),
        mean_sharpe_difference=('sharpe_difference','mean'),mean_drawdown_difference=('drawdown_difference','mean')).reset_index()
    yearly.to_csv(out/'year_summary.csv',index=False);summaries={}
    for rule in ['selected','fixed']:
        for comparator in ['baseline','continuous']:
            label=f'{rule}_discrete_vs_{comparator}';annual_daily={};deltas=[]
            for year in cfg['outer_years']:
                date_reference=None;seed_daily=[]
                for seed in cfg['pretraining_seeds']:
                    d=out/f'year{year}'/f'seed{seed}';other=d/'baseline/daily_nav.csv' if comparator=='baseline' else d/'continuous'/rule/'daily_nav.csv'
                    dates,diff=paired_daily(d/'discrete'/rule/'daily_nav.csv',other)
                    if date_reference is not None and dates!=date_reference:raise ValueError('Seeds have different market dates')
                    date_reference=dates;seed_daily.append(diff)
                    rows=runs.loc[(runs.year==year)&(runs.seed==seed)]
                    candidate=rows.loc[rows['mode'].eq('discrete')&rows.rule.eq(rule)].iloc[0]
                    other_row=rows.loc[rows['mode'].eq(comparator)&(rows.rule.eq('baseline') if comparator=='baseline' else rows.rule.eq(rule))].iloc[0]
                    deltas.append(dict(year=year,seed=seed,difference=float(candidate.net_return-other_row.net_return)))
                annual_daily[year]=np.mean(seed_daily,axis=0)
            interval=stratified_block_interval(annual_daily,cfg['bootstrap_block_sessions'],cfg['bootstrap_draws'])
            delta=pd.DataFrame(deltas);year_means=delta.groupby('year').difference.mean()
            wins=int((delta.difference>1e-8).sum());losses=int((delta.difference< -1e-8).sum());positive_years=int((year_means>1e-8).sum())
            gate=cfg['robustness_gate'];passed=(wins>=gate['minimum_positive_runs'] and positive_years>=gate['minimum_positive_year_means'] and delta.difference.mean()>0 and interval['percentile95'][0]>0)
            summaries[label]=dict(wins=wins,losses=losses,ties=expected-wins-losses,total_pairs=expected,positive_year_means=positive_years,
                mean_cumulative_return_difference=float(delta.difference.mean()),year_mean_differences={str(k):float(v) for k,v in year_means.items()},
                interval=interval,passes_predeclared_robustness_gate=bool(passed))
    tests=subprocess.run([sys.executable,'-m','pytest','tests','-q','-p','no:cacheprovider'],cwd=ROOT,capture_output=True,text=True)
    (out/'tests.txt').write_text(tests.stdout+tests.stderr);tests.check_returncode()
    (out/'independent_audit.json').write_text(json.dumps(dict(ledgers=audits,fold_dates=fold_audits,initializations=init_hashes),indent=2))
    report=dict(status='verified',pair_count=expected,primary=summaries['selected_discrete_vs_baseline'],comparisons=summaries,
                evaluation_scored=False,full_history_portfolio_ready=False,
                conclusion='supports_this_historical_robustness_gate' if summaries['selected_discrete_vs_baseline']['passes_predeclared_robustness_gate'] else 'does_not_establish_stable_improvement',
                limits=['2021–2024 historical data previously used in development; nested splits prevent within-fold time leakage, not researcher selection bias',
                        'Only 4 market years and 3 initialization seeds; shared-market seeds are not independent financial samples',
                        'Annual cash resets and purging gaps; no stitched continuous strategy NAV is reported',
                        'Fixed 2015-selected small universe and total-return reinvestment proxy; 5bps is assumed not estimated',
                        'Celgene/WBA terminal rights remain unresolved; no 2025–2026 holdout performance'])
    (out/'verification.json').write_text(json.dumps(report,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(10,8),sharex=True)
    for ax,rule,title in zip(axes,['selected','fixed'],['Primary: selected on previous year only','Secondary: fixed correction epoch3']):
        for offset,mode,color in [(-.16,'continuous','#607D8B'),(.16,'discrete','#1976D2')]:
            subset=yearly.loc[yearly.rule.eq(rule)&yearly['mode'].eq(mode)].set_index('year').reindex(cfg['outer_years'])
            x=np.arange(len(cfg['outer_years']))+offset
            ax.bar(x,subset.mean_return_difference*100,width=.29,label=mode,color=color,alpha=.75)
            for idx,year in enumerate(cfg['outer_years']):
                dots=comparisons.loc[(comparisons.year==year)&comparisons.rule.eq(rule)&comparisons['mode'].eq(mode),'return_difference'].to_numpy()*100
                ax.scatter(np.full(len(dots),x[idx]),dots,s=18,color='black',zorder=3)
        ax.axhline(0,color='black',linewidth=.8);ax.set(title=title,ylabel='Return difference vs matched GRU (pp)');ax.grid(axis='y',alpha=.2);ax.legend(fontsize=8)
    axes[-1].set_xticks(np.arange(len(cfg['outer_years'])),cfg['outer_years']);axes[-1].set_xlabel('Outer evaluation year; dots = independently initialized GRUs')
    fig.tight_layout();fig.savefig(out/'rolling_differences.png',dpi=180);plt.close(fig)
    primary=report['primary'];lines=['滚动、多起点验证：完整结果','',f'完成{expected}次配对：4个外层年度 × 3个GRU初始化。每个切点重拟合标准化、GRU及码本。',
        f"主要规则：仅用前一年在0–3轮中选择修正；离散相对GRU：赢{primary['wins']}次、输{primary['losses']}次、持平{primary['ties']}次。",
        f"平均年度片段累计收益差：{primary['mean_cumulative_return_difference']*100:.4f}个百分点；{primary['positive_year_means']}/4年种子均值为正。",
        '是否通过预先设定的稳定性门槛：'+str(primary['passes_predeclared_robustness_gate']),
        '',yearly.to_string(index=False),'',json.dumps(summaries,indent=2),
        '', '提示：以上年度片段净收益不是拼接的连续实盘收益；3种子共享市场，不能当作12个独立市场样本。',
        '区间先同日平均种子差，再按年内20日区块抽样；是年化日均收益差区间，不是累计收益差区间。',
        '历史年份曾参与开发；新折内训练无未来数据不等于全新独立最终测试。2025–2026仍不评分。']
    (out/'results.txt').write_text('\n'.join(lines)+'\n')
    files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob('*')) if p.is_file() and p.name not in ['artifact_hashes.json','workflow_hashes.json']}
    (out/'artifact_hashes.json').write_text(json.dumps(files,indent=2))
    workflow=[ROOT/'scripts/report_rolling_audit.py',ROOT/'scripts/run_rolling_audit.py',ROOT/'tests/test_rolling_data.py',ROOT/'tests/test_rolling_report.py']
    (out/'workflow_hashes.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in workflow},indent=2))
    print('\n'.join(lines[:7]),flush=True);print(tests.stdout,flush=True)
if __name__=='__main__':main()
