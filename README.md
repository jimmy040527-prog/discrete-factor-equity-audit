# Frozen GRU + Discrete-State Corrections: A Negative-Result Research Audit

A Python/PyTorch research project on whether small discrete corrections improve a frozen stock-return forecaster after trading costs.

**Main finding:** in12 paired annual experiments (2021–2024 ×3 GRU initializations), previous-year-selected discrete corrections win1, lose6 and tie5 against their matched GRU baselines. Mean annual-segment return difference: **−0.3074 percentage points**. This project does **not** establish stable outperformance.

## Read the study

- [Research report](research/frozen_gru_vq/REPORT.md)
- [中文摘要](research/frozen_gru_vq/SUMMARY_CN.txt)
- [Paired yearly results](research/frozen_gru_vq/tables/year_summary.csv)

![Nested rolling audit](research/frozen_gru_vq/figures/rolling_differences.png)

## Research skills demonstrated

- Historical security/identifier handling and causal financial feature windows.
- PyTorch GRU, vector quantization and matched residual adapters.
- Differentiable constrained allocation and transaction-cost accounting.
- Nested time splits, independent initialization checks and explicit negative results.
- Independent NAV/fee reconstruction and reproducibility hashes.

The final candidate uses a fixed KMeans codebook and a32-parameter correction, not the full PRISM-VQ architecture. No claim of component originality or state-of-the-art performance is made.

## Quick start

Tested with Python3.11 and PyTorch2.4.1. Install the supplied requirements files into an isolated environment. A small code-only test subset does not need vendor data:

```bash
python -m pip install -r requirements.txt -r requirements-portfolio.txt -r requirements-experiments.txt
python -m pytest tests/test_gru.py tests/test_vq.py tests/test_anchor.py tests/test_portfolio.py tests/test_residual_vq.py tests/test_matched_correction.py tests/test_rolling_data.py tests/test_rolling_report.py -q
```

Full empirical reproduction additionally requires an authorized LSEG/WRDS cache matching the documented schemas and identifiers. See `configs/rolling_audit.json`, `training/rolling_data.py` and the study report. The repository intentionally does not include those datasets or fitted checkpoints. The local full experiment passed46 tests; code-only tests are a smaller subset.

## Scope

No2025–2026 holdout performance is reported. Event accounting remains unresolved for two terminal rights. Four historical evaluation years were previously used during development; nested fitting removes within-fold time leakage, not researcher selection bias. Costs are assumed5bps per side, not estimated execution costs.

## Publication status

Independent research note and portfolio project, not a peer-reviewed publication. Code licensing has not been selected; no rights to vendor data are conveyed.
