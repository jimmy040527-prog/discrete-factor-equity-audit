# Small Discrete Corrections to Frozen GRU Forecasts
## A Nested Rolling Study of U.S. Equity Portfolios

**Independent research note — 15 December 2026.** This is a completed empirical audit with a negative main finding, not a claim of a new state-of-the-art model or a peer-reviewed publication.

### Abstract

We test whether a lightweight discrete-state correction improves an already trained GRU return forecaster after transaction costs. The correction uses a fixed 32-centroid codebook fitted to standardized training representations and a zero-initialized linear head with 32 trainable coefficients. A matched continuous correction has the same trainable parameter count and training objective. We evaluate four annual outer periods, 2021–2024, under three GRU initializations, producing 12 paired experiments. Each cutoff rebuilds input normalization, trains the GRU from scratch, and refits the latent normalization and codebook. All checkpoint choices use the preceding inner year. Under the primary selection rule, the discrete correction wins once, loses six times, and ties five times against its matched frozen-GRU baseline. Its mean annual-segment cumulative-return difference is −0.3074 percentage points. A dependence-aware paired block interval includes zero. Fixed-three-epoch results also fail to establish an improvement. The findings do not support replacing the baseline with this correction, and illustrate the difference between an encouraging development checkpoint and repeatable portfolio value.

### 1. Question and scope

**Question:** conditional on a fixed, pretrained continuous return predictor, do small discrete-state corrections deliver incremental net portfolio value across time periods and training initializations?

Three ideas are separated: preserving a useful continuous forecast, adding a correction, and quantizing the correction inputs. The project tests a particular implementation and budget. It does not test every use of vector quantization in finance.

This implementation is independent of the original PRISM-VQ code. The final candidate uses KMeans centroids, not a full VQ-VAE; it has no reconstruction objective, cross-asset Transformer, financial-prior branch, or MoE routing. The earlier minimal code-only prediction head should not be confused with the richer stock-specific architecture in PRISM-VQ.

### 2. Data and trading clock

The fixed universe comprises 50 securities selected by end-2015 CRSP market capitalization. Share classes are preserved; it is not a current-constituent S&P 500 backfill or a dynamically reconstituted index. CRSP supplies the historical selection and one-time identifier bridge; LSEG supplies daily market inputs. SEC and issuer releases document particular corporate events. Celgene leaves the observed universe before the outer evaluation periods, leaving 49 observable securities in those periods.

The input is 20 sessions by eight price-volume features: total return, supplier-adjusted price return, intraday return, range, log dollar volume, relative volume, five-session momentum, and 20-session volatility. Financial fundamentals and industry neutrality are not part of this experiment.

A decision uses information through close t. Execution occurs at close t+1. Earned returns run from t+2 through t+6, with a five-session rebalance stride. Labels are purged by their exit dates at fit/inner/outer boundaries. Historical input windows may overlap a boundary because their observations are already available.

The market cache extends beyond the evaluation period, but **2025–2026 is not scored**. Current-vintage vendor history is not equivalent to a fully point-in-time database of all original data releases.

### 3. Model and controls

The baseline is a GRU with hidden dimension 32 and a linear five-session return head. At each cutoff, it is trained from a fresh initialization using AdamW (learning rate 0.001, weight decay 0.0001), batch size64, at most30 epochs, patience5, and gradient clipping1. Checkpoint selection minimizes MSE in the inner year.

Write the frozen forecast as `f(x)` and its representation as `z(x)`. Latent standardization uses fit-period observations. KMeans learns32 centroids with10 restarts and fixed algorithm seed42 on fit-period representations.

- **Baseline:** `prediction = f(x)`.
- **Continuous correction:** `prediction = f(x) + beta.T @ standardized_z(x)`.
- **Discrete correction:** `prediction = f(x) + beta.T @ nearest_centroid(standardized_z(x))`.

Both correction heads are bias-free, have32 trainable parameters, and start at zero. The GRU, latent normalization and centroids remain frozen. Matching trainable parameters does not match all storage or functional complexity: the discrete arm includes an extra fixed nonlinear mapping and dictionary.

Corrections train for3 epochs with AdamW, learning rate0.00001, weight decay0, and gradient clipping1. The loss is the negative log of the realized post-fee holding-period wealth factor plus `1000 * mean(correction**2)`. There is no KL term in this final paired audit. Holdings carry forward, but gradients through earlier holdings are detached; this is a rolling single-period training objective, not full-horizon dynamic programming.

### 4. Portfolio and accounting

The differentiable allocation layer balances predicted five-session return, covariance risk, and proportional trading costs. It is long-only, fully invested, and capped at10% per security. The risk-aversion coefficient is10. Risk uses60 trailing daily total returns, diagonal shrinkage and a numerical ridge, scaled to a five-session horizon.

The optimizer receives holdings drifted only to the decision close. Realized execution costs use holdings drifted to the next execution close; that later drift enters the realized loss, not the decision inputs.

Buy and sell costs are each5bps. Fees are solved through an exact self-financing equation on post-fee wealth, rather than subtracting an approximate fee and assuming the original target remains funded. Initial purchases and final liquidation are charged. A separate NumPy currency-holdings calculation reconstructs every saved outer NAV and fee path. Cash earns zero, and vendor total returns represent reinvested distributions. Borrowing, shorting and taxes are absent.

### 5. Nested rolling design

| Outer evaluation | Fit period | Inner selection |
|---|---|---|
| 2021 | 2016–2019 | 2020 |
| 2022 | 2016–2020 | 2021 |
| 2023 | 2016–2021 | 2022 |
| 2024 | 2016–2022 | 2023 |

Each row is repeated with GRU seeds42,43,44. These seeds change actual GRU initialization and supervised batch order; this is not merely changing a codebook seed. The same three initial parameter draws recur across cutoffs, so there are12 independently fitted models but not12 distinct initialization draws or independent market histories.

The **primary rule** selects correction epoch0–3 using inner-year net return only. Epoch0 means no correction. The **secondary rule** always uses epoch3. No outer-year return chooses a checkpoint, seed, or parameter. Both continuous and discrete corrections use the same rules.

Annual outer periods start in cash and liquidate at the end. They are reported as annual trading segments; they are not silently stitched through purging gaps into a continuous live strategy.

The operating robustness gate was recorded before these runs: at least9/12 positive discrete-minus-GRU net-return differences, at least3/4 positive year-average differences, positive overall mean difference, and a positive lower endpoint of the paired block interval. This is an exploratory screening standard, not a general theorem of profitability.

### 6. Results

#### 6.1 Primary comparison: previous-year selection

| Outer year | GRU net return, mean over seeds | Discrete correction, mean over seeds | Paired difference, pp |
|---|---:|---:|---:|
| 2021 | 21.7964% | 21.7964% | 0.0000 |
| 2022 | −0.8606% | −0.7657% | +0.0949 |
| 2023 | 3.5456% | 2.3559% | −1.1897 |
| 2024 | 6.3817% | 6.2471% | −0.1346 |

These are averages of paired experiments, not the return of a separately executed seed ensemble.

Across12 pairs, the discrete correction **wins1, loses6, ties5**. All five ties follow selection of epoch0. Mean annual-segment cumulative-return difference is **−0.3074pp**, with only one positive year-average difference. The predeclared robustness gate fails.

For uncertainty, paired daily return differences are averaged across the three shared-market seeds, then resampled in20-session moving blocks **within each year**, with2000 draws. The95% interval for the annualized arithmetic daily-return difference is approximately **[−0.7540,+0.1151]pp**. This is not an interval for the mean cumulative-return difference or a CAGR spread.

#### 6.2 Fixed-budget and continuous-control checks

| Comparison | Wins / losses / ties | Mean annual-segment return difference, pp |
|---|---:|---:|
| Selected discrete vs GRU | 1 / 6 / 5 | −0.3074 |
| Fixed-epoch3 discrete vs GRU | 5 / 7 / 0 | −0.3097 |
| Selected discrete vs continuous | 5 / 6 / 1 | +0.2522 |
| Fixed-epoch3 discrete vs continuous | 7 / 5 / 0 | +0.2178 |

All corresponding paired block intervals include zero. Modestly outperforming some continuous corrections does not establish improvement over the unchanged GRU. Tables of Sharpe, drawdown and fee differences are included in the accompanying CSV files rather than replacing the return comparison with whichever metric looks favorable.

![Rolling return differences](figures/rolling_differences.png)

#### 6.3 Why the earlier candidate is not the main result

An earlier development experiment selected epoch2 on the already studied2022–2024 validation period and produced35.43% cumulative net return versus33.58% for its GRU baseline. Its fixed epoch3 result was33.37%. Those figures remain recorded, but are not independent test evidence. The nested audit uses newly trained fold-specific baselines; its annual results must not be compared numerically with the earlier two-to-three-year aggregate as if only the correction changed.

### 7. Interpretation and limitations

The supported conclusion is narrow: **this particular small discrete correction, fitting procedure and budget do not establish repeatable net value over the matched frozen GRU.** The data do not prove that all discrete representations are ineffective, that one failure mechanism is responsible, or that the baseline itself is a deployable alpha strategy.

Important limitations include a small fixed universe; only four outer market years; three initialization seeds sharing the same market paths; historical years previously used during project development; fixed rather than estimated trading costs; current-vintage vendor histories; and the distinction between return prediction and economic portfolio value. Block intervals do not correct for researcher selection or earlier repeated development.

Terminal accounting remains unresolved for Celgene's historical CVR and Walgreens' nontransferable contingent right. Crossing supervised labels and portfolio decisions are explicitly excluded from the affected training history, creating event-conditioned sampling. No entire security is deleted for failing to survive. Unknown proceeds are not set to zero. The chosen inner/outer evaluation years do not cross those events; a full-history or2025–2026 portfolio claim remains blocked.

### 8. Reproducibility and contribution

The full local audit passes46 tests. Sixty annual NAV/fee ledgers are independently reconstructed, with maximum absolute NAV error about2.38e−14. Initial-state hashes demonstrate seed changes; traces verify fit-only scaling, boundary purging, inner-only selection, frozen parameters, head-size matching, checkpoint reloads, and immutable inputs/protocol/code.

From an authorized local project with the required private cache:

```bash
conda activate prism-vq
python scripts/run_rolling_audit.py
# Explicitly resume all training and rebuild the report:
python scripts/run_rolling_audit.py --train
```

A code-only public copy can run the synthetic/model tests, but cannot reproduce licensed-data results without authorized input data. No raw vendor prices, private credentials, fitted models or prediction-level private datasets are bundled in the shareable archive.

The contribution of this note is the **controlled negative audit and reproducible research process**, not component novelty or a superior trading strategy. It demonstrates data engineering, model implementation, nested evaluation, transaction accounting, hypothesis testing and willingness to retain unfavorable results.

### References and positioning

- Kim and Song. *Vector-Quantized Discrete Latent Factors Meet Financial Priors: Dynamic Cross-Sectional Stock Ranking Prediction for Portfolio Construction*. IJCAI2026. https://ijcai.org/proceedings/2026/492
- Dewage, De Silva and Mondal. *Hybrid Neural-Classical Correction for Frozen Time Series Foundation Models: A Comprehensive Ablation Study on High-Frequency Stock Prediction*.2026 preprint. https://arxiv.org/abs/2608.08825
- Wang et al. *Learning tilt intensity and direction in end-to-end portfolio optimization with dual-space governance*.2026 preprint. https://arxiv.org/abs/2612.12578
- Wang and Hasuike. *Decision-Induced Ranking Explains Prediction Inflation and Excessive Turnover in SPO-Based Portfolio Optimization*.2026 preprint. https://arxiv.org/abs/2605.01176
- Abou Hamad et al. *Does End-to-End Portfolio Optimization Always Need Constrained Decision-Focused Learning?*.2026 preprint. https://arxiv.org/abs/2612.02021

These references motivate boundaries and controls. Their reported returns are not directly comparable with this experiment, and this note does not claim to reproduce their full architectures or outperform them.
