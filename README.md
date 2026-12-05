# Rolling Fund Selection

Can factors computed from fund NAVs pick next month's winners among Chinese equity funds? A walk-forward backtest
compares **PCA**, a **PyTorch autoencoder**, **random-forest feature selection** and the **raw 30 factors**, each
feeding LightGBM, then holds the 10 top-ranked funds at risk-parity weights. The learned factors showed no ranking skill.

*A 2026 public-data version of the Jul–Sep 2023 internship study; the internship's own code and data are not included.
Nothing after 2023-09-30 is read.*

## Method

30 NAV factors (momentum, risk, risk-adjusted return, CAPM attribution, consistency) → 6 features by PCA, autoencoder
or random-forest selection, or all 30 → LightGBM (Optuna, 25 trials) predicts next month's return percentile → top 10
funds (top-20 holding buffer) → risk-parity weights (L-BFGS-B, Ledoit-Wolf covariance) → trades at the next day's NAV
with 0.15% buy and 0.5% sell fees.

Models retrain every January on an expanding window with a 1-month embargo; a label is used only once it is known.
1,865 funds, 411 to 1,849 eligible per month.

## Results

Out of sample, after fees, against the CSI Equity Fund Index (930950). The hold-out is January to September 2023,
annualized.

| Strategy | 2019–2022 CAGR | vs index | Sharpe | Max drawdown | 2023 hold-out | vs index |
|---|---:|---:|---:|---:|---:|---:|
| PCA-6 → LightGBM + risk parity | 19.0% | +2.6 pts | 0.79 | -36.6% | -17.1% | -3.7 pts |
| Autoencoder-6 → LightGBM + risk parity | 12.0% | -4.4 pts | 0.53 | -40.7% | -16.7% | -3.2 pts |
| Random-forest 6 → LightGBM + risk parity | 23.6% | +7.2 pts | 0.93 | -34.6% | -14.0% | -0.5 pts |
| Raw 30 → LightGBM + risk parity | 23.3% | +6.9 pts | 0.98 | -35.1% | -11.3% | +2.2 pts |
| Trailing 12-month Sharpe + risk parity | 15.0% | -1.4 pts | 0.67 | -34.4% | -2.0% | +11.5 pts |
| All eligible funds, equal weight | 21.4% | +5.0 pts | 0.97 | -29.9% | -12.0% | +1.4 pts |
| CSI Equity Fund Index | 16.4% | n/a | 0.76 | -33.2% | -13.4% | n/a |
| CSI 300 Total Return | 9.5% | -6.9 pts | 0.47 | -37.2% | -3.4% | +10.0 pts |

![Out-of-sample net value, 2019-2022](results/figures/nav_main.png)

- **No ranking skill.** Mean monthly out-of-sample Rank IC is between -0.03 and +0.03 for every model (47 months,
  2019–2022): PCA -0.023, autoencoder -0.025, random forest -0.013, raw 30 +0.014.
- **The universe does the work.** Holding every eligible fund at equal weight beat PCA-6 and the autoencoder; most of
  the excess over the index comes from the fund universe, not the models.
- **Gaps between models are noise-sized.** An earlier run of this code (data through 2024, before the random-forest
  variant was added) gave PCA-6 20.5% a year, 1.5 points from this run.
- **Costs matter.** PCA-6 would earn 26.8% with zero fees, 11.6% with double fees and 23.2% with quarterly rebalancing
  (`results/sensitivity.csv`).
- **The hold-out is no better.** PCA-6 and the autoencoder trailed the index by 3 to 4 points from January to September 2023.

## Run it

```bash
pip install -r requirements.txt
python -m pytest tests -q                                 # 18 tests
python run_pipeline.py --quick --out-dir outputs/quick    # fewer tuning trials
python run_pipeline.py --out-dir outputs/full             # about 23 minutes on 2 CPU cores
```

`results/` holds the reference run: metrics, daily net values, dated holdings, monthly IC, the walk-forward log and
figures. `tests/test_bundled_results.py` replays the committed holdings against the committed net values. CI runs the
tests and a synthetic smoke run.

## Data

`data/raw/` has 3.1 million daily NAVs of 2,233 Eastmoney funds (2014–2024) and three CSI benchmarks; the experiment
stops at 2023-09-30 (a test checks it). Funds liquidated before 2024 are missing, and fund types are current labels, so
survivorship bias can flatter every strategy. Sources, rules and terms: [data/README.md](data/README.md).

| Path | Contents |
|---|---|
| `src/fundsel/` | Factors, PCA / autoencoder / random-forest reduction, LightGBM, walk-forward, risk parity, backtest, metrics |
| `run_pipeline.py` | End-to-end run, writes `results/` |
| `scripts/download_data.py` | Rebuild the dataset from the providers |

MIT license for the code.
