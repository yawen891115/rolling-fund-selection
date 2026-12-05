"""End-to-end run: data -> 30 factors -> labels -> walk-forward -> portfolios -> metrics -> files.

Evaluation windows (all out-of-sample; the dates come from Config):
    2019-2022       main window
    2023 hold-out   Jan-Sep 2023, same annual retraining rule
    2019-2023       both together
The backtest is causal, so the 2019-2022 slice of one continuous run equals a run that stops in 2022.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as BT
from . import data as D
from . import factors as F
from . import metrics as M
from . import report
from . import walkforward as WF
from .config import Config, years
from .model import rank_ic_by_date
from .report import NAMES, ORDER
from .sensitivity import run_sensitivity


@dataclass
class Dataset:
    md: D.MarketData
    panel_raw: pd.DataFrame      # the 30 raw factors per (month-end, fund)
    data: pd.DataFrame           # standardized factors + next-month return (fwd_ret) + percentile label (y)
    fwd_long: pd.DataFrame
    label_end: pd.Series         # day on which each signal date's label becomes known
    all_dates: pd.DatetimeIndex


@dataclass
class Results:
    cfg: Config
    ds: Dataset
    wf: dict                     # method -> WFResult
    ics: dict                    # model name -> monthly out-of-sample Rank IC
    strategies: dict             # name -> BacktestResult (portfolios and benchmarks)
    bench_ret: pd.Series
    benchmark_name: str
    first_day: pd.Timestamp
    windows: dict
    metrics: pd.DataFrame
    ic_table: pd.DataFrame
    yearly: pd.DataFrame
    sensitivity: dict


def evaluation_windows(cfg: Config) -> dict[str, tuple[str, str]]:
    after_main = (pd.Timestamp(cfg.test_end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return {years(cfg.test_start, cfg.test_end): (cfg.test_start, cfg.test_end),
            f"{years(after_main, cfg.holdout_end)} hold-out": (after_main, cfg.holdout_end),
            years(cfg.test_start, cfg.holdout_end): (cfg.test_start, cfg.holdout_end)}


# ---------------------------------------------------------------------------
# 1-3. data, factors, labels
# ---------------------------------------------------------------------------
def build_dataset(cfg: Config) -> Dataset:
    print("[1/6] loading data ...", flush=True)
    md = D.load_market_data(cfg)
    print("      ", json.dumps(md.report, ensure_ascii=False))

    print("[2/6] computing 30 factors at every month-end ...", flush=True)
    signal_dates = D.month_ends(md.calendar, cfg.first_signal, cfg.holdout_end)
    panel_raw = F.build_factor_panel(md.R, md.bench, signal_dates, cfg.rf, cfg.min_history_days)
    panel_std = F.cross_sectional_standardize(panel_raw, F.FACTOR_NAMES, cfg.winsor_q)
    panel_std = panel_std.astype({name: "float32" for name in F.FACTOR_NAMES})
    n_per_date = panel_raw.groupby("date").size()
    print(f"       {panel_raw['date'].nunique()} month-ends, {n_per_date.min()}-{n_per_date.max()} eligible funds "
          f"per date, {len(panel_raw):,} rows")

    print("[3/6] labels: next-month return percentile ...", flush=True)
    fwd = D.forward_returns(md.R, signal_dates, cfg.exec_lag)
    fwd_long = fwd.stack().rename("fwd_ret").reset_index()
    fwd_long.columns = ["date", "code", "fwd_ret"]
    data = panel_std.merge(fwd_long, on=["date", "code"], how="left")
    data["y"] = data.groupby("date")["fwd_ret"].rank(pct=True)
    label_end = D.label_end_dates(md.calendar, signal_dates, cfg.exec_lag)
    all_dates = pd.DatetimeIndex(sorted(data["date"].unique()))
    return Dataset(md, panel_raw, data, fwd_long, label_end, all_dates)


# ---------------------------------------------------------------------------
# 4. models and the trailing-Sharpe baseline
# ---------------------------------------------------------------------------
def train_models(ds: Dataset, cfg: Config) -> dict:
    print("[4/6] walk-forward: yearly retrain (reducer + Optuna-tuned LightGBM), monthly OOS scoring ...",
          flush=True)
    return {m: WF.run_walk_forward(ds.data, ds.label_end, ds.md.calendar, cfg, m, cfg.holdout_end)
            for m in cfg.methods}


def trailing_sharpe_baseline(ds: Dataset, signal_dates: pd.DatetimeIndex, end: str):
    """Non-ML baseline: rank funds by trailing 12-month Sharpe ratio. Returns its scores and monthly Rank IC."""
    panel = ds.panel_raw
    scores = panel[panel["date"].isin(signal_dates)][["date", "code", "sharpe_12m"]]
    scores = scores.rename(columns={"sharpe_12m": "score"})
    joined = scores.merge(ds.fwd_long, on=["date", "code"], how="left")
    ic = rank_ic_by_date(joined["date"], joined["fwd_ret"], joined["score"])
    return scores, ic[ds.label_end.reindex(ic.index) <= pd.Timestamp(end)]


# ---------------------------------------------------------------------------
# 5. portfolios and backtests
# ---------------------------------------------------------------------------
def run_strategies(ds: Dataset, cfg: Config, wf: dict, baseline_scores: pd.DataFrame,
                   signal_dates: pd.DatetimeIndex) -> dict:
    print("[5/6] portfolios (top-10 + risk parity) and daily backtest ...", flush=True)
    R = ds.md.R
    bt_kw = dict(start=cfg.test_start, end=cfg.holdout_end, buy_fee=cfg.buy_fee, sell_fee=cfg.sell_fee,
                 lag=cfg.exec_lag)
    sched_kw = dict(R=R, top_k=cfg.top_k, buffer_k=cfg.buffer_k, cov_lookback=cfg.cov_lookback)
    strategies = {}
    for method, res in wf.items():
        name = NAMES[method]
        strategies[name] = BT.run_backtest(name, R, BT.build_schedule(res.scores, **sched_kw), **bt_kw)
    strategies["Sharpe-12m + RP"] = BT.run_backtest(
        "Sharpe-12m + RP", R, BT.build_schedule(baseline_scores, **sched_kw), **bt_kw)
    if "pca" in wf:   # ablation: same selection, equal weights instead of risk parity
        schedule = BT.build_schedule(wf["pca"].scores, scheme="ew", **sched_kw)
        strategies["PCA-6 + EW"] = BT.run_backtest("PCA-6 + EW", R, schedule, **bt_kw)
    panel = ds.panel_raw
    universe = {s: panel.loc[panel["date"] == s, "code"].tolist() for s in signal_dates}
    strategies["Universe EW"] = BT.equal_weight_universe("Universe EW", R, universe, **bt_kw)
    return strategies


def add_benchmarks(strategies: dict, ds: Dataset, cfg: Config):
    """Add the index benchmarks. Returns the first trading day, the benchmark's daily returns and its name."""
    md, end = ds.md, cfg.holdout_end
    first_day = min(r.nav.index[0] for r in strategies.values())
    bench_ret = md.bench.loc[first_day:pd.Timestamp(end)].fillna(0.0)
    bench_ret.iloc[0] = 0.0
    if md.report["benchmark_source"].startswith("fallback:"):
        name = "Equal-weight return proxy"
        strategies[name] = BT.BacktestResult(name, (1 + bench_ret).cumprod(), bench_ret, pd.DataFrame())
    else:
        name = "CSI Equity Fund Index"
        strategies[name] = BT.index_series(name, md.bench_close[cfg.benchmark], first_day, end)
    if "H00300" in md.bench_close and md.bench_close["H00300"].count() > 250:
        strategies["CSI 300 TR"] = BT.index_series("CSI 300 TR", md.bench_close["H00300"], first_day, end)
    return first_day, bench_ret, name


# ---------------------------------------------------------------------------
# 6. metrics
# ---------------------------------------------------------------------------
def performance_table(strategies: dict, windows: dict, bench_ret: pd.Series, cfg: Config) -> pd.DataFrame:
    rows = []
    for window, (w0, w1) in windows.items():
        sl = slice(pd.Timestamp(w0), pd.Timestamp(w1))
        for name in [n for n in ORDER if n in strategies]:
            result = strategies[name]
            stats = M.perf_stats(result.returns.loc[sl], bench_ret.loc[sl], cfg.rf)
            if len(result.trades):
                trades = result.trades.set_index("date").loc[sl]
                sells = trades.iloc[1:] if w0 == cfg.test_start else trades   # the first purchase has no sells
                stats["avg_turnover"] = float(sells["sell_turnover"].mean())
                stats["total_costs"] = float(trades["cost"].sum())
            rows.append({"window": window, "strategy": name, **stats})
    return pd.DataFrame(rows).set_index(["window", "strategy"])


def ic_table(ics: dict, windows: dict, ds: Dataset) -> pd.DataFrame:
    """Rank IC per window, counting only holding periods that end inside the window."""
    rows = []
    for window, (w0, w1) in windows.items():
        first, last = WF.oos_signal_dates(ds.all_dates, w0, w1)[[0, -1]]
        for name, ic in ics.items():
            sample = ic.loc[first:last]
            complete = sample[ds.label_end.reindex(sample.index) <= pd.Timestamp(w1)]
            rows.append({"window": window, "model": name, **M.ic_summary(complete)})
    return pd.DataFrame(rows).set_index(["window", "model"])


def run(cfg: Config) -> Results:
    out = Path(cfg.out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    np.random.seed(cfg.seed)
    t_start = time.time()

    ds = build_dataset(cfg)
    wf = train_models(ds, cfg)
    signal_dates = WF.oos_signal_dates(ds.all_dates, cfg.test_start, cfg.holdout_end)
    baseline_scores, baseline_ic = trailing_sharpe_baseline(ds, signal_dates, cfg.holdout_end)
    ics = {NAMES[m]: res.oos_ic.sort_index() for m, res in wf.items()}
    ics["Sharpe-12m + RP"] = baseline_ic.sort_index()

    strategies = run_strategies(ds, cfg, wf, baseline_scores, signal_dates)
    first_day, bench_ret, benchmark_name = add_benchmarks(strategies, ds, cfg)

    print("[6/6] metrics, charts, files ...", flush=True)
    windows = evaluation_windows(cfg)
    sensitivity = {NAMES[m]: run_sensitivity(res.scores, ds.md.R, bench_ret, cfg, cfg.test_end)
                   for m, res in wf.items() if m in ("pca", "ae")}
    results = Results(
        cfg=cfg, ds=ds, wf=wf, ics=ics, strategies=strategies, bench_ret=bench_ret,
        benchmark_name=benchmark_name, first_day=first_day, windows=windows,
        metrics=performance_table(strategies, windows, bench_ret, cfg),
        ic_table=ic_table(ics, windows, ds),
        yearly=pd.DataFrame({n: M.yearly_returns(strategies[n].returns) for n in ORDER if n in strategies}),
        sensitivity=sensitivity)
    report.save_tables(results, out)
    report.save_figures(results, out / "figures")
    minutes = round((time.time() - t_start) / 60, 1)
    report.save_summary(results, out, minutes)
    report.print_report(results, out, minutes)
    return results
