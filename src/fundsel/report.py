"""Write the run's tables, figures and summary, and print the headline numbers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import factors as F
from . import plots as P
from .config import years

NAMES = {"pca": "PCA-6 + RP", "ae": "AE-6 + RP", "rf": "RF-6 + RP", "raw": "Raw-30 + RP"}
ORDER = ["PCA-6 + RP", "AE-6 + RP", "RF-6 + RP", "Raw-30 + RP", "Sharpe-12m + RP", "PCA-6 + EW", "Universe EW",
         "CSI Equity Fund Index", "Equal-weight return proxy", "CSI 300 TR"]


def save_tables(r, out: Path) -> None:
    r.metrics.to_csv(out / "metrics.csv")
    r.ic_table.to_csv(out / "ic_summary.csv")
    r.yearly.to_csv(out / "yearly_returns.csv")
    if r.sensitivity:
        pd.concat(r.sensitivity, names=["method"]).to_csv(out / "sensitivity.csv")
    pd.DataFrame(r.ics).to_csv(out / "oos_ic_monthly.csv")
    pd.DataFrame({name: s.nav for name, s in r.strategies.items()}).to_csv(out / "nav_daily.csv")
    fund_names = r.ds.md.funds.set_index("code")["name"]
    for name in ("PCA-6 + RP", "AE-6 + RP"):
        if name in r.strategies and len(r.strategies[name].holdings):
            holdings = r.strategies[name].holdings
            holdings = holdings.assign(name=holdings["code"].map(fund_names))
            holdings.to_csv(out / f"holdings_{name.split()[0]}.csv", index=False, encoding="utf-8-sig")
    with open(out / "walkforward_log.json", "w", encoding="utf-8") as f:
        json.dump({m: res.log for m, res in r.wf.items()}, f, ensure_ascii=False, indent=2, default=str)


def save_summary(r, out: Path, minutes: float) -> None:
    summary = {"config": r.cfg.to_dict(), "data_report": r.ds.md.report, "windows": r.windows,
               "first_trading_day": str(r.first_day.date()), "minutes": minutes}
    with open(out / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)


def save_figures(r, figs: Path) -> None:
    strategies, bench = r.strategies, r.benchmark_name
    cfg = r.cfg
    main_end = pd.Timestamp(cfg.test_end)
    after_main = (main_end + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    main, full = years(cfg.test_start, cfg.test_end), years(cfg.test_start, cfg.holdout_end)
    hold = years(after_main, cfg.holdout_end)
    curves = [n for n in ["PCA-6 + RP", "AE-6 + RP", "RF-6 + RP", "Raw-30 + RP", "Sharpe-12m + RP",
                          "Universe EW", bench, "CSI 300 TR"] if n in strategies]
    P.nav_curves({n: strategies[n].nav.loc[r.first_day:main_end] for n in curves},
                 figs / "nav_main.png", f"Out-of-sample net value, {main}")
    P.nav_curves({n: strategies[n].nav for n in curves}, figs / "nav_full.png",
                 f"Out-of-sample net value, {full} (shaded: {hold} hold-out)", shade_from=after_main)
    drawdown = [n for n in ["PCA-6 + RP", "AE-6 + RP", bench] if n in strategies]
    P.drawdowns({n: strategies[n].returns for n in drawdown}, figs / "drawdowns.png", f"Drawdowns, {full}")
    yearly = [n for n in ["PCA-6 + RP", "AE-6 + RP", "Raw-30 + RP", bench] if n in strategies]
    P.yearly_bars(r.yearly[yearly], figs / "yearly_returns.png", "Calendar-year returns")
    P.cumulative_ic(r.ics, figs / "cumulative_ic.png", "Out-of-sample Rank IC, accumulated month by month")
    if "pca" in r.wf:
        _save_pca_figures(r, figs, main_end.year)
    _save_factor_correlation(r, figs)


def _save_pca_figures(r, figs: Path, last_main_year: int) -> None:
    year = max(y for y in r.wf["pca"].reducers if y <= last_main_year)
    pca = r.wf["pca"].reducers[year].pca
    loadings = pd.DataFrame(pca.components_.T, index=F.FACTOR_NAMES,
                            columns=[f"PC{i + 1}" for i in range(pca.n_components_)])
    loadings.to_csv(figs.parent / f"pca_loadings_{year}.csv")
    P.heatmap(loadings, figs / "pca_loadings.png", f"PCA loadings (model trained for {year})",
              vmax=float(np.abs(loadings.values).max()), fmt=".2f", figsize=(6.5, 8.5))
    P.explained_variance(pca.explained_variance_ratio_.tolist(), figs / "pca_explained_variance.png",
                         f"PCA explained variance (model trained for {year})")


def _save_factor_correlation(r, figs: Path) -> None:
    panel = r.ds.panel_raw
    training_years = panel[panel["date"] < pd.Timestamp(r.cfg.test_start)]
    corr = training_years.groupby("date")[F.FACTOR_NAMES].corr(method="spearman").groupby(level=1).mean()
    corr = corr.loc[F.FACTOR_NAMES, F.FACTOR_NAMES]
    P.heatmap(corr, figs / "factor_corr.png",
              "Average cross-sectional Spearman correlation (training years)", figsize=(9, 8))


def print_report(r, out: Path, minutes: float) -> None:
    pd.set_option("display.width", 220, "display.max_columns", 20)
    cols = ["cagr", "excess_pts", "sharpe", "max_dd", "info_ratio", "monthly_hit_rate"]
    for window in r.windows:
        print(f"\n================ out-of-sample {window} ================")
        print(r.metrics.loc[window, cols].to_string(float_format=lambda v: f"{v:.3f}"))
    print("\ncalendar-year returns:\n", r.yearly.to_string(float_format=lambda v: f"{v:+.1%}"))
    print("\nout-of-sample Rank IC:\n", r.ic_table.to_string(float_format=lambda v: f"{v:.3f}"))
    if r.sensitivity:
        print(f"\nsensitivity, {years(r.cfg.test_start, r.cfg.test_end)} (scores fixed, settings varied):\n",
              pd.concat(r.sensitivity, names=["method"]).to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\nall results saved to {out.resolve()}  ({minutes} min)")
