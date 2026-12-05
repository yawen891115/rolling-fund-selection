"""Walk-forward validation (expanding window, yearly retraining).

Timeline for the model that predicts 2020:

    |<---------------- training window (expanding, starts 2015-12) ---------------->|  |<- test: 2020 ->|
    |<---------- train fold ---------->| gap 1m |<------- validation fold: 12m ------>|  | 12 month-ends   |
                                       embargo                               cutoff = last trading day of 2019

Each year:
  1. fit the reducer (PCA / autoencoder) on the train fold; Optuna picks LightGBM hyper-parameters
     by mean Rank IC on the validation fold
  2. refit reducer + LightGBM with those parameters on train + validation
  3. score the next 12 month-ends -> pure out-of-sample predictions
  4. roll forward one year

Hard rule: a training sample is used only if its label was already known at the cutoff
(label_end <= cutoff); otherwise the model would peek at the future.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .factors import FACTOR_NAMES
from .model import make_lgbm, rank_ic_by_date, tune_lgbm
from .reduce import make_reducer


@dataclass
class WFResult:
    method: str
    scores: pd.DataFrame                     # date, code, score (test period only)
    oos_ic: pd.Series                        # Rank IC per out-of-sample signal date
    log: list = field(default_factory=list)  # one record per retrain
    reducers: dict = field(default_factory=dict)


def oos_signal_dates(signal_dates: pd.DatetimeIndex, start: str, end: str) -> pd.DatetimeIndex:
    """Signal dates whose holding period falls inside [start, end]: from the last month-end before
    `start` up to the month-end before the month of `end`."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    first = signal_dates[signal_dates < start].max()
    sel = signal_dates[(signal_dates >= first) & (signal_dates <= end)]
    return sel[~((sel.year == end.year) & (sel.month == end.month))]


def retrain_blocks(sig: pd.DatetimeIndex, calendar: pd.DatetimeIndex, lag: int) -> dict[int, pd.DatetimeIndex]:
    """Group test signals by the calendar year of their execution day; the first signal of each
    group is that retrain's cutoff."""
    pos = calendar.searchsorted(sig) + lag
    observed = pos < len(calendar)
    sig = sig[observed]
    years = calendar[pos[observed]].year
    return {int(y): sig[years == y] for y in sorted(set(years))}


def _features(df: pd.DataFrame) -> np.ndarray:
    return df[FACTOR_NAMES].to_numpy(dtype="float32")


def _labeled_rows(data: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    return data[data["y"].notna() & data["date"].isin(dates)]


def split_dates(all_dates, label_end, cutoff, cfg):
    """Signal dates usable at `cutoff` (label already known), then the train fold and validation fold."""
    known = all_dates[(all_dates < cutoff) & (label_end.reindex(all_dates).to_numpy() <= cutoff)]
    valid = known[-cfg.valid_months:]
    train = known[: -(cfg.valid_months + cfg.embargo_months)]
    return known, train, valid


def _tune(data, train_dates, valid_dates, method, cfg):
    """Fit the reducer on the train fold; Optuna picks LightGBM parameters on the validation fold."""
    sub, val = _labeled_rows(data, train_dates), _labeled_rows(data, valid_dates)
    reducer = make_reducer(method, cfg).fit(_features(sub), _features(val), y=sub["y"].to_numpy())
    params, valid_ic, _ = tune_lgbm(reducer.transform(_features(sub)), sub["y"].to_numpy(),
                                    reducer.transform(_features(val)), val["y"].to_numpy(),
                                    val["date"].to_numpy(), cfg.lgbm_trials, cfg.seed)
    ae_params = getattr(reducer, "params", None) if method == "ae" else None
    return params, valid_ic, ae_params, len(val)


def _refit_and_score(data, known_dates, block, method, params, ae_params, cfg):
    """Refit reducer + LightGBM on every known label, then score the signal dates in `block`."""
    full = _labeled_rows(data, known_dates)
    X_full = _features(full)
    reducer = make_reducer(method, cfg, ae_params=ae_params).fit(X_full, y=full["y"].to_numpy())
    model = make_lgbm(params, cfg.seed).fit(reducer.transform(X_full), full["y"].to_numpy())
    test = data[data["date"].isin(block)]
    pred = model.predict(reducer.transform(_features(test)))
    info = {"n_train_rows": int(len(full)), "n_test_rows": int(len(test)),
            "reducer": reducer.info(X_full),
            "feature_importance_gain": [round(float(v), 1) for v in
                                        model.booster_.feature_importance("gain")]}
    return test, pred, reducer, info


def _retrain(data, label_end, all_dates, year, block, method, cfg, test_end):
    """One yearly retrain: tune, refit, score. Returns scores, out-of-sample Rank IC, log entry, reducer."""
    t0 = time.time()
    cutoff = block[0]
    known, train, valid = split_dates(all_dates, label_end, cutoff, cfg)
    params, valid_ic, ae_params, n_valid_rows = _tune(data, train, valid, method, cfg)
    test, pred, reducer, info = _refit_and_score(data, known, block, method, params, ae_params, cfg)
    scores = pd.DataFrame({"date": test["date"].to_numpy(), "code": test["code"].to_numpy(), "score": pred})
    ic = rank_ic_by_date(test["date"], test["fwd_ret"], pred)       # evaluation only
    ic = ic[label_end.reindex(ic.index) <= pd.Timestamp(test_end)]
    entry = {"method": method, "test_year": year, "cutoff": str(cutoff.date()),
             "train_period": [str(known[0].date()), str(known[-1].date())],
             "n_train_rows": info["n_train_rows"], "n_valid_rows": n_valid_rows,
             "n_test_rows": info["n_test_rows"], "valid_ic": round(valid_ic, 4),
             "oos_ic_mean": round(float(ic.mean()), 4), "best_params": params,
             "reducer": info["reducer"], "feature_importance_gain": info["feature_importance_gain"],
             "seconds": round(time.time() - t0, 1)}
    return scores, ic, entry, reducer


def run_walk_forward(data: pd.DataFrame, label_end: pd.Series, calendar: pd.DatetimeIndex,
                     cfg, method: str, test_end: str, verbose: bool = True) -> WFResult:
    """data: long table [date, code, 30 standardized factors, fwd_ret, y] with y = next-month percentile."""
    all_dates = pd.DatetimeIndex(sorted(data["date"].unique()))
    sig = oos_signal_dates(all_dates, cfg.test_start, test_end)
    res = WFResult(method=method, scores=pd.DataFrame(), oos_ic=pd.Series(dtype=float))
    score_frames, monthly_ics = [], []
    for year, block in retrain_blocks(sig, calendar, cfg.exec_lag).items():
        scores, ic, entry, reducer = _retrain(data, label_end, all_dates, year, block, method, cfg, test_end)
        score_frames.append(scores)
        monthly_ics.append(ic)
        res.log.append(entry)
        res.reducers[year] = reducer
        if verbose:
            print(_progress_line(entry, ic), flush=True)
    res.scores = pd.concat(score_frames, ignore_index=True)
    res.oos_ic = pd.concat(monthly_ics)
    return res


def _progress_line(entry: dict, ic: pd.Series) -> str:
    info = entry["reducer"]
    repr_summary = info.get("cum_explained", info.get("recon_r2", ""))
    return (f"    [{entry['method']}] {entry['test_year']}: "
            f"train {entry['train_period'][0]}..{entry['train_period'][1]} ({entry['n_train_rows']} rows)  "
            f"valid IC {entry['valid_ic']:+.3f}  OOS IC {ic.mean():+.3f}  repr {repr_summary}  {entry['seconds']}s")
