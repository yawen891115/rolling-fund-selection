"""30 fund factors, computed at every month-end from daily fund returns and benchmark returns only.

Why NAV-only factors? Holdings, fund size or manager tenure must be used in their point-in-time
version (what was published at that date). Public sources only keep the latest few periods, so using
them historically would leak future information. Daily NAVs are public and fully reconstructible.

Implementation: at trading day t take the last-L-days return window W (L x N matrix, N = funds) and
reduce along the time axis, so one numpy expression yields the factor for every fund at once.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

ANN = 252  # trading days per year

# (name, group, description) -- 30 factors in 5 groups
FACTORS: list[tuple[str, str, str]] = [
    ("ret_1m", "return/momentum", "1-month cumulative return"),
    ("ret_3m", "return/momentum", "3-month cumulative return"),
    ("ret_6m", "return/momentum", "6-month cumulative return"),
    ("ret_12m", "return/momentum", "12-month cumulative return"),
    ("mom_12_1", "return/momentum", "12-1 momentum: past 12 months excluding the latest month"),
    ("ret_24m", "return/momentum", "24-month cumulative return"),
    ("exret_6m", "return/momentum", "6-month return in excess of the benchmark"),
    ("vol_3m", "risk", "3-month annualized volatility"),
    ("vol_12m", "risk", "12-month annualized volatility"),
    ("downvol_12m", "risk", "12-month annualized downside deviation"),
    ("mdd_6m", "risk", "6-month maximum drawdown (negative)"),
    ("mdd_12m", "risk", "12-month maximum drawdown (negative)"),
    ("cvar_12m", "risk", "12-month CVaR: mean of the worst 5% daily returns"),
    ("te_12m", "risk", "12-month tracking error vs the benchmark"),
    ("sharpe_6m", "risk-adjusted", "6-month Sharpe ratio"),
    ("sharpe_12m", "risk-adjusted", "12-month Sharpe ratio"),
    ("sortino_12m", "risk-adjusted", "12-month Sortino ratio"),
    ("calmar_12m", "risk-adjusted", "12-month Calmar ratio: annualized return / |max drawdown|"),
    ("ir_12m", "risk-adjusted", "12-month information ratio: active return / tracking error"),
    ("alpha_12m", "attribution/timing", "CAPM annualized alpha"),
    ("beta_12m", "attribution/timing", "CAPM beta"),
    ("r2_12m", "attribution/timing", "CAPM R^2 (lower = more active)"),
    ("resid_vol_12m", "attribution/timing", "idiosyncratic volatility (CAPM residual)"),
    ("tm_gamma_12m", "attribution/timing", "Treynor-Mazuy market-timing coefficient gamma"),
    ("up_cap_12m", "attribution/timing", "upside capture ratio"),
    ("down_cap_12m", "attribution/timing", "downside capture ratio"),
    ("winrate_12m", "consistency", "share of days beating the benchmark"),
    ("skew_12m", "consistency", "skewness of daily returns"),
    ("kurt_12m", "consistency", "excess kurtosis of daily returns"),
    ("dist_high_12m", "consistency", "distance of current NAV to its 12-month high (<= 0)"),
]
FACTOR_NAMES = [f[0] for f in FACTORS]


# ---------------------------------------------------------------------------
# building blocks (W: L x N returns with missing filled by 0; x: length-L benchmark returns)
# ---------------------------------------------------------------------------
def _cum(W):
    return np.prod(1.0 + W, axis=0) - 1.0


def _ann_ret(W):
    return (1.0 + _cum(W)) ** (ANN / W.shape[0]) - 1.0


def _ann_vol(W):
    return W.std(axis=0, ddof=1) * np.sqrt(ANN)


def _downvol(W):
    return np.sqrt((np.minimum(W, 0.0) ** 2).mean(axis=0) * ANN)


def _nav(W):
    """NAV path starting at 1.0, shape (L+1) x N."""
    return np.vstack([np.ones((1, W.shape[1])), np.cumprod(1.0 + W, axis=0)])


def _mdd(W):
    nav = _nav(W)
    return (nav / np.maximum.accumulate(nav, axis=0) - 1.0).min(axis=0)


def _cvar(W, q=0.05):
    k = max(1, int(np.ceil(q * W.shape[0])))
    return np.sort(W, axis=0)[:k].mean(axis=0)


def _ols(X, Y):
    """All funds share the same design matrix X (L x p): one lstsq call solves N regressions (p x N)."""
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return coef


def _safe(a):
    a = np.asarray(a, dtype="float64")
    a[~np.isfinite(a)] = np.nan
    return a


# ---------------------------------------------------------------------------
# the 30 factors on one date, one function per group
# ---------------------------------------------------------------------------
def _lookback(Rw: np.ndarray, bw: np.ndarray, days: int) -> tuple[np.ndarray, np.ndarray]:
    """The last `days` rows of fund returns (days x N) and benchmark returns; missing values become 0."""
    return np.nan_to_num(Rw[-days:]), np.nan_to_num(bw[-days:])


def _tracking_error(W: np.ndarray, x: np.ndarray) -> np.ndarray:
    return (W - x[:, None]).std(axis=0, ddof=1) * np.sqrt(ANN)


def _return_24m(Rw: np.ndarray) -> np.ndarray:
    """24-month return; NaN unless 504 days are available and at least 90% of them have a NAV."""
    if Rw.shape[0] < 504:
        return np.full(Rw.shape[1], np.nan)
    W = Rw[-504:]
    enough = np.isfinite(W).sum(axis=0) >= 0.9 * 504
    return np.where(enough, _cum(np.nan_to_num(W)), np.nan)


def _momentum_factors(Rw, bw) -> dict[str, np.ndarray]:
    W1, _ = _lookback(Rw, bw, 21)
    W3, _ = _lookback(Rw, bw, 63)
    W6, x6 = _lookback(Rw, bw, 126)
    W, _ = _lookback(Rw, bw, 252)
    return {"ret_1m": _cum(W1), "ret_3m": _cum(W3), "ret_6m": _cum(W6), "ret_12m": _cum(W),
            "mom_12_1": _cum(W[:-21]), "ret_24m": _return_24m(Rw),
            "exret_6m": _cum(W6) - (np.prod(1.0 + x6) - 1.0)}


def _risk_factors(Rw, bw) -> dict[str, np.ndarray]:
    W3, _ = _lookback(Rw, bw, 63)
    W6, _ = _lookback(Rw, bw, 126)
    W, x = _lookback(Rw, bw, 252)
    return {"vol_3m": _ann_vol(W3), "vol_12m": _ann_vol(W), "downvol_12m": _downvol(W),
            "mdd_6m": _mdd(W6), "mdd_12m": _mdd(W), "cvar_12m": _cvar(W),
            "te_12m": _tracking_error(W, x)}


def _risk_adjusted_factors(Rw, bw, rf: float) -> dict[str, np.ndarray]:
    W6, _ = _lookback(Rw, bw, 126)
    W, x = _lookback(Rw, bw, 252)
    ann_ret = _ann_ret(W)
    active_mean = (W - x[:, None]).mean(axis=0)
    return {"sharpe_6m": (_ann_ret(W6) - rf) / _ann_vol(W6),
            "sharpe_12m": (ann_ret - rf) / _ann_vol(W),
            "sortino_12m": (ann_ret - rf) / _downvol(W),
            "calmar_12m": ann_ret / np.abs(_mdd(W)),
            "ir_12m": active_mean * ANN / _tracking_error(W, x)}


def _attribution_factors(Rw, bw, rf: float) -> dict[str, np.ndarray]:
    """CAPM  y = a + b*x + e  and Treynor-Mazuy  y = a + b*x + g*x^2 + e  on excess returns."""
    W, x = _lookback(Rw, bw, 252)
    y, xe = W - rf / ANN, x - rf / ANN
    X1 = np.column_stack([np.ones_like(xe), xe])
    coef = _ols(X1, y)
    resid = y - X1 @ coef
    sst = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    X2 = np.column_stack([np.ones_like(xe), xe, xe ** 2])
    up, down = x > 0, x < 0
    return {"alpha_12m": coef[0] * ANN, "beta_12m": coef[1],
            "r2_12m": 1.0 - (resid ** 2).sum(axis=0) / sst,
            "resid_vol_12m": resid.std(axis=0, ddof=2) * np.sqrt(ANN),
            "tm_gamma_12m": _ols(X2, y)[2],
            "up_cap_12m": W[up].mean(axis=0) / x[up].mean(),
            "down_cap_12m": W[down].mean(axis=0) / x[down].mean()}


def _consistency_factors(Rw, bw) -> dict[str, np.ndarray]:
    W, x = _lookback(Rw, bw, 252)
    nav = _nav(W)
    return {"winrate_12m": (W > x[:, None]).mean(axis=0),
            "skew_12m": stats.skew(W, axis=0, bias=False),
            "kurt_12m": stats.kurtosis(W, axis=0, fisher=True, bias=False),
            "dist_high_12m": nav[-1] / nav.max(axis=0) - 1.0}


def factors_at(Rw: np.ndarray, bw: np.ndarray, rf: float) -> dict[str, np.ndarray]:
    """Rw: (look-back days x N) returns whose last row is today (NaN = no NAV); bw: benchmark returns.
    Needs at least 252 rows; ret_24m is only computed when 504 rows are available.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        groups = (_momentum_factors(Rw, bw), _risk_factors(Rw, bw), _risk_adjusted_factors(Rw, bw, rf),
                  _attribution_factors(Rw, bw, rf), _consistency_factors(Rw, bw))
    return {name: _safe(values) for group in groups for name, values in group.items()}


# ---------------------------------------------------------------------------
# factor panel over all signal dates
# ---------------------------------------------------------------------------
def build_factor_panel(R: pd.DataFrame, bench: pd.Series, signal_dates: pd.DatetimeIndex,
                       rf: float, min_history: int = 252) -> pd.DataFrame:
    """Long table: one row per (signal date, fund), 30 factor columns.
    Only funds eligible on that date are kept: >= 90% of the last year has a NAV (a full year of
    track record) and a NAV was published within the last 5 days (not liquidated).
    """
    Rv, bv = R.to_numpy(dtype="float64"), bench.to_numpy(dtype="float64")
    codes = R.columns.to_numpy()
    rows = []
    for d in signal_dates:
        t = R.index.get_loc(d)
        if t + 1 < min_history:
            continue
        hist = np.isfinite(Rv[t - min_history + 1: t + 1]).sum(axis=0) >= 0.9 * min_history
        alive = np.isfinite(Rv[t - 4: t + 1]).any(axis=0)
        ok = hist & alive
        if ok.sum() < 30:
            continue
        lo = max(0, t - 504 + 1)                              # longest look-back: 24 months
        f = factors_at(Rv[lo: t + 1][:, ok], bv[lo: t + 1], rf)
        block = pd.DataFrame(f)[FACTOR_NAMES]
        block.insert(0, "code", codes[ok])
        block.insert(0, "date", d)
        rows.append(block)
    return pd.concat(rows, ignore_index=True)


def cross_sectional_standardize(panel: pd.DataFrame, cols: list[str], q: float) -> pd.DataFrame:
    """Within each date: winsorize at q / 1-q -> z-score -> fill missing with 0 (= the cross-sectional mean).
    Uses only same-day information, so no look-ahead.
    """
    out = panel.copy()

    def _z(g: pd.DataFrame) -> pd.DataFrame:
        lo, hi = g.quantile(q), g.quantile(1 - q)
        g = g.clip(lo, hi, axis=1)
        return (g - g.mean()) / g.std(ddof=0).replace(0, np.nan)

    out[cols] = panel.groupby("date", group_keys=False)[cols].apply(_z).fillna(0.0)
    return out
