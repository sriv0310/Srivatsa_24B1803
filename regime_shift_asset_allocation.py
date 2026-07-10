"""Regime-Shift: Macro-Aware Tactical Asset Allocation Engine.

This script builds the full project pipeline:

data -> features -> HMM regimes -> regime-aware optimization -> backtest -> results

It is intentionally written as a runnable project file instead of scattered notebook
cells, so results can be reproduced from one command.
"""

from __future__ import annotations

import argparse
import math
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


ROOT = Path(__file__).resolve().parent
LOCAL_DEPS = ROOT / ".deps"
if LOCAL_DEPS.exists():
    sys.path.insert(0, str(LOCAL_DEPS))

import cvxpy as cp
import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from hmmlearn import hmm
from scipy.special import logsumexp
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler


warnings.filterwarnings("ignore", category=FutureWarning)


TRADING_DAYS = 252
REGIME_ORDER = ["Bull", "Bear", "Crisis"]
REGIME_COLORS = {
    "Bull": "#2ca25f",
    "Bear": "#f6c85f",
    "Crisis": "#d1495b",
}
ANCHOR_BLEND = 0.90
OPTIMIZER_STABILITY_PENALTY = 0.02
POLICY_SELECTION_TURNOVER_PENALTY = 0.02
DEFAULT_MAX_DAILY_REBALANCE = 0.10
DEFAULT_TARGET_VOLATILITY = 0.0
DEFAULT_MIN_EQUITY_VOL_SCALE = 0.80
COVARIANCE_RIDGE = 1e-6
REGIME_PROBABILITY_TEMPERATURE = 1.10
REGIME_PROBABILITY_FLOOR = 0.005
TACTICAL_ANCHORS = {
    "Bull": np.array([0.70, 0.25, 0.05]),
    "Bear": np.array([0.35, 0.50, 0.15]),
    "Crisis": np.array([0.05, 0.55, 0.40]),
}


@dataclass(frozen=True)
class AllocationPolicy:
    name: str
    anchor_blend: float
    anchors: Dict[str, np.ndarray]
    stability_penalty: float = OPTIMIZER_STABILITY_PENALTY


@dataclass(frozen=True)
class ProbabilitySofteningPolicy:
    name: str
    temperature: float
    probability_floor: float


ALLOCATION_POLICIES: Tuple[AllocationPolicy, ...] = (
    AllocationPolicy(
        name="balanced",
        anchor_blend=ANCHOR_BLEND,
        anchors=TACTICAL_ANCHORS,
    ),
    AllocationPolicy(
        name="growth_tilt",
        anchor_blend=0.85,
        anchors={
            "Bull": np.array([0.78, 0.17, 0.05]),
            "Bear": np.array([0.45, 0.40, 0.15]),
            "Crisis": np.array([0.10, 0.50, 0.40]),
        },
    ),
)


PROBABILITY_SOFTENING_POLICIES: Tuple[ProbabilitySofteningPolicy, ...] = (
    ProbabilitySofteningPolicy(
        name="sharp",
        temperature=1.00,
        probability_floor=0.000,
    ),
    ProbabilitySofteningPolicy(
        name="medium",
        temperature=REGIME_PROBABILITY_TEMPERATURE,
        probability_floor=REGIME_PROBABILITY_FLOOR,
    ),
    ProbabilitySofteningPolicy(
        name="soft",
        temperature=1.20,
        probability_floor=0.0075,
    ),
)


@dataclass(frozen=True)
class ProjectConfig:
    start: str = "2016-01-01"
    end: str | None = None
    refresh: bool = False
    cost_bps: float = 10.0
    min_train_days: int = 756
    test_days: int = 63
    max_daily_rebalance: float = DEFAULT_MAX_DAILY_REBALANCE
    target_volatility: float = DEFAULT_TARGET_VOLATILITY
    min_equity_vol_scale: float = DEFAULT_MIN_EQUITY_VOL_SCALE
    random_state: int = 42

    @property
    def data_dir(self) -> Path:
        return ROOT / "data"

    @property
    def output_dir(self) -> Path:
        return ROOT / "outputs"


TICKERS = {
    "^NSEI": "Nifty 50",
    "GOLDBEES.NS": "Gold",
    "SI=F": "Silver",
    "LIQUIDBEES.NS": "Debt/Cash",
    "^INDIAVIX": "India VIX",
}

ASSETS = ["Nifty 50", "Gold", "Debt/Cash"]
FEATURE_ONLY_PRICES = ["Silver"]
PRICE_FEATURE_COLUMNS = ASSETS + FEATURE_ONLY_PRICES
VIX_COL = "India VIX"


def ensure_dirs(config: ProjectConfig) -> None:
    config.data_dir.mkdir(exist_ok=True)
    config.output_dir.mkdir(exist_ok=True)


def extract_close(raw: pd.DataFrame) -> pd.DataFrame:
    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            close = raw["Close"].copy()
        elif "Close" in raw.columns.get_level_values(-1):
            close = raw.xs("Close", axis=1, level=-1).copy()
        else:
            raise ValueError("Could not find Close prices in yfinance response.")
    else:
        close = raw.copy()
    close.columns.name = None
    return close


def clean_market_prices(prices: pd.DataFrame, data_dir: Path | None = None) -> pd.DataFrame:
    """Remove obvious vendor-level price glitches before feature engineering.

    The rule uses only trailing median prices. It is meant for errors such as a
    decimal-place glitch in an ETF price, not for trimming real market volatility.
    """

    cleaned = prices.copy()
    report_rows = []
    for column in PRICE_FEATURE_COLUMNS:
        if column not in cleaned.columns:
            continue
        trailing_median = cleaned[column].shift(1).rolling(21, min_periods=10).median()
        ratio = cleaned[column] / trailing_median
        bad = trailing_median.notna() & ((ratio < 0.25) | (ratio > 4.0))
        for date in cleaned.index[bad]:
            report_rows.append(
                {
                    "date": date.date().isoformat(),
                    "asset": column,
                    "raw_price": cleaned.loc[date, column],
                    "trailing_median_21d": trailing_median.loc[date],
                    "price_to_trailing_median": ratio.loc[date],
                }
            )
        cleaned.loc[bad, column] = np.nan

    cleanable_columns = [column for column in PRICE_FEATURE_COLUMNS if column in cleaned.columns]
    cleaned[cleanable_columns] = cleaned[cleanable_columns].interpolate(method="time").ffill().bfill()
    if data_dir is not None:
        report_path = data_dir / "price_cleaning_report.csv"
        if report_rows or not report_path.exists():
            report = pd.DataFrame(
                report_rows,
                columns=[
                    "date",
                    "asset",
                    "raw_price",
                    "trailing_median_21d",
                    "price_to_trailing_median",
                ],
            )
            report.to_csv(report_path, index=False)
    return cleaned


def download_prices(config: ProjectConfig) -> pd.DataFrame:
    ensure_dirs(config)
    cache_path = config.data_dir / "market_prices.csv"
    if cache_path.exists() and not config.refresh:
        prices = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        required_columns = set(TICKERS.values())
        if required_columns.issubset(prices.columns):
            return clean_market_prices(prices.sort_index(), config.data_dir)

    raw = yf.download(
        list(TICKERS.keys()),
        start=config.start,
        end=config.end,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if raw.empty:
        raise RuntimeError("Yahoo Finance returned no data. Try rerunning with network access.")

    close = extract_close(raw)
    close = close.rename(columns=TICKERS)
    missing = [name for name in TICKERS.values() if name not in close.columns]
    if missing:
        raise RuntimeError(f"Missing expected columns after download: {missing}")
    close = clean_market_prices(close[list(TICKERS.values())], config.data_dir)

    market_index = close["Nifty 50"].dropna().index
    asset_prices = close[ASSETS].reindex(market_index).ffill().dropna(how="any")
    feature_prices = close[FEATURE_ONLY_PRICES].reindex(asset_prices.index).ffill()
    vix = close[VIX_COL].reindex(asset_prices.index).ffill()
    prices = asset_prices.join(feature_prices).join(vix).dropna(how="any")
    prices.to_csv(cache_path)
    return prices


def engineer_features(prices: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    asset_prices = prices[ASSETS].copy()
    asset_returns = np.log(asset_prices / asset_prices.shift(1))
    price_returns = np.log(prices[PRICE_FEATURE_COLUMNS] / prices[PRICE_FEATURE_COLUMNS].shift(1))

    features = pd.DataFrame(index=prices.index)
    features["nifty_log_ret"] = asset_returns["Nifty 50"]
    for window in [5, 21, 63]:
        features[f"nifty_mom_{window}d"] = prices["Nifty 50"].pct_change(window)
    for window in [21, 63]:
        features[f"nifty_vol_{window}d"] = (
            asset_returns["Nifty 50"].rolling(window).std() * math.sqrt(TRADING_DAYS)
        )
    features["india_vix"] = prices[VIX_COL]
    features["vix_chg_5d"] = prices[VIX_COL].pct_change(5)

    for column, prefix in [("Gold", "gold"), ("Silver", "silver")]:
        features[f"{prefix}_log_ret"] = price_returns[column]
        for window in [5, 21, 63]:
            features[f"{prefix}_mom_{window}d"] = prices[column].pct_change(window)
        for window in [21, 63]:
            features[f"{prefix}_vol_{window}d"] = (
                price_returns[column].rolling(window).std() * math.sqrt(TRADING_DAYS)
            )

    features["gold_vs_nifty_mom_21d"] = (
        prices["Gold"].pct_change(21) - prices["Nifty 50"].pct_change(21)
    )
    features["silver_vs_nifty_mom_21d"] = (
        prices["Silver"].pct_change(21) - prices["Nifty 50"].pct_change(21)
    )
    features["silver_vs_gold_mom_21d"] = (
        prices["Silver"].pct_change(21) - prices["Gold"].pct_change(21)
    )
    features["debt_cash_mom_21d"] = prices["Debt/Cash"].pct_change(21)

    features = features.replace([np.inf, -np.inf], np.nan).dropna()
    asset_returns = asset_returns.reindex(features.index).dropna()
    features = features.reindex(asset_returns.index)
    return features, asset_returns


def expanding_walk_forward_splits(
    n_obs: int, min_train_days: int, test_days: int
) -> Iterable[Tuple[np.ndarray, np.ndarray]]:
    start = min_train_days
    while start < n_obs:
        train_idx = np.arange(0, start)
        test_idx = np.arange(start, min(start + test_days, n_obs))
        if len(test_idx) > 0:
            yield train_idx, test_idx
        start += test_days


def fit_hmm(train_features: pd.DataFrame, random_state: int) -> Tuple[GaussianHMM, StandardScaler]:
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train_features)
    model = hmm.GaussianHMM(
        n_components=3,
        covariance_type="diag",
        n_iter=1000,
        tol=1e-4,
        min_covar=1e-4,
        random_state=random_state,
    )
    model.fit(x_train)
    return model, scaler


def rank_series(values: pd.Series, ascending: bool = True) -> pd.Series:
    return values.rank(method="first", ascending=ascending)


def map_states_to_regimes(
    train_features: pd.DataFrame, train_states: np.ndarray
) -> Tuple[Dict[int, str], pd.DataFrame]:
    state_stats = []
    for state in sorted(np.unique(train_states)):
        mask = train_states == state
        state_data = train_features.iloc[mask]
        state_stats.append(
            {
                "state": int(state),
                "n_obs": int(mask.sum()),
                "avg_return": state_data["nifty_log_ret"].mean() * TRADING_DAYS,
                "avg_momentum": state_data[["nifty_mom_21d", "nifty_mom_63d"]]
                .mean(axis=1)
                .mean(),
                "avg_volatility": state_data[["nifty_vol_21d", "nifty_vol_63d"]]
                .mean(axis=1)
                .mean(),
                "avg_vix": state_data["india_vix"].mean(),
            }
        )

    stats = pd.DataFrame(state_stats).set_index("state")
    stats["stress_score"] = (
        rank_series(stats["avg_volatility"], ascending=True)
        + rank_series(stats["avg_vix"], ascending=True)
        - rank_series(stats["avg_momentum"], ascending=True)
    )
    crisis_state = int(stats["stress_score"].idxmax())

    remaining = [state for state in stats.index if state != crisis_state]
    bull_state = int(
        stats.loc[remaining, ["avg_return", "avg_momentum"]].mean(axis=1).idxmax()
    )
    bear_state = int([state for state in remaining if state != bull_state][0])

    label_map = {
        bull_state: "Bull",
        bear_state: "Bear",
        crisis_state: "Crisis",
    }
    stats["regime"] = stats.index.map(label_map)
    return label_map, stats


def transition_matrix(model: GaussianHMM, label_map: Dict[int, str]) -> pd.DataFrame:
    labels = [label_map[i] for i in range(model.n_components)]
    matrix = pd.DataFrame(model.transmat_, index=labels, columns=labels)
    matrix = matrix.groupby(level=0).sum().T.groupby(level=0).sum().T
    return matrix.reindex(index=REGIME_ORDER, columns=REGIME_ORDER)


def gaussian_log_likelihood(model: GaussianHMM, x: np.ndarray) -> np.ndarray:
    """Log p(x_t | hidden_state) for the fitted Gaussian HMM."""

    n_obs, n_features = x.shape
    log_likelihood = np.empty((n_obs, model.n_components))
    constant = n_features * math.log(2 * math.pi)

    for state, (mean, cov) in enumerate(zip(model.means_, model.covars_)):
        cov = np.asarray(cov, dtype=float)
        sign, logdet = np.linalg.slogdet(cov)
        if sign <= 0:
            cov = cov + np.eye(n_features) * 1e-6
            sign, logdet = np.linalg.slogdet(cov)
        inv_cov = np.linalg.pinv(cov)
        diff = x - mean
        quad = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
        log_likelihood[:, state] = -0.5 * (constant + logdet + quad)

    return log_likelihood


def soften_normalized_log_probs(
    normalized_logp: np.ndarray,
    temperature: float = REGIME_PROBABILITY_TEMPERATURE,
    probability_floor: float = REGIME_PROBABILITY_FLOOR,
) -> np.ndarray:
    """Flatten overconfident state probabilities without using future data."""

    if temperature <= 0:
        raise ValueError("Probability temperature must be positive.")

    softened_logp = normalized_logp / temperature
    softened_logp -= logsumexp(softened_logp)
    probs = np.exp(softened_logp)

    if probability_floor > 0:
        max_floor = (1.0 / len(probs)) - 1e-12
        floor = min(probability_floor, max_floor)
        probs = (1 - len(probs) * floor) * probs + floor
        probs = probs / probs.sum()

    return probs


def soften_state_probabilities(
    state_probs: np.ndarray,
    policy: ProbabilitySofteningPolicy,
) -> np.ndarray:
    softened = []
    for row in state_probs:
        normalized = normalize_weights(row)
        logp = np.log(np.clip(normalized, 1e-300, 1.0))
        logp -= logsumexp(logp)
        softened.append(
            soften_normalized_log_probs(
                logp,
                temperature=policy.temperature,
                probability_floor=policy.probability_floor,
            )
        )
    return np.vstack(softened)


def filtered_state_probabilities(
    model: GaussianHMM,
    x: np.ndarray,
    initial_probs: np.ndarray | None = None,
) -> np.ndarray:
    """Online state probabilities using data only through each observation.

    hmmlearn's standard posterior probabilities are smoothed over the whole
    sequence. For a backtest, this filter is stricter: day t can use day t's
    features and yesterday's filtered probabilities, but not day t+1.
    """

    emission_logp = gaussian_log_likelihood(model, x)
    transition_logp = np.log(np.clip(model.transmat_, 1e-300, 1.0))
    if initial_probs is None:
        previous_logp = np.log(np.clip(model.startprob_, 1e-300, 1.0))
        carry_forward = False
    else:
        initial_probs = normalize_weights(initial_probs)
        previous_logp = np.log(np.clip(initial_probs, 1e-300, 1.0))
        carry_forward = True

    filtered = []
    for obs_idx in range(len(x)):
        if obs_idx == 0 and not carry_forward:
            predicted_logp = previous_logp
        else:
            predicted_logp = logsumexp(previous_logp[:, None] + transition_logp, axis=0)

        current_logp = predicted_logp + emission_logp[obs_idx]
        current_logp -= logsumexp(current_logp)
        current_probs = np.exp(current_logp)
        filtered.append(current_probs)
        previous_logp = current_logp

    return np.vstack(filtered)


def softened_state_probs_to_regime_probs(
    state_probs: np.ndarray,
    label_map: Dict[int, str],
    index: pd.Index,
    policy: ProbabilitySofteningPolicy,
) -> pd.DataFrame:
    softened_state_probs = soften_state_probabilities(state_probs, policy)
    return state_probs_to_regime_probs(softened_state_probs, label_map, index)


def state_probs_to_regime_probs(
    state_probs: np.ndarray,
    label_map: Dict[int, str],
    index: pd.Index,
) -> pd.DataFrame:
    regime_probs = pd.DataFrame(0.0, index=index, columns=REGIME_ORDER)
    for state, regime in label_map.items():
        regime_probs[regime] += state_probs[:, int(state)]
    return regime_probs.div(regime_probs.sum(axis=1), axis=0)


def solve_qp(
    objective: cp.Expression,
    constraints: List[cp.Constraint],
    variable: cp.Variable,
) -> np.ndarray | None:
    problem = cp.Problem(objective, constraints)
    for solver in ["CLARABEL", "OSQP", "SCS"]:
        try:
            problem.solve(solver=solver, verbose=False)
        except Exception:
            continue
        if variable.value is not None and problem.status in {"optimal", "optimal_inaccurate"}:
            values = np.asarray(variable.value, dtype=float).reshape(-1)
            if np.all(np.isfinite(values)):
                return values
    return None


def normalize_weights(weights: np.ndarray) -> np.ndarray:
    weights = np.maximum(np.asarray(weights, dtype=float), 0.0)
    total = weights.sum()
    if total <= 0:
        return np.repeat(1.0 / len(weights), len(weights))
    return weights / total


def annualized_covariance(returns: pd.DataFrame) -> np.ndarray:
    clean = returns[ASSETS].dropna()
    if len(clean) >= max(20, len(ASSETS) + 2):
        try:
            cov = LedoitWolf().fit(clean.to_numpy()).covariance_ * TRADING_DAYS
        except Exception:
            cov = clean.cov().to_numpy() * TRADING_DAYS
    else:
        cov = clean.cov().to_numpy() * TRADING_DAYS

    cov = np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
    cov = 0.5 * (cov + cov.T)
    cov = cov + np.eye(cov.shape[0]) * COVARIANCE_RIDGE
    return cov


def policy_anchor(policy: AllocationPolicy, regime: str) -> np.ndarray:
    return normalize_weights(policy.anchors[regime])


def reference_weights_for_regime(
    policy: AllocationPolicy,
    regime: str,
    previous_regime_weights: pd.DataFrame | None,
) -> np.ndarray:
    if previous_regime_weights is not None and regime in previous_regime_weights.index:
        previous = previous_regime_weights.loc[regime, ASSETS].to_numpy(dtype=float)
        if np.all(np.isfinite(previous)) and previous.sum() > 0:
            return normalize_weights(previous)
    return policy_anchor(policy, regime)


def max_sharpe_weights(
    mu: np.ndarray,
    cov: np.ndarray,
    max_weight: float,
    equity_cap: float,
    min_equity: float,
    reference_weights: np.ndarray | None = None,
    turnover_penalty: float = 0.0,
) -> np.ndarray | None:
    n_assets = len(mu)
    excess = mu.copy()
    if np.nanmax(excess) <= 0:
        return None

    y = cp.Variable(n_assets, nonneg=True)
    sum_y = cp.sum(y)
    constraints = [
        excess @ y == 1,
        y <= max_weight * sum_y,
        y[0] <= equity_cap * sum_y,
        y[0] >= min_equity * sum_y,
    ]
    objective_expr = cp.quad_form(y, cov)
    if reference_weights is not None and turnover_penalty > 0:
        reference = normalize_weights(reference_weights)
        objective_expr += turnover_penalty * cp.norm1(y - reference * sum_y)
    solution = solve_qp(cp.Minimize(objective_expr), constraints, y)
    if solution is None:
        return None
    return normalize_weights(solution)


def mean_variance_weights(
    mu: np.ndarray,
    cov: np.ndarray,
    risk_aversion: float,
    max_weight: float,
    equity_cap: float,
    min_equity: float = 0.0,
    reference_weights: np.ndarray | None = None,
    turnover_penalty: float = 0.0,
) -> np.ndarray | None:
    n_assets = len(mu)
    w = cp.Variable(n_assets)
    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        w <= max_weight,
        w[0] <= equity_cap,
        w[0] >= min_equity,
    ]
    objective_expr = mu @ w - risk_aversion * cp.quad_form(w, cov)
    if reference_weights is not None and turnover_penalty > 0:
        reference = normalize_weights(reference_weights)
        objective_expr -= turnover_penalty * cp.norm1(w - reference)
    objective = cp.Maximize(objective_expr)
    solution = solve_qp(objective, constraints, w)
    return None if solution is None else normalize_weights(solution)


def min_variance_weights(
    cov: np.ndarray,
    max_weight: float,
    equity_cap: float,
    reference_weights: np.ndarray | None = None,
    turnover_penalty: float = 0.0,
) -> np.ndarray | None:
    n_assets = cov.shape[0]
    w = cp.Variable(n_assets)
    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        w <= max_weight,
        w[0] <= equity_cap,
    ]
    objective_expr = cp.quad_form(w, cov)
    if reference_weights is not None and turnover_penalty > 0:
        reference = normalize_weights(reference_weights)
        objective_expr += turnover_penalty * cp.norm1(w - reference)
    solution = solve_qp(cp.Minimize(objective_expr), constraints, w)
    return None if solution is None else normalize_weights(solution)


def fallback_weights(regime: str) -> np.ndarray:
    fallback = {
        "Bull": np.array([0.75, 0.15, 0.10]),
        "Bear": np.array([0.35, 0.30, 0.35]),
        "Crisis": np.array([0.15, 0.25, 0.60]),
    }
    return fallback[regime]


def optimize_regime_weights(
    train_returns: pd.DataFrame,
    train_regimes: pd.Series,
    policy: AllocationPolicy,
    previous_regime_weights: pd.DataFrame | None = None,
) -> pd.DataFrame:
    weights = {}
    full_train = train_returns.dropna()

    for regime in REGIME_ORDER:
        regime_returns = train_returns.loc[train_regimes == regime].dropna()
        if len(regime_returns) < 40:
            regime_returns = full_train

        mu = regime_returns.mean().to_numpy() * TRADING_DAYS
        cov = annualized_covariance(regime_returns)
        anchor = policy_anchor(policy, regime)
        reference = reference_weights_for_regime(policy, regime, previous_regime_weights)

        if regime == "Bull":
            candidate = max_sharpe_weights(
                mu,
                cov,
                max_weight=0.85,
                equity_cap=0.85,
                min_equity=0.50,
                reference_weights=reference,
                turnover_penalty=policy.stability_penalty,
            )
            if candidate is None:
                candidate = mean_variance_weights(
                    mu,
                    cov,
                    risk_aversion=4.0,
                    max_weight=0.85,
                    equity_cap=0.85,
                    min_equity=0.50,
                    reference_weights=reference,
                    turnover_penalty=policy.stability_penalty,
                )
        elif regime == "Bear":
            candidate = mean_variance_weights(
                mu,
                cov,
                risk_aversion=12.0,
                max_weight=0.75,
                equity_cap=0.45,
                min_equity=0.10,
                reference_weights=reference,
                turnover_penalty=policy.stability_penalty,
            )
        else:
            candidate = min_variance_weights(
                cov,
                max_weight=0.85,
                equity_cap=0.20,
                reference_weights=reference,
                turnover_penalty=policy.stability_penalty,
            )

        optimized = fallback_weights(regime) if candidate is None else candidate
        weights[regime] = normalize_weights(
            (1 - policy.anchor_blend) * optimized + policy.anchor_blend * anchor
        )

    return pd.DataFrame(weights, index=ASSETS).T


def build_probability_weighted_targets(
    regime_probs: pd.DataFrame,
    regime_weights: pd.DataFrame,
) -> pd.DataFrame:
    probs = regime_probs[REGIME_ORDER].dropna()
    blended = probs.to_numpy() @ regime_weights.loc[REGIME_ORDER, ASSETS].to_numpy()
    return pd.DataFrame(blended, index=probs.index, columns=ASSETS)


def cap_daily_rebalance(
    target_weights: pd.DataFrame,
    max_daily_rebalance: float | None,
) -> pd.DataFrame:
    raw = target_weights[ASSETS].dropna(how="all").copy().ffill()
    capped = pd.DataFrame(index=target_weights.index, columns=ASSETS, dtype=float)
    if raw.empty:
        return capped

    previous = np.repeat(1.0 / len(ASSETS), len(ASSETS))
    raw_values = raw[ASSETS].to_numpy(dtype=float)
    capped_values = np.empty_like(raw_values)

    for idx, row in enumerate(raw_values):
        desired = normalize_weights(row)
        delta = desired - previous
        desired_turnover = float(np.abs(delta).sum())
        if max_daily_rebalance is not None and max_daily_rebalance > 0:
            if desired_turnover > max_daily_rebalance:
                step = max_daily_rebalance / desired_turnover
                desired = normalize_weights(previous + step * delta)
        capped_values[idx] = desired
        previous = desired

    capped.loc[raw.index, ASSETS] = capped_values
    return capped


def volatility_risk_scale(
    features: pd.DataFrame,
    target_volatility: float,
    min_equity_scale: float,
) -> pd.Series:
    if target_volatility <= 0:
        return pd.Series(1.0, index=features.index, name="volatility_risk_scale")

    realized_vol = 0.6 * features["nifty_vol_21d"] + 0.4 * features["nifty_vol_63d"]
    vix_implied_vol = features["india_vix"] / 100.0
    stress_vol = pd.concat([realized_vol, vix_implied_vol], axis=1).max(axis=1)
    scale = target_volatility / stress_vol.replace(0, np.nan)
    scale = scale.clip(lower=min_equity_scale, upper=1.0).fillna(1.0)
    return scale.rename("volatility_risk_scale")


def apply_volatility_targeting(
    target_weights: pd.DataFrame,
    features: pd.DataFrame,
    target_volatility: float,
    min_equity_scale: float,
) -> Tuple[pd.DataFrame, pd.Series]:
    raw = target_weights[ASSETS].dropna(how="all").copy().ffill()
    adjusted = pd.DataFrame(index=target_weights.index, columns=ASSETS, dtype=float)
    scale = volatility_risk_scale(features, target_volatility, min_equity_scale)
    if raw.empty:
        return adjusted, scale

    aligned_scale = scale.reindex(raw.index).ffill().fillna(1.0).clip(
        lower=min_equity_scale,
        upper=1.0,
    )
    adjusted_values = raw[ASSETS].to_numpy(dtype=float).copy()
    equity_scale = aligned_scale.to_numpy(dtype=float)
    original_equity = adjusted_values[:, ASSETS.index("Nifty 50")].copy()
    scaled_equity = original_equity * equity_scale
    adjusted_values[:, ASSETS.index("Nifty 50")] = scaled_equity
    adjusted_values[:, ASSETS.index("Debt/Cash")] += original_equity - scaled_equity
    adjusted_values = np.vstack([normalize_weights(row) for row in adjusted_values])

    adjusted.loc[raw.index, ASSETS] = adjusted_values
    return adjusted, scale


def finite_metric(metrics: Dict[str, float], key: str, default: float = 0.0) -> float:
    value = float(metrics.get(key, default))
    return value if np.isfinite(value) else default


def policy_selection_score(metrics: Dict[str, float]) -> float:
    annual_return = finite_metric(metrics, "Annual Return")
    sharpe = finite_metric(metrics, "Sharpe", default=-5.0)
    calmar = finite_metric(metrics, "Calmar", default=0.0)
    annualized_turnover = finite_metric(metrics, "Average Daily Turnover") * TRADING_DAYS
    return sharpe + 3.0 * annual_return + 0.15 * calmar - (
        POLICY_SELECTION_TURNOVER_PENALTY * annualized_turnover
    )


def evaluate_allocation_policy(
    train_returns: pd.DataFrame,
    train_regime_probs: pd.DataFrame,
    regime_weights: pd.DataFrame,
    cost_bps: float,
    max_daily_rebalance: float | None = None,
) -> Dict[str, float]:
    target_weights = build_probability_weighted_targets(train_regime_probs, regime_weights)
    target_weights = cap_daily_rebalance(target_weights, max_daily_rebalance)
    _, net_returns, turnover = backtest(train_returns, target_weights, cost_bps)
    metrics = performance_metrics(net_returns, turnover)
    metrics["Policy Score"] = policy_selection_score(metrics)
    metrics["Annualized Turnover"] = metrics["Average Daily Turnover"] * TRADING_DAYS
    return metrics


def select_allocation_policy(
    train_returns: pd.DataFrame,
    train_regimes: pd.Series,
    train_regime_probs: pd.DataFrame,
    previous_regime_weights: pd.DataFrame | None,
    cost_bps: float,
    max_daily_rebalance: float | None = None,
) -> Tuple[AllocationPolicy, pd.DataFrame, Dict[str, float]]:
    best_policy = ALLOCATION_POLICIES[0]
    best_weights: pd.DataFrame | None = None
    best_metrics: Dict[str, float] | None = None
    best_score = -np.inf

    for policy in ALLOCATION_POLICIES:
        regime_weights = optimize_regime_weights(
            train_returns,
            train_regimes,
            policy,
            previous_regime_weights,
        )
        metrics = evaluate_allocation_policy(
            train_returns,
            train_regime_probs,
            regime_weights,
            cost_bps,
            max_daily_rebalance,
        )
        score = finite_metric(metrics, "Policy Score", default=-np.inf)
        if score > best_score:
            best_policy = policy
            best_weights = regime_weights
            best_metrics = metrics
            best_score = score

    assert best_weights is not None and best_metrics is not None
    return best_policy, best_weights, best_metrics


def select_probability_and_allocation_policy(
    train_returns: pd.DataFrame,
    train_regimes: pd.Series,
    train_state_probs: np.ndarray,
    label_map: Dict[int, str],
    train_index: pd.Index,
    previous_regime_weights: pd.DataFrame | None,
    cost_bps: float,
    max_daily_rebalance: float | None = None,
) -> Tuple[
    ProbabilitySofteningPolicy,
    AllocationPolicy,
    pd.DataFrame,
    Dict[str, float],
    pd.DataFrame,
]:
    best_probability_policy = PROBABILITY_SOFTENING_POLICIES[0]
    best_allocation_policy = ALLOCATION_POLICIES[0]
    best_weights: pd.DataFrame | None = None
    best_metrics: Dict[str, float] | None = None
    best_regime_probs: pd.DataFrame | None = None
    best_score = -np.inf

    allocation_candidates = []
    for allocation_policy in ALLOCATION_POLICIES:
        regime_weights = optimize_regime_weights(
            train_returns,
            train_regimes,
            allocation_policy,
            previous_regime_weights,
        )
        allocation_candidates.append((allocation_policy, regime_weights))

    for probability_policy in PROBABILITY_SOFTENING_POLICIES:
        train_regime_probs = softened_state_probs_to_regime_probs(
            train_state_probs,
            label_map,
            train_index,
            probability_policy,
        )
        for allocation_policy, regime_weights in allocation_candidates:
            metrics = evaluate_allocation_policy(
                train_returns,
                train_regime_probs,
                regime_weights,
                cost_bps,
                max_daily_rebalance,
            )
            score = finite_metric(metrics, "Policy Score", default=-np.inf)
            if score > best_score:
                best_probability_policy = probability_policy
                best_allocation_policy = allocation_policy
                best_weights = regime_weights
                best_metrics = metrics
                best_regime_probs = train_regime_probs
                best_score = score

    assert best_weights is not None and best_metrics is not None and best_regime_probs is not None
    return (
        best_probability_policy,
        best_allocation_policy,
        best_weights,
        best_metrics,
        best_regime_probs,
    )


def run_walk_forward(
    features: pd.DataFrame,
    asset_returns: pd.DataFrame,
    config: ProjectConfig,
) -> Tuple[pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    regimes = pd.Series(index=features.index, dtype="object", name="regime")
    regime_probabilities = pd.DataFrame(index=features.index, columns=REGIME_ORDER, dtype=float)
    target_weights = pd.DataFrame(index=features.index, columns=ASSETS, dtype=float)
    fold_rows = []
    last_transition = None
    last_weights = None

    splits = list(
        expanding_walk_forward_splits(
            len(features), config.min_train_days, config.test_days
        )
    )
    if not splits:
        raise RuntimeError("Not enough data for the configured walk-forward split.")

    for fold, (train_idx, test_idx) in enumerate(splits, start=1):
        train_features = features.iloc[train_idx]
        test_features = features.iloc[test_idx]
        model, scaler = fit_hmm(train_features, config.random_state + fold)

        train_x = scaler.transform(train_features)
        test_x = scaler.transform(test_features)
        train_state_probs = filtered_state_probabilities(model, train_x)
        test_state_probs = filtered_state_probabilities(
            model, test_x, initial_probs=train_state_probs[-1]
        )
        train_states = train_state_probs.argmax(axis=1)
        label_map, state_stats = map_states_to_regimes(train_features, train_states)

        train_labels = pd.Series(
            [label_map[int(state)] for state in train_states], index=train_features.index
        )
        (
            selected_probability_policy,
            selected_policy,
            regime_weights,
            policy_metrics,
            train_regime_probs,
        ) = select_probability_and_allocation_policy(
            asset_returns.loc[train_features.index],
            train_labels,
            train_state_probs,
            label_map,
            train_features.index,
            last_weights,
            config.cost_bps,
        )
        test_regime_probs = softened_state_probs_to_regime_probs(
            test_state_probs,
            label_map,
            test_features.index,
            selected_probability_policy,
        )
        test_labels = test_regime_probs.idxmax(axis=1)

        regimes.loc[test_features.index] = test_labels
        regime_probabilities.loc[test_features.index, REGIME_ORDER] = test_regime_probs
        blended_weights = build_probability_weighted_targets(test_regime_probs, regime_weights)
        target_weights.loc[test_features.index, ASSETS] = blended_weights[ASSETS].to_numpy()

        last_transition = transition_matrix(model, label_map)
        last_weights = regime_weights.copy()

        fold_rows.append(
            {
                "fold": fold,
                "train_start": train_features.index[0].date().isoformat(),
                "train_end": train_features.index[-1].date().isoformat(),
                "test_start": test_features.index[0].date().isoformat(),
                "test_end": test_features.index[-1].date().isoformat(),
                "train_days": len(train_features),
                "test_days": len(test_features),
                "bull_test_days": int((test_labels == "Bull").sum()),
                "bear_test_days": int((test_labels == "Bear").sum()),
                "crisis_test_days": int((test_labels == "Crisis").sum()),
                "avg_bull_probability": float(test_regime_probs["Bull"].mean()),
                "avg_bear_probability": float(test_regime_probs["Bear"].mean()),
                "avg_crisis_probability": float(test_regime_probs["Crisis"].mean()),
                "selected_probability_policy": selected_probability_policy.name,
                "probability_temperature": selected_probability_policy.temperature,
                "probability_floor": selected_probability_policy.probability_floor,
                "train_avg_max_probability": float(
                    train_regime_probs[REGIME_ORDER].max(axis=1).mean()
                ),
                "test_avg_max_probability": float(
                    test_regime_probs[REGIME_ORDER].max(axis=1).mean()
                ),
                "selected_policy": selected_policy.name,
                "selected_anchor_blend": selected_policy.anchor_blend,
                "optimizer_stability_penalty": selected_policy.stability_penalty,
                "train_policy_score": finite_metric(policy_metrics, "Policy Score"),
                "train_policy_annual_return": finite_metric(policy_metrics, "Annual Return"),
                "train_policy_sharpe": finite_metric(policy_metrics, "Sharpe"),
                "train_policy_calmar": finite_metric(policy_metrics, "Calmar"),
                "train_policy_annualized_turnover": finite_metric(
                    policy_metrics, "Annualized Turnover"
                ),
            }
        )

    fold_summary = pd.DataFrame(fold_rows)
    assert last_transition is not None and last_weights is not None
    return regimes, regime_probabilities, target_weights, last_transition, fold_summary


def backtest(
    asset_returns: pd.DataFrame,
    target_weights: pd.DataFrame,
    cost_bps: float,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    signals = target_weights.dropna(how="all").copy()
    signals = signals.ffill()
    weights_for_returns = signals.shift(1).dropna(how="any")
    returns = asset_returns.reindex(weights_for_returns.index).dropna()
    weights_for_returns = weights_for_returns.reindex(returns.index)

    gross = (weights_for_returns * returns).sum(axis=1)
    turnover = signals.shift(1).diff().abs().sum(axis=1).reindex(gross.index).fillna(0)
    if len(turnover) > 0:
        first_weight = weights_for_returns.iloc[0].to_numpy()
        turnover.iloc[0] = np.abs(first_weight - np.repeat(1 / len(ASSETS), len(ASSETS))).sum()

    net = gross - turnover * (cost_bps / 10000.0)
    return gross.rename("Dynamic no cost"), net.rename("Dynamic net"), turnover.rename("Turnover")


def benchmark_returns(asset_returns: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    aligned = asset_returns.reindex(index).dropna()
    weights_6040 = pd.Series([0.60, 0.00, 0.40], index=ASSETS)
    equal = pd.Series([1 / 3, 1 / 3, 1 / 3], index=ASSETS)
    return pd.DataFrame(
        {
            "Static 60/40": aligned @ weights_6040,
            "Equal weight": aligned @ equal,
        },
        index=aligned.index,
    )


def equity_curve(returns: pd.Series) -> pd.Series:
    return np.exp(returns.fillna(0).cumsum())


def max_drawdown(equity: pd.Series) -> float:
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(drawdown.min())


def performance_metrics(returns: pd.Series, turnover: pd.Series | None = None) -> Dict[str, float]:
    returns = returns.dropna()
    equity = equity_curve(returns)
    years = len(returns) / TRADING_DAYS
    ann_return = float(equity.iloc[-1] ** (1 / years) - 1) if years > 0 else np.nan
    ann_vol = float(returns.std(ddof=0) * math.sqrt(TRADING_DAYS))
    sharpe = float(returns.mean() / returns.std(ddof=0) * math.sqrt(TRADING_DAYS)) if ann_vol > 0 else np.nan
    downside = returns[returns < 0]
    downside_std = downside.std(ddof=0) * math.sqrt(TRADING_DAYS)
    sortino = float(returns.mean() * TRADING_DAYS / downside_std) if downside_std > 0 else np.nan
    mdd = max_drawdown(equity)
    calmar = float(ann_return / abs(mdd)) if mdd < 0 else np.nan
    total_turnover = float(turnover.reindex(returns.index).fillna(0).sum()) if turnover is not None else 0.0
    avg_daily_turnover = float(turnover.reindex(returns.index).fillna(0).mean()) if turnover is not None else 0.0
    max_daily_turnover = float(turnover.reindex(returns.index).fillna(0).max()) if turnover is not None else 0.0
    return {
        "Annual Return": ann_return,
        "Annual Volatility": ann_vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max Drawdown": mdd,
        "Calmar": calmar,
        "Total Turnover": total_turnover,
        "Average Daily Turnover": avg_daily_turnover,
        "Max Daily Turnover": max_daily_turnover,
    }


def build_performance_table(
    dynamic_no_cost: pd.Series,
    dynamic_net: pd.Series,
    benchmarks: pd.DataFrame,
    turnover: pd.Series,
) -> pd.DataFrame:
    results = {
        "Dynamic HMM - no cost": performance_metrics(dynamic_no_cost, turnover),
        "Dynamic HMM - net cost": performance_metrics(dynamic_net, turnover),
    }
    for column in benchmarks.columns:
        results[column] = performance_metrics(benchmarks[column])
    return pd.DataFrame(results).T


def plot_feature_sanity(prices: pd.DataFrame, features: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    axes[0].plot(prices.index, prices["Nifty 50"], color="#1f4e79", lw=1.2)
    axes[0].set_title("Nifty 50 price")
    axes[0].set_ylabel("Index")

    axes[1].plot(features.index, features["nifty_vol_21d"], color="#d1495b", lw=1.2)
    axes[1].set_title("21-day realized volatility")
    axes[1].set_ylabel("Annualized vol")

    axes[2].plot(features.index, features["india_vix"], color="#3f6c51", lw=1.2)
    axes[2].set_title("India VIX")
    axes[2].set_ylabel("VIX")

    for ax in axes:
        ax.grid(True, alpha=0.25)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(output_dir / "feature_sanity.png", dpi=180)
    plt.close(fig)


def contiguous_regime_spans(regimes: pd.Series) -> Iterable[Tuple[pd.Timestamp, pd.Timestamp, str]]:
    clean = regimes.dropna()
    if clean.empty:
        return
    start = clean.index[0]
    previous_date = clean.index[0]
    previous_label = clean.iloc[0]
    for date, label in clean.iloc[1:].items():
        if label != previous_label:
            yield start, previous_date, str(previous_label)
            start = date
            previous_label = label
        previous_date = date
    yield start, previous_date, str(previous_label)


def plot_regime_overlay(prices: pd.DataFrame, regimes: pd.Series, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(prices.index, prices["Nifty 50"], color="#111111", lw=1.15, label="Nifty 50")
    for start, end, regime in contiguous_regime_spans(regimes):
        ax.axvspan(start, end, color=REGIME_COLORS[regime], alpha=0.18, lw=0)
    handles = [
        plt.Line2D([0], [0], color=REGIME_COLORS[regime], lw=8, alpha=0.35)
        for regime in REGIME_ORDER
    ]
    ax.legend(handles, REGIME_ORDER, loc="upper left", ncols=3, frameon=False)
    ax.set_title("Walk-forward HMM regimes over Nifty 50")
    ax.set_ylabel("Index level")
    ax.grid(True, alpha=0.25)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(output_dir / "regime_overlay.png", dpi=180)
    plt.close(fig)


def plot_regime_probabilities(regime_probabilities: pd.DataFrame, output_dir: Path) -> None:
    probs = regime_probabilities[REGIME_ORDER].dropna()
    if probs.empty:
        return

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.stackplot(
        probs.index,
        [probs[regime].to_numpy() for regime in REGIME_ORDER],
        labels=REGIME_ORDER,
        colors=[REGIME_COLORS[regime] for regime in REGIME_ORDER],
        alpha=0.72,
    )
    ax.set_title("Online HMM regime probabilities")
    ax.set_ylabel("Probability")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", ncols=3, frameon=False)
    ax.grid(True, alpha=0.2)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(output_dir / "regime_probabilities.png", dpi=180)
    plt.close(fig)


def plot_equity_curves(
    dynamic_no_cost: pd.Series,
    dynamic_net: pd.Series,
    benchmarks: pd.DataFrame,
    output_dir: Path,
) -> None:
    curves = pd.DataFrame(
        {
            "Dynamic HMM - no cost": equity_curve(dynamic_no_cost),
            "Dynamic HMM - net cost": equity_curve(dynamic_net),
            "Static 60/40": equity_curve(benchmarks["Static 60/40"]),
            "Equal weight": equity_curve(benchmarks["Equal weight"]),
        }
    )

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True, height_ratios=[2.4, 1])
    for column in curves:
        axes[0].plot(curves.index, curves[column], lw=1.4, label=column)
    axes[0].set_title("Backtested equity curves")
    axes[0].set_ylabel("Growth of 1")
    axes[0].legend(loc="upper left", frameon=False)
    axes[0].grid(True, alpha=0.25)

    net_curve = curves["Dynamic HMM - net cost"]
    drawdown = net_curve / net_curve.cummax() - 1
    axes[1].fill_between(drawdown.index, drawdown.to_numpy(), 0, color="#d1495b", alpha=0.35)
    axes[1].set_title("Dynamic HMM net-cost drawdown")
    axes[1].set_ylabel("Drawdown")
    axes[1].grid(True, alpha=0.25)
    axes[1].xaxis.set_major_locator(mdates.YearLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(output_dir / "equity_curves.png", dpi=180)
    curves.to_csv(output_dir / "equity_curves.csv")
    plt.close(fig)


def plot_regime_weights(target_weights: pd.DataFrame, regimes: pd.Series, output_dir: Path) -> pd.DataFrame:
    joined = target_weights.join(regimes).dropna()
    avg_weights = joined.groupby("regime")[ASSETS].mean().reindex(REGIME_ORDER)

    fig, ax = plt.subplots(figsize=(9, 5))
    avg_weights.plot(kind="bar", stacked=True, ax=ax, color=["#1f4e79", "#c99a2e", "#6b8f71"])
    ax.set_title("Average optimized target weights by detected regime")
    ax.set_ylabel("Portfolio weight")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", frameon=False)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "weights_by_regime.png", dpi=180)
    plt.close(fig)
    return avg_weights


def save_markdown_summary(
    config: ProjectConfig,
    performance: pd.DataFrame,
    transition: pd.DataFrame,
    regime_counts: pd.Series,
    regime_probability_means: pd.Series,
    output_dir: Path,
) -> None:
    def markdown_table(frame: pd.DataFrame | pd.Series) -> str:
        if isinstance(frame, pd.Series):
            table = frame.to_frame("value")
        else:
            table = frame.copy()
        table = table.reset_index()
        headers = [str(col) for col in table.columns]
        rows = [[str(value) for value in row] for row in table.to_numpy()]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        lines.extend("| " + " | ".join(row) + " |" for row in rows)
        return "\n".join(lines)

    if config.target_volatility > 0:
        volatility_targeting_line = (
            "Volatility targeting: "
            f"{config.target_volatility:.2%} target, "
            f"{config.min_equity_vol_scale:.2%} minimum equity scale"
        )
    else:
        volatility_targeting_line = (
            "Volatility targeting: implemented as an optional overlay, disabled in default run"
        )

    lines = [
        "# Project Results Summary",
        "",
        f"Run start date: {config.start}",
        f"Run end date: {config.end or 'latest available from Yahoo Finance'}",
        f"Transaction cost: {config.cost_bps:.1f} bps per unit turnover",
        f"Max daily rebalance cap: {config.max_daily_rebalance:.2%}",
        volatility_targeting_line,
        "Covariance estimator: Ledoit-Wolf shrinkage, train-window only",
        "Probability softening: train-selected per fold from sharp, medium, and soft settings",
        "",
        "## Walk-forward regime counts",
        "",
        markdown_table(regime_counts),
        "",
        "## Average online regime probabilities",
        "",
        markdown_table(regime_probability_means),
        "",
        "## Latest transition probability matrix",
        "",
        markdown_table(transition.round(4)),
        "",
        "## Performance",
        "",
        markdown_table(performance.round(4)),
        "",
    ]
    (output_dir / "results_summary.md").write_text("\n".join(lines), encoding="utf-8")


def run_pipeline(config: ProjectConfig) -> Dict[str, pd.DataFrame | pd.Series]:
    ensure_dirs(config)
    prices = download_prices(config)
    features, asset_returns = engineer_features(prices)
    features.to_csv(config.data_dir / "features.csv")
    asset_returns.to_csv(config.data_dir / "asset_returns.csv")

    regimes, regime_probabilities, target_weights, latest_transition, fold_summary = (
        run_walk_forward(features, asset_returns, config)
    )
    raw_target_weights = target_weights.copy()
    vol_targeted_weights, volatility_scale = apply_volatility_targeting(
        raw_target_weights,
        features,
        config.target_volatility,
        config.min_equity_vol_scale,
    )
    target_weights = cap_daily_rebalance(vol_targeted_weights, config.max_daily_rebalance)
    dynamic_no_cost, dynamic_net, turnover = backtest(
        asset_returns, target_weights, config.cost_bps
    )
    benchmarks = benchmark_returns(asset_returns, dynamic_net.index)
    performance = build_performance_table(
        dynamic_no_cost.reindex(benchmarks.index),
        dynamic_net.reindex(benchmarks.index),
        benchmarks,
        turnover,
    )

    prices.to_csv(config.data_dir / "market_prices.csv")
    regimes.to_csv(config.output_dir / "walk_forward_regimes.csv")
    regime_probabilities.to_csv(config.output_dir / "regime_probabilities.csv")
    raw_target_weights.to_csv(config.output_dir / "raw_target_weights.csv")
    vol_targeted_weights.to_csv(config.output_dir / "vol_targeted_weights.csv")
    target_weights.to_csv(config.output_dir / "target_weights.csv")
    volatility_scale.to_csv(config.output_dir / "volatility_risk_scale.csv")
    turnover.to_csv(config.output_dir / "turnover.csv")
    latest_transition.to_csv(config.output_dir / "transition_matrix.csv")
    fold_summary.to_csv(config.output_dir / "walk_forward_folds.csv", index=False)
    performance.to_csv(config.output_dir / "performance_summary.csv")
    regime_probability_means = regime_probabilities.dropna().mean().reindex(REGIME_ORDER)
    regime_probability_means.to_csv(config.output_dir / "average_regime_probabilities.csv")

    plot_feature_sanity(prices, features, config.output_dir)
    plot_regime_overlay(prices, regimes, config.output_dir)
    plot_regime_probabilities(regime_probabilities, config.output_dir)
    plot_equity_curves(
        dynamic_no_cost.reindex(benchmarks.index),
        dynamic_net.reindex(benchmarks.index),
        benchmarks,
        config.output_dir,
    )
    avg_weights = plot_regime_weights(target_weights, regimes, config.output_dir)
    avg_weights.to_csv(config.output_dir / "average_weights_by_regime.csv")

    save_markdown_summary(
        config,
        performance,
        latest_transition,
        regimes.dropna().value_counts().reindex(REGIME_ORDER).fillna(0).astype(int),
        regime_probability_means,
        config.output_dir,
    )

    return {
        "prices": prices,
        "features": features,
        "asset_returns": asset_returns,
        "regimes": regimes,
        "regime_probabilities": regime_probabilities,
        "raw_target_weights": raw_target_weights,
        "vol_targeted_weights": vol_targeted_weights,
        "volatility_scale": volatility_scale,
        "target_weights": target_weights,
        "transition": latest_transition,
        "performance": performance,
        "fold_summary": fold_summary,
        "benchmarks": benchmarks,
        "dynamic_net": dynamic_net,
        "dynamic_no_cost": dynamic_no_cost,
        "turnover": turnover,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Regime-Shift tactical allocation project."
    )
    parser.add_argument("--start", default="2016-01-01", help="Yahoo Finance start date.")
    parser.add_argument("--end", default=None, help="Yahoo Finance end date, exclusive.")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Redownload Yahoo Finance data instead of using data/market_prices.csv.",
    )
    parser.add_argument(
        "--cost-bps",
        type=float,
        default=10.0,
        help="Transaction cost in basis points per unit of turnover.",
    )
    parser.add_argument("--min-train-days", type=int, default=756)
    parser.add_argument("--test-days", type=int, default=63)
    parser.add_argument(
        "--max-daily-rebalance",
        type=float,
        default=DEFAULT_MAX_DAILY_REBALANCE,
        help=(
            "Maximum total absolute target-weight change allowed per signal day. "
            "Use 0 to disable the cap."
        ),
    )
    parser.add_argument(
        "--target-volatility",
        type=float,
        default=DEFAULT_TARGET_VOLATILITY,
        help="Annualized volatility target used to scale Nifty exposure. Use 0 to disable.",
    )
    parser.add_argument(
        "--min-equity-vol-scale",
        type=float,
        default=DEFAULT_MIN_EQUITY_VOL_SCALE,
        help="Minimum Nifty exposure scale allowed by the volatility overlay.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ProjectConfig(
        start=args.start,
        end=args.end,
        refresh=args.refresh,
        cost_bps=args.cost_bps,
        min_train_days=args.min_train_days,
        test_days=args.test_days,
        max_daily_rebalance=args.max_daily_rebalance,
        target_volatility=args.target_volatility,
        min_equity_vol_scale=args.min_equity_vol_scale,
    )
    results = run_pipeline(config)
    print("Finished Regime-Shift allocation pipeline.")
    print(f"Data rows: {len(results['prices'])}")
    print(f"Walk-forward regime rows: {results['regimes'].dropna().shape[0]}")
    print("\nLatest transition matrix:")
    print(results["transition"].round(4))
    print("\nPerformance summary:")
    print(results["performance"].round(4))
    print(f"\nOutputs written to: {config.output_dir}")


if __name__ == "__main__":
    main()
