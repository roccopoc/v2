"""Complete technical, statistical, risk, liquidity, and correlation feature engine."""

from __future__ import annotations

from typing import Optional

import numpy as np

from nasdaq100.models import (
    ConstituentFeatures,
    EarningsData,
    FundamentalData,
    OHLCVBar,
)

RETURN_HORIZONS = (1, 5, 10, 20, 60, 120, 252)


def _sma(values: np.ndarray, window: int) -> Optional[float]:
    if len(values) < window:
        return None
    return float(np.mean(values[-window:]))


def _ema_series(values: np.ndarray, span: int) -> np.ndarray:
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(values, dtype=float)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def _ema(values: np.ndarray, span: int) -> Optional[float]:
    if len(values) < span:
        return None
    return float(_ema_series(values, span)[-1])


def _rsi(closes: np.ndarray, period: int = 14) -> Optional[float]:
    if len(closes) < period + 1:
        return None
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))
    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    if avg_loss == 0.0:
        return 100.0
    rs = avg_gain / avg_loss
    return float(100.0 - (100.0 / (1.0 + rs)))


def _macd(closes: np.ndarray) -> tuple[Optional[float], Optional[float], Optional[float]]:
    if len(closes) < 35:
        return None, None, None
    ema12 = _ema_series(closes, 12)
    ema26 = _ema_series(closes, 26)
    macd_line_series = ema12 - ema26
    signal_series = _ema_series(macd_line_series, 9)
    line = float(macd_line_series[-1])
    signal = float(signal_series[-1])
    return line, signal, line - signal


def _bollinger(closes: np.ndarray, window: int = 20, num_std: float = 2.0) -> tuple[
    Optional[float], Optional[float], Optional[float], Optional[float], Optional[float]
]:
    if len(closes) < window:
        return None, None, None, None, None
    slice_ = closes[-window:]
    mid = float(np.mean(slice_))
    std = float(np.std(slice_, ddof=0))
    upper = mid + num_std * std
    lower = mid - num_std * std
    band = upper - lower
    pct_b = float((closes[-1] - lower) / band) if band > 0 else 0.5
    bandwidth = float(band / mid) if mid > 0 else 0.0
    return upper, mid, lower, pct_b, bandwidth


def _true_range(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray) -> np.ndarray:
    prev_close = closes[:-1]
    tr1 = highs[1:] - lows[1:]
    tr2 = np.abs(highs[1:] - prev_close)
    tr3 = np.abs(lows[1:] - prev_close)
    return np.maximum(tr1, np.maximum(tr2, tr3))


def _atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> Optional[float]:
    if len(closes) < period + 1:
        return None
    tr = _true_range(highs, lows, closes)
    return float(np.mean(tr[-period:]))


def _adx(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> Optional[float]:
    if len(closes) < period * 2 + 1:
        return None
    up_move = highs[1:] - highs[:-1]
    down_move = lows[:-1] - lows[1:]
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr = _true_range(highs, lows, closes)

    dx_values: list[float] = []
    for i in range(period, len(tr) + 1):
        tr_sum = float(np.sum(tr[i - period : i]))
        if tr_sum <= 0:
            dx_values.append(0.0)
            continue
        plus_di = 100.0 * float(np.sum(plus_dm[i - period : i])) / tr_sum
        minus_di = 100.0 * float(np.sum(minus_dm[i - period : i])) / tr_sum
        denom = plus_di + minus_di
        dx_values.append(100.0 * abs(plus_di - minus_di) / denom if denom > 0 else 0.0)
    if len(dx_values) < period:
        return None
    return float(np.mean(dx_values[-period:]))


def _max_drawdown(closes: np.ndarray, window: int = 252) -> Optional[float]:
    if len(closes) < 2:
        return None
    arr = closes[-window:] if len(closes) > window else closes
    running_max = np.maximum.accumulate(arr)
    drawdowns = (arr - running_max) / running_max
    return float(abs(np.min(drawdowns)))


def _beta_and_corr(
    asset_rets: np.ndarray,
    bench_rets: np.ndarray,
    window: int = 60,
) -> tuple[Optional[float], Optional[float]]:
    n = min(len(asset_rets), len(bench_rets), window)
    if n < 20:
        return None, None
    x = asset_rets[-n:]
    y = bench_rets[-n:]
    var_y = float(np.var(y, ddof=1))
    std_x = float(np.std(x, ddof=1))
    std_y = float(np.std(y, ddof=1))
    if var_y <= 1e-12 or std_x <= 1e-12 or std_y <= 1e-12:
        return None, None
    cov = float(np.cov(x, y, ddof=1)[0, 1])
    beta = cov / var_y
    corr = cov / (std_x * std_y)
    return float(beta), float(np.clip(corr, -1.0, 1.0))


def compute_daily_returns(bars: list[OHLCVBar]) -> np.ndarray:
    if len(bars) < 2:
        return np.array([], dtype=float)
    closes = np.array([b.close for b in bars], dtype=float)
    return np.diff(closes) / closes[:-1]


def build_feature_set(
    tickers: list[str],
    bars_map: dict[str, list[OHLCVBar]],
    fundamentals_map: Optional[dict[str, FundamentalData]] = None,
    earnings_map: Optional[dict[str, EarningsData]] = None,
    qqq_ticker: str = "QQQ",
    spy_ticker: str = "SPY",
) -> tuple[dict[str, ConstituentFeatures], dict[str, dict[str, float]]]:
    """Compute full feature vectors for every constituent and pairwise correlation matrix."""
    fundamentals_map = fundamentals_map or {}
    earnings_map = earnings_map or {}

    qqq_rets = compute_daily_returns(bars_map.get(qqq_ticker, []))
    spy_rets = compute_daily_returns(bars_map.get(spy_ticker, []))

    features: dict[str, ConstituentFeatures] = {}
    returns_by_ticker: dict[str, np.ndarray] = {}

    for ticker in tickers:
        bars = bars_map.get(ticker, [])
        if len(bars) < 2:
            continue
        closes = np.array([b.close for b in bars], dtype=float)
        highs = np.array([b.high for b in bars], dtype=float)
        lows = np.array([b.low for b in bars], dtype=float)
        volumes = np.array([b.volume for b in bars], dtype=float)
        daily_rets = np.diff(closes) / closes[:-1]
        returns_by_ticker[ticker] = daily_rets

        ret_dict: dict[str, Optional[float]] = {}
        missing: list[str] = []
        for h in RETURN_HORIZONS:
            key = f"{h}d"
            if len(closes) > h:
                ret_dict[key] = float((closes[-1] / closes[-(h + 1)]) - 1.0)
            else:
                ret_dict[key] = None
                missing.append(f"return_{key}")

        macd_line, macd_signal, macd_hist = _macd(closes)
        bb_u, bb_m, bb_l, bb_pct, bb_bw = _bollinger(closes, 20, 2.0)

        vol_20 = float(np.std(daily_rets[-20:], ddof=1) * np.sqrt(252)) if len(daily_rets) >= 20 else None
        vol_60 = float(np.std(daily_rets[-60:], ddof=1) * np.sqrt(252)) if len(daily_rets) >= 60 else None

        beta_qqq, corr_qqq = _beta_and_corr(daily_rets, qqq_rets, 60)
        beta_spy, corr_spy = _beta_and_corr(daily_rets, spy_rets, 60)

        avg_vol_20 = float(np.mean(volumes[-20:])) if len(volumes) >= 20 else float(np.mean(volumes))
        rel_vol = float(volumes[-1] / avg_vol_20) if avg_vol_20 > 0 else None
        dollar_vols = closes * volumes
        addv_20 = float(np.mean(dollar_vols[-20:])) if len(dollar_vols) >= 20 else float(np.mean(dollar_vols))
        vol_cv_20 = (
            float(np.std(volumes[-20:], ddof=1) / avg_vol_20)
            if len(volumes) >= 20 and avg_vol_20 > 0
            else None
        )
        range_pct_20 = (
            float(np.mean((highs[-20:] - lows[-20:]) / closes[-20:]))
            if len(closes) >= 20
            else float(np.mean((highs - lows) / closes))
        )

        fund = fundamentals_map.get(ticker)
        earn = earnings_map.get(ticker)
        if not fund or not fund.available:
            missing.append("fundamentals")
        if not earn or not earn.available:
            missing.append("earnings")

        status = "ok" if len(bars) >= 60 else "partial_history"
        features[ticker] = ConstituentFeatures(
            ticker=ticker,
            as_of_date=bars[-1].date,
            last_close=float(closes[-1]),
            bars_count=len(bars),
            returns=ret_dict,
            rsi_14=_rsi(closes, 14),
            macd_line=macd_line,
            macd_signal=macd_signal,
            macd_histogram=macd_hist,
            ema_12=_ema(closes, 12),
            ema_26=_ema(closes, 26),
            ema_50=_ema(closes, 50),
            ema_200=_ema(closes, 200),
            sma_20=_sma(closes, 20),
            sma_50=_sma(closes, 50),
            sma_200=_sma(closes, 200),
            bb_upper=bb_u,
            bb_middle=bb_m,
            bb_lower=bb_l,
            bb_pct_b=bb_pct,
            bb_bandwidth=bb_bw,
            atr_14=_atr(highs, lows, closes, 14),
            adx_14=_adx(highs, lows, closes, 14),
            relative_volume=rel_vol,
            volatility_20d=vol_20,
            volatility_60d=vol_60,
            beta_qqq_60d=beta_qqq,
            beta_spy_60d=beta_spy,
            max_drawdown=_max_drawdown(closes, 252),
            corr_qqq_60d=corr_qqq,
            corr_spy_60d=corr_spy,
            avg_daily_volume_20d=avg_vol_20,
            avg_daily_dollar_volume_20d=addv_20,
            volume_cv_20d=vol_cv_20,
            intraday_range_pct_20d=range_pct_20,
            fundamentals=fund,
            earnings=earn,
            data_status=status,
            missing_fields=missing,
        )

    corr_matrix = compute_pairwise_correlation_matrix(returns_by_ticker, window=60)
    return features, corr_matrix


def compute_pairwise_correlation_matrix(
    returns_by_ticker: dict[str, np.ndarray],
    window: int = 60,
) -> dict[str, dict[str, float]]:
    tickers = sorted(returns_by_ticker.keys())
    if not tickers:
        return {}
    min_len = min(min(len(returns_by_ticker[t]) for t in tickers), window)
    if min_len < 15:
        return {t: {u: (1.0 if t == u else 0.0) for u in tickers} for t in tickers}

    mat = np.vstack([returns_by_ticker[t][-min_len:] for t in tickers])
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.corrcoef(mat)
    corr = np.nan_to_num(corr, nan=0.0)
    corr = np.clip(corr, -1.0, 1.0)

    result: dict[str, dict[str, float]] = {}
    for i, t in enumerate(tickers):
        result[t] = {u: float(corr[i, j]) for j, u in enumerate(tickers)}
    return result
