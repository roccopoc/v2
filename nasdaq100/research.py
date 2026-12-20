"""AI Investment Research Committee.

Evaluates EVERY Nasdaq-100 constituent using an ensemble of distinct sub-models:
  1. Trend & Momentum model (multi-horizon returns, EMA/SMA alignment, MACD, ADX)
  2. Mean-Reversion model (RSI, Bollinger %B, short-horizon pullback)
  3. Risk & Quality model (volatility, drawdown, beta, fundamentals/earnings if available)
  4. Liquidity & Regime model (relative volume, ADDV, spread stability)

Model disagreement directly drives `prediction_uncertainty`.
Ranks EVERY eligible constituent and explicitly marks ineligible or unattractive
assets with zero allocation.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

import strategy_tuning as tuning
from nasdaq100.config import RiskConfig
from nasdaq100.models import (
    Constituent,
    ConstituentFeatures,
    DataAvailabilityRecord,
    ResearchPrediction,
)
# 001

def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _trend_momentum_signal(f: ConstituentFeatures) -> float:
    """Returns normalized 20d expected-return tilt roughly in [-0.08, +0.08]."""
    r20 = f.returns.get("20d") or 0.0
    r60 = f.returns.get("60d") or 0.0
    r120 = f.returns.get("120d") or r60
    r252 = f.returns.get("252d") or r120

    ma_score = 0.0
    if f.sma_20 and f.sma_50:
        ma_score += tuning.MA_TREND_STRENGTH if f.last_close > f.sma_20 else -tuning.MA_TREND_STRENGTH
        ma_score += tuning.MA_TREND_STRENGTH if f.sma_20 > f.sma_50 else -tuning.MA_TREND_STRENGTH
    if f.sma_200:
        ma_score += tuning.MA200_TREND_STRENGTH if f.last_close > f.sma_200 else -tuning.MA200_TREND_STRENGTH

    macd_score = 0.0
    if f.macd_histogram is not None and f.last_close > 0:
        macd_score = _clamp((f.macd_histogram / f.last_close) * tuning.MACD_STRENGTH, -0.015, 0.015)

    adx_mult = 1.0
    if f.adx_14 is not None:
        adx_mult = (
            tuning.ADX_STRONG_TREND_MULT
            if f.adx_14 >= 25.0
            else (tuning.ADX_WEAK_TREND_MULT if f.adx_14 < 15.0 else 1.0)
        )

    raw = (
        tuning.MOMENTUM_20D_STRENGTH * r20
        + tuning.MOMENTUM_60D_STRENGTH * r60
        + tuning.MOMENTUM_120D_STRENGTH * r120
        + tuning.MOMENTUM_252D_STRENGTH * r252
        + ma_score
        + macd_score
    ) * adx_mult
    return _clamp(raw, -0.08, 0.08)


def _mean_reversion_signal(f: ConstituentFeatures) -> float:
    """Gentle contrarian tilt on stretched RSI / Bollinger bands."""
    signal = 0.0
    if f.rsi_14 is not None:
        if f.rsi_14 < 30:
            signal += tuning.RSI_EXTREME_STRENGTH
        elif f.rsi_14 < 40:
            signal += tuning.RSI_MODERATE_STRENGTH
        elif f.rsi_14 > 75:
            signal -= tuning.RSI_EXTREME_STRENGTH
        elif f.rsi_14 > 65:
            signal -= tuning.RSI_MODERATE_STRENGTH
    if f.bb_pct_b is not None:
        if f.bb_pct_b < 0.1:
            signal += tuning.BB_EXTREME_STRENGTH
        elif f.bb_pct_b > 0.95:
            signal -= tuning.BB_EXTREME_STRENGTH
    r5 = f.returns.get("5d") or 0.0
    signal += _clamp(-tuning.SHORT_PULLBACK_5D_STRENGTH * r5, -0.012, 0.012)
    return _clamp(signal, -0.05, 0.05)


def _risk_quality_signal(f: ConstituentFeatures) -> float:
    """Rewards controlled volatility, modest drawdowns, and strong fundamentals/earnings when present."""
    vol = f.volatility_60d or f.volatility_20d or 0.30
    dd = f.max_drawdown or 0.25

    vol_term = _clamp((0.30 - vol) * tuning.LOW_VOL_PREFERENCE, -0.025, 0.020)
    dd_term = _clamp((0.25 - dd) * tuning.LOW_DRAWDOWN_PREFERENCE, -0.025, 0.015)

    fund_term = 0.0
    if f.fundamentals and f.fundamentals.available:
        rg = f.fundamentals.revenue_growth_yoy or 0.0
        pm = f.fundamentals.profit_margin or 0.12
        pe = f.fundamentals.pe_ratio or 28.0
        fund_term += _clamp(rg * tuning.FUNDAMENTALS_STRENGTH, -0.01, 0.015)
        fund_term += _clamp((pm - 0.15) * tuning.FUNDAMENTALS_STRENGTH, -0.008, 0.010)
        if pe > 65:
            fund_term -= 0.008

    earn_term = 0.0
    if f.earnings and f.earnings.available and f.earnings.eps_surprise_pct is not None:
        earn_term = _clamp(f.earnings.eps_surprise_pct * tuning.EARNINGS_SURPRISE_STRENGTH, -0.010, 0.012)

    return _clamp(vol_term + dd_term + fund_term + earn_term, -0.05, 0.05)


def _liquidity_regime_signal(f: ConstituentFeatures) -> float:
    """Rewards healthy institutional liquidity and orderly intraday trading ranges."""
    addv = f.avg_daily_dollar_volume_20d or 0.0
    rel_vol = f.relative_volume or 1.0
    intraday = f.intraday_range_pct_20d or 0.02

    liq = 0.010 if addv >= 50_000_000 else (0.004 if addv >= 10_000_000 else -0.015)
    vol_boost = _clamp((rel_vol - 1.0) * 0.005, -0.006, 0.006)
    range_pen = _clamp((0.03 - intraday) * 0.15, -0.010, 0.005)
    return _clamp(liq + vol_boost + range_pen, -0.03, 0.03)


class ResearchCommittee:
    """Evaluates and ranks the complete Nasdaq-100 constituent universe."""

    def __init__(self, risk_config: RiskConfig) -> None:
        self.risk_config = risk_config

    def evaluate_universe(
        self,
        constituents: list[Constituent],
        features_map: dict[str, ConstituentFeatures],
        availability_map: Optional[dict[str, DataAvailabilityRecord]] = None,
    ) -> list[ResearchPrediction]:
        availability_map = availability_map or {}
        predictions: list[ResearchPrediction] = []

        for c in constituents:
            avail = availability_map.get(c.ticker)
            feat = features_map.get(c.ticker)

            if feat is None or (avail is not None and not avail.ohlcv_available):
                err = avail.error if avail and avail.error else "Missing OHLCV data"
                predictions.append(
                    ResearchPrediction(
                        ticker=c.ticker,
                        company_name=c.company_name,
                        sector=c.sector,
                        rank=None,
                        eligible=False,
                        expected_return_1d=0.0,
                        expected_return_5d=0.0,
                        expected_return_20d=0.0,
                        expected_volatility=0.0,
                        prob_positive_20d=0.0,
                        downside_risk_cvar_95=0.0,
                        prediction_uncertainty=1.0,
                        suitability_score=0.0,
                        risk_adjusted_return=0.0,
                        rationale="Excluded from ranking due to missing market data.",
                        exclusion_reason=err,
                        data_status="missing_data",
                        recommended_max_weight=0.0,
                    )
                )
                continue

            exclusion_reason: Optional[str] = None
            if c.alpaca_tradable is False or c.alpaca_active is False:
                exclusion_reason = "Not tradable/active on Alpaca"
            elif feat.bars_count < 60:
                exclusion_reason = f"Insufficient history ({feat.bars_count} bars < 60)"
            elif (feat.avg_daily_dollar_volume_20d or 0.0) < self.risk_config.min_avg_daily_dollar_volume:
                exclusion_reason = (
                    f"Low liquidity (ADDV ${(feat.avg_daily_dollar_volume_20d or 0.0)/1e6:.1f}M)"
                )
            elif (feat.volatility_60d or feat.volatility_20d or 0.0) > self.risk_config.max_stock_volatility:
                exclusion_reason = "Excessive volatility"
            elif (feat.max_drawdown or 0.0) > self.risk_config.max_drawdown_limit:
                exclusion_reason = f"Drawdown exceeds limit ({(feat.max_drawdown or 0.0)*100:.1f}%)"

            trend = _trend_momentum_signal(feat)
            mean_rev = _mean_reversion_signal(feat)
            quality = _risk_quality_signal(feat)
            liquidity = _liquidity_regime_signal(feat)

            signals = {
                "trend_momentum": round(trend, 5),
                "mean_reversion": round(mean_rev, 5),
                "risk_quality": round(quality, 5),
                "liquidity_regime": round(liquidity, 5),
            }

            # Weighted committee forecast for 20-day horizon (driven by strategy_tuning.py).
            exp_20d = (
                tuning.TREND_MOMENTUM_WEIGHT * trend
                + tuning.MEAN_REVERSION_WEIGHT * mean_rev
                + tuning.RISK_QUALITY_WEIGHT * quality
                + tuning.LIQUIDITY_REGIME_WEIGHT * liquidity
            )
            exp_5d = exp_20d * 0.28
            exp_1d = exp_20d * 0.06

            exp_vol = float(feat.volatility_60d or feat.volatility_20d or 0.28)
            vol_20d_horizon = exp_vol * math.sqrt(20.0 / 252.0)

            # Disagreement among sub-models + missing-data penalty drives uncertainty.
            sig_vals = np.array([trend, mean_rev, quality, liquidity], dtype=float)
            model_std = float(np.std(sig_vals))
            missing_pen = 0.004 * len([m for m in feat.missing_fields if m in {"fundamentals", "earnings"}])
            uncertainty = float(_clamp(model_std + 0.15 * vol_20d_horizon + missing_pen, 0.005, 0.15))

            z_score = exp_20d / max(vol_20d_horizon, 1e-6)
            prob_pos = float(_clamp(_normal_cdf(z_score), 0.05, 0.95))

            # Parametric 95% CVaR (expected shortfall) over 20 trading days.
            cvar_95 = float(max(0.0, -(exp_20d - 2.063 * vol_20d_horizon)))

            # Uncertainty-penalized risk-adjusted return.
            effective_risk = math.sqrt(vol_20d_horizon**2 + uncertainty**2)
            rar = float(exp_20d / max(effective_risk, 1e-6))

            # Suitability score in [0, 100].
            score = 50.0 + 36.0 * rar + 25.0 * (prob_pos - 0.3) - 65.0 * max(0.0, cvar_95 - 0.18)
            if feat.data_status != "ok":
                score -= 5.0
            suitability = float(_clamp(score, 0.0, 100.0))

            eligible = exclusion_reason is None
            if eligible and suitability < self.risk_config.min_suitability_score:
                recommended_max_wt = 0.0
            elif eligible:
                recommended_max_wt = self.risk_config.max_position_weight
            else:
                recommended_max_wt = 0.0

            rationale = self._build_rationale(feat, exp_20d, rar, uncertainty, prob_pos)
            predictions.append(
                ResearchPrediction(
                    ticker=c.ticker,
                    company_name=c.company_name,
                    sector=c.sector,
                    rank=None,
                    eligible=eligible,
                    expected_return_1d=round(exp_1d, 6),
                    expected_return_5d=round(exp_5d, 6),
                    expected_return_20d=round(exp_20d, 6),
                    expected_volatility=round(exp_vol, 6),
                    prob_positive_20d=round(prob_pos, 4),
                    downside_risk_cvar_95=round(cvar_95, 4),
                    prediction_uncertainty=round(uncertainty, 4),
                    suitability_score=round(suitability, 2),
                    risk_adjusted_return=round(rar, 4),
                    sub_model_signals=signals,
                    rationale=rationale,
                    exclusion_reason=exclusion_reason,
                    data_status=feat.data_status,
                    recommended_max_weight=recommended_max_wt,
                )
            )

        # Sort eligible constituents first by suitability_score & RAR, then ineligible at the bottom.
        eligible_preds = sorted(
            [p for p in predictions if p.eligible],
            key=lambda p: (p.suitability_score, p.risk_adjusted_return, p.expected_return_20d),
            reverse=True,
        )
        for idx, p in enumerate(eligible_preds, start=1):
            p.rank = idx

        ineligible_preds = sorted(
            [p for p in predictions if not p.eligible],
            key=lambda p: p.ticker,
        )
        return eligible_preds + ineligible_preds

    @staticmethod
    def _build_rationale(
        feat: ConstituentFeatures,
        exp_20d: float,
        rar: float,
        uncertainty: float,
        prob_pos: float,
    ) -> str:
        r20 = feat.returns.get("20d")
        r20_s = f"{r20*100:+.1f}%" if r20 is not None else "n/a"
        rsi_s = f"{feat.rsi_14:.0f}" if feat.rsi_14 is not None else "n/a"
        return (
            f"E[20d]={exp_20d*100:+.2f}%, RAR={rar:+.2f}, P(>0)={prob_pos*100:.0f}%, "
            f"uncert={uncertainty*100:.2f}%, 20d_ret={r20_s}, RSI={rsi_s}"
        )


def detect_ranking_shifts(
    previous_ranks: dict[str, int],
    current_predictions: list[ResearchPrediction],
    threshold: int = 15,
) -> list[dict[str, object]]:
    """Detect major rank changes across the entire Nasdaq-100 universe."""
    shifts: list[dict[str, object]] = []
    for p in current_predictions:
        if p.rank is None or p.ticker not in previous_ranks:
            continue
        prev = previous_ranks[p.ticker]
        delta = prev - p.rank  # positive means moved UP in rank
        if abs(delta) >= threshold:
            shifts.append(
                {
                    "ticker": p.ticker,
                    "previous_rank": prev,
                    "current_rank": p.rank,
                    "delta": delta,
                }
            )
    shifts.sort(key=lambda s: abs(int(s["delta"])), reverse=True)
    return shifts
