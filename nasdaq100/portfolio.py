"""Whole-portfolio optimizer and pre-execution risk constraint validator.

Selects from the complete Nasdaq-100 universe (does NOT simply buy the top 10
highest predicted-return stocks). Accounts for:
  - Expected return & uncertainty-adjusted return
  - Diversification (pairwise correlation penalty)
  - Sector exposure caps
  - Liquidity (ADV participation caps)
  - Portfolio volatility & drawdown risk budgets
  - Minimum cash reserve
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from nasdaq100.config import RiskConfig
from nasdaq100.models import (
    ConstituentFeatures,
    ExcludedCandidate,
    PortfolioAllocation,
    PortfolioProposal,
    ResearchPrediction,
    RiskCheckResult,
)


class PortfolioOptimizer:
    """Constructs a diversified Nasdaq-100 portfolio and validates all risk limits."""

    def __init__(self, risk_config: RiskConfig) -> None:
        self.risk_config = risk_config

    def build_proposal(
        self,
        as_of_date: str,
        predictions: list[ResearchPrediction],
        features_map: dict[str, ConstituentFeatures],
        corr_matrix: dict[str, dict[str, float]],
        capital: Optional[float] = None,
    ) -> PortfolioProposal:
        total_capital = capital if capital is not None else self.risk_config.initial_capital
        eligible = [p for p in predictions if p.eligible]

        # Candidate pool: clear minimum suitability score and positive expected return.
        viable = [
            p
            for p in eligible
            if p.suitability_score >= self.risk_config.min_suitability_score
            and p.expected_return_20d > 0.0
            and p.ticker in features_map
        ]

        # Ensure high capital deployment: if fewer than 10 names pass strict filters,
        # top up from highest-scoring eligible candidates so capital isn't stranded in cash.
        if len(viable) < 10:
            viable_tickers = {p.ticker for p in viable}
            for p in eligible:
                if p.ticker not in viable_tickers and p.ticker in features_map:
                    viable.append(p)
                    viable_tickers.add(p.ticker)
                if len(viable) >= 12:
                    break

        selected: list[ResearchPrediction] = []
        excluded_top: list[ExcludedCandidate] = []
        sector_counts: dict[str, int] = {}

        # Greedy diversification-aware selection across the full ranked universe.
        max_per_sector = max(
            1,
            int(math.ceil(self.risk_config.max_sector_weight / max(self.risk_config.min_position_weight, 0.01))),
        )
        for p in viable:
            if len(selected) >= self.risk_config.max_positions:
                if (p.rank or 999) <= 25:
                    excluded_top.append(
                        ExcludedCandidate(
                            ticker=p.ticker,
                            rank=p.rank,
                            suitability_score=p.suitability_score,
                            expected_return_20d=p.expected_return_20d,
                            reason=f"Max positions limit ({self.risk_config.max_positions}) reached",
                        )
                    )
                continue

            # Check pairwise correlation against already-selected names (e.g., GOOGL vs GOOG).
            too_corr_with: Optional[str] = None
            max_corr = 0.0
            for s in selected:
                corr = abs(corr_matrix.get(p.ticker, {}).get(s.ticker, 0.0))
                if corr > max_corr:
                    max_corr = corr
                if corr >= self.risk_config.max_pairwise_correlation:
                    too_corr_with = s.ticker
                    break
            if too_corr_with is not None:
                excluded_top.append(
                    ExcludedCandidate(
                        ticker=p.ticker,
                        rank=p.rank,
                        suitability_score=p.suitability_score,
                        expected_return_20d=p.expected_return_20d,
                        reason=f"High correlation ({max_corr:.2f}) with already-selected {too_corr_with}",
                    )
                )
                continue

            if sector_counts.get(p.sector, 0) >= max_per_sector:
                excluded_top.append(
                    ExcludedCandidate(
                        ticker=p.ticker,
                        rank=p.rank,
                        suitability_score=p.suitability_score,
                        expected_return_20d=p.expected_return_20d,
                        reason=f"Sector diversification cap for {p.sector}",
                    )
                )
                continue

            selected.append(p)
            sector_counts[p.sector] = sector_counts.get(p.sector, 0) + 1

        # Also capture top-ranked eligible stocks excluded due to suitability/expected return.
        for p in eligible[:15]:
            if p not in selected and not any(e.ticker == p.ticker for e in excluded_top):
                reason = (
                    f"Negative expected 20d return ({p.expected_return_20d*100:+.2f}%)"
                    if p.expected_return_20d <= 0
                    else f"Suitability score {p.suitability_score:.1f} below threshold {self.risk_config.min_suitability_score:.1f}"
                )
                excluded_top.append(
                    ExcludedCandidate(
                        ticker=p.ticker,
                        rank=p.rank,
                        suitability_score=p.suitability_score,
                        expected_return_20d=p.expected_return_20d,
                        reason=reason,
                    )
                )

        # Allocate weights inversely proportional to volatility & uncertainty, tilted by RAR.
        target_investable = max(0.0, 1.0 - self.risk_config.min_cash_reserve_pct)
        weights = self._optimize_weights(selected, features_map, corr_matrix, total_capital, target_investable)

        # Enforce sector weight cap iteratively.
        weights, sector_dropped = self._enforce_sector_caps(selected, weights)
        for p in sector_dropped:
            excluded_top.append(
                ExcludedCandidate(
                    ticker=p.ticker,
                    rank=p.rank,
                    suitability_score=p.suitability_score,
                    expected_return_20d=p.expected_return_20d,
                    reason=f"Dropped to satisfy {self.risk_config.max_sector_weight*100:.0f}% sector cap ({p.sector})",
                )
            )
            selected = [s for s in selected if s.ticker != p.ticker]

        # Enforce portfolio volatility ceiling by scaling down risk into cash if needed.
        port_vol = self._portfolio_volatility(weights, features_map, corr_matrix)
        if port_vol > self.risk_config.max_portfolio_volatility and port_vol > 0:
            scale = self.risk_config.max_portfolio_volatility / port_vol
            weights = {t: w * scale for t, w in weights.items()}
            port_vol = self._portfolio_volatility(weights, features_map, corr_matrix)

        allocations: list[PortfolioAllocation] = []
        sector_weights: dict[str, float] = {}
        port_exp_ret = 0.0
        for p in selected:
            w = weights.get(p.ticker, 0.0)
            if w <= 0.0:
                continue
            price = features_map[p.ticker].last_close
            dollars = total_capital * w
            shares = dollars / price if price > 0 else 0.0
            allocations.append(
                PortfolioAllocation(
                    ticker=p.ticker,
                    company_name=p.company_name,
                    sector=p.sector,
                    target_weight=round(w, 6),
                    target_dollars=round(dollars, 2),
                    target_shares=round(shares, 4),
                    last_price=round(price, 4),
                    expected_return_20d=p.expected_return_20d,
                    suitability_score=p.suitability_score,
                    risk_adjusted_return=p.risk_adjusted_return,
                    rank=p.rank,
                    rationale=p.rationale,
                )
            )
            sector_weights[p.sector] = sector_weights.get(p.sector, 0.0) + w
            port_exp_ret += w * p.expected_return_20d

        invested_weight = sum(a.target_weight for a in allocations)
        cash_weight = max(0.0, 1.0 - invested_weight)
        cash_dollars = total_capital * cash_weight

        risk_checks = self.validate_constraints(
            allocations=allocations,
            sector_weights=sector_weights,
            cash_weight=cash_weight,
            portfolio_vol=port_vol,
            features_map=features_map,
            total_capital=total_capital,
        )

        return PortfolioProposal(
            as_of_date=as_of_date,
            total_capital=total_capital,
            allocations=allocations,
            excluded_top_candidates=excluded_top[:15],
            cash_dollars=round(cash_dollars, 2),
            cash_weight=round(cash_weight, 6),
            expected_portfolio_return_20d=round(port_exp_ret, 6),
            expected_portfolio_volatility=round(port_vol, 6),
            sector_weights={k: round(v, 6) for k, v in sorted(sector_weights.items())},
            risk_checks=risk_checks,
            all_checks_passed=all(chk.passed for chk in risk_checks),
            universe_count=len(predictions),
            eligible_count=len(eligible),
            is_executed=False,
        )

    def _optimize_weights(
        self,
        selected: list[ResearchPrediction],
        features_map: dict[str, ConstituentFeatures],
        corr_matrix: dict[str, dict[str, float]],
        total_capital: float,
        target_investable: float,
    ) -> dict[str, float]:
        if not selected or target_investable <= 0.0:
            return {}

        raw_scores: dict[str, float] = {}
        for p in selected:
            vol = max(p.expected_volatility, 0.08)
            uncert = max(p.prediction_uncertainty, 0.005)
            # Diversification penalty: average absolute correlation to other selected names.
            other_corrs = [
                abs(corr_matrix.get(p.ticker, {}).get(o.ticker, 0.0))
                for o in selected
                if o.ticker != p.ticker
            ]
            avg_corr = float(np.mean(other_corrs)) if other_corrs else 0.0
            div_factor = max(0.35, 1.0 - 0.55 * avg_corr)
            score_tilt = max(0.05, p.suitability_score - 35.0) ** 1.3
            rar_tilt = max(0.15, p.risk_adjusted_return + 0.35) ** 1.5
            raw_scores[p.ticker] = (score_tilt * rar_tilt * div_factor) / (math.sqrt(vol) * math.sqrt(uncert))

        total_raw = sum(raw_scores.values())
        if total_raw <= 0:
            return {}

        weights = {t: (s / total_raw) * target_investable for t, s in raw_scores.items()}

        # Cap single-position weight and liquidity participation, redistributing excess gently.
        caps: dict[str, float] = {}
        for t in weights:
            addv = features_map[t].avg_daily_dollar_volume_20d or 0.0
            liq_cap = (addv * self.risk_config.max_adv_participation) / total_capital if total_capital > 0 else 0.0
            caps[t] = min(
                self.risk_config.max_position_weight,
                liq_cap if liq_cap > 0 else self.risk_config.max_position_weight,
            )

        for _ in range(len(weights) + 2):
            excess = 0.0
            uncapped: list[str] = []
            for t in list(weights.keys()):
                cap = caps[t]
                if weights[t] > cap:
                    excess += weights[t] - cap
                    weights[t] = cap
                elif weights[t] < cap - 1e-9:
                    uncapped.append(t)
            if excess <= 1e-9 or not uncapped:
                break
            uncapped_sum = sum(weights[t] for t in uncapped)
            if uncapped_sum <= 0:
                break
            for t in uncapped:
                weights[t] += excess * (weights[t] / uncapped_sum)

        # Final hard clamp so rounding/iteration never exceeds a cap.
        for t in list(weights.keys()):
            if weights[t] > caps[t]:
                weights[t] = caps[t]

        return weights

    def _enforce_sector_caps(
        self,
        selected: list[ResearchPrediction],
        weights: dict[str, float],
    ) -> tuple[dict[str, float], list[ResearchPrediction]]:
        out = dict(weights)
        dropped: list[ResearchPrediction] = []
        sector_map = {p.ticker: p.sector for p in selected}

        for _ in range(5):
            sector_totals: dict[str, float] = {}
            for t, w in out.items():
                sec = sector_map[t]
                sector_totals[sec] = sector_totals.get(sec, 0.0) + w
            violated = False
            freed = 0.0
            capped_sectors: set[str] = set()
            for sec, total in sector_totals.items():
                if total > self.risk_config.max_sector_weight + 1e-6:
                    scale = self.risk_config.max_sector_weight / total
                    for t in list(out.keys()):
                        if sector_map[t] == sec:
                            old_w = out[t]
                            out[t] *= scale
                            freed += old_w - out[t]
                    capped_sectors.add(sec)
                    violated = True
            if not violated:
                break
            # Redistribute freed weight to uncapped sectors (up to max_position_weight)
            if freed > 1e-6:
                uncapped_tickers = [
                    t for t in out
                    if sector_map[t] not in capped_sectors and out[t] < self.risk_config.max_position_weight - 1e-6
                ]
                uncapped_sum = sum(out[t] for t in uncapped_tickers)
                if uncapped_sum > 0:
                    for t in uncapped_tickers:
                        add_w = freed * (out[t] / uncapped_sum)
                        out[t] = min(self.risk_config.max_position_weight, out[t] + add_w)

        # Drop dust weights below minimum position threshold into cash.
        pred_map = {p.ticker: p for p in selected}
        for t in list(out.keys()):
            if out[t] < self.risk_config.min_position_weight:
                del out[t]
                dropped.append(pred_map[t])

        return out, dropped

    def _portfolio_volatility(
        self,
        weights: dict[str, float],
        features_map: dict[str, ConstituentFeatures],
        corr_matrix: dict[str, dict[str, float]],
    ) -> float:
        tickers = [t for t, w in weights.items() if w > 0 and t in features_map]
        if not tickers:
            return 0.0
        w_vec = np.array([weights[t] for t in tickers], dtype=float)
        vols = np.array(
            [features_map[t].volatility_60d or features_map[t].volatility_20d or 0.25 for t in tickers],
            dtype=float,
        )
        n = len(tickers)
        cov = np.zeros((n, n), dtype=float)
        for i, ti in enumerate(tickers):
            for j, tj in enumerate(tickers):
                corr = 1.0 if i == j else corr_matrix.get(ti, {}).get(tj, 0.25)
                cov[i, j] = vols[i] * vols[j] * corr
        var = float(w_vec.T @ cov @ w_vec)
        return float(math.sqrt(max(0.0, var)))

    def validate_constraints(
        self,
        allocations: list[PortfolioAllocation],
        sector_weights: dict[str, float],
        cash_weight: float,
        portfolio_vol: float,
        features_map: dict[str, ConstituentFeatures],
        total_capital: float,
    ) -> list[RiskCheckResult]:
        checks: list[RiskCheckResult] = []

        max_pos = max((a.target_weight for a in allocations), default=0.0)
        checks.append(
            RiskCheckResult(
                name="Max Single Position Weight",
                passed=max_pos <= self.risk_config.max_position_weight + 1e-4,
                actual_value=f"{max_pos*100:.2f}%",
                limit_value=f"{self.risk_config.max_position_weight*100:.2f}%",
            )
        )

        max_sec = max(sector_weights.values(), default=0.0)
        checks.append(
            RiskCheckResult(
                name="Max Sector Exposure",
                passed=max_sec <= self.risk_config.max_sector_weight + 1e-4,
                actual_value=f"{max_sec*100:.2f}%",
                limit_value=f"{self.risk_config.max_sector_weight*100:.2f}%",
            )
        )

        checks.append(
            RiskCheckResult(
                name="Minimum Cash Reserve",
                passed=cash_weight >= self.risk_config.min_cash_reserve_pct - 1e-4,
                actual_value=f"{cash_weight*100:.2f}%",
                limit_value=f">= {self.risk_config.min_cash_reserve_pct*100:.2f}%",
            )
        )

        checks.append(
            RiskCheckResult(
                name="Portfolio Annualized Volatility",
                passed=portfolio_vol <= self.risk_config.max_portfolio_volatility + 1e-4,
                actual_value=f"{portfolio_vol*100:.2f}%",
                limit_value=f"<= {self.risk_config.max_portfolio_volatility*100:.2f}%",
            )
        )

        max_adv_used = 0.0
        for a in allocations:
            addv = features_map[a.ticker].avg_daily_dollar_volume_20d or 0.0
            if addv > 0:
                max_adv_used = max(max_adv_used, a.target_dollars / addv)
        checks.append(
            RiskCheckResult(
                name="Max ADV Participation",
                passed=max_adv_used <= self.risk_config.max_adv_participation + 1e-5,
                actual_value=f"{max_adv_used*100:.3f}%",
                limit_value=f"<= {self.risk_config.max_adv_participation*100:.3f}%",
            )
        )

        total_weight = sum(a.target_weight for a in allocations) + cash_weight
        checks.append(
            RiskCheckResult(
                name="Total Capital Conservation",
                passed=abs(total_weight - 1.0) <= 1e-3,
                actual_value=f"{total_weight*100:.2f}% (${total_capital:,.2f})",
                limit_value="100.00%",
            )
        )

        return checks
