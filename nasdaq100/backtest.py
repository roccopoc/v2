"""Historical bias-protected backtester for the Nasdaq-100 AI Hedge Fund.

Uses point-in-time historical Nasdaq-100 constituent snapshots whenever available.
If historical snapshots are unavailable or only cover a single date, explicitly
marks `survivorship_bias_free = False` and emits a clear disclosure warning.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from nasdaq100.config import RiskConfig
from nasdaq100.features import build_feature_set
from nasdaq100.models import (
    BacktestResult,
    Constituent,
    OHLCVBar,
    UniverseSnapshot,
)
from nasdaq100.portfolio import PortfolioOptimizer
from nasdaq100.research import ResearchCommittee


def _snapshot_for_date(
    snapshots: list[UniverseSnapshot],
    as_of_date: str,
) -> Optional[UniverseSnapshot]:
    eligible = [s for s in snapshots if s.as_of_date <= as_of_date]
    return eligible[-1] if eligible else None


class Backtester:
    """Rebalancing backtester enforcing survivorship-bias transparency."""

    def __init__(self, risk_config: RiskConfig) -> None:
        self.risk_config = risk_config
        self.committee = ResearchCommittee(risk_config)
        self.optimizer = PortfolioOptimizer(risk_config)

    def run(
        self,
        bars_map: dict[str, list[OHLCVBar]],
        historical_snapshots: list[UniverseSnapshot],
        rebalance_every_days: int = 20,
        lookback_bars: int = 120,
        qqq_ticker: str = "QQQ",
        spy_ticker: str = "SPY",
    ) -> BacktestResult:
        sorted_snaps = sorted(historical_snapshots, key=lambda s: s.as_of_date)
        if not sorted_snaps:
            raise ValueError("At least one UniverseSnapshot is required to run a backtest.")

        # Build common trading calendar from QQQ or first available symbol.
        ref_bars = bars_map.get(qqq_ticker) or next((v for v in bars_map.values() if v), [])
        dates = [b.date for b in ref_bars]
        if len(dates) <= lookback_bars + 5:
            raise ValueError(
                f"Insufficient history ({len(dates)} dates) for lookback={lookback_bars}."
            )

        start_date = dates[lookback_bars]
        end_date = dates[-1]
        earliest_snap_date = sorted_snaps[0].as_of_date
        multiple_snaps = len({s.as_of_date for s in sorted_snaps}) >= 2
        covers_start = earliest_snap_date <= start_date

        survivorship_bias_free = bool(multiple_snaps and covers_start)
        bias_warning: Optional[str] = None
        if not survivorship_bias_free:
            bias_warning = (
                "SURVIVORSHIP BIAS WARNING: Historical point-in-time Nasdaq-100 constituent "
                f"snapshots do not fully cover the backtest window ({start_date} to {end_date}; "
                f"earliest snapshot: {earliest_snap_date}, count={len(sorted_snaps)}). "
                "This backtest MUST NOT be presented as survivorship-bias-free."
            )

        # Build quick close lookup {ticker: {date: close}}
        close_lookup: dict[str, dict[str, float]] = {
            t: {b.date: b.close for b in blist} for t, blist in bars_map.items()
        }

        equity = self.risk_config.initial_capital
        weights: dict[str, float] = {}
        cost_rate = self.risk_config.transaction_cost_bps / 10_000.0
        rebalances = 0
        snapshots_used: list[str] = []
        equity_curve: list[dict[str, object]] = []
        daily_returns: list[float] = []

        for idx in range(lookback_bars, len(dates)):
            dt = dates[idx]
            prev_dt = dates[idx - 1]

            # Mark-to-market daily portfolio return.
            if weights:
                day_ret = 0.0
                for ticker, w in weights.items():
                    c_prev = close_lookup.get(ticker, {}).get(prev_dt)
                    c_curr = close_lookup.get(ticker, {}).get(dt)
                    if c_prev and c_curr and c_prev > 0:
                        day_ret += w * ((c_curr / c_prev) - 1.0)
                equity *= 1.0 + day_ret
                daily_returns.append(day_ret)
            else:
                daily_returns.append(0.0)

            # Rebalance periodically using ONLY data <= dt.
            if (idx - lookback_bars) % rebalance_every_days == 0:
                snap = _snapshot_for_date(sorted_snaps, dt) or sorted_snaps[0]
                if snap.as_of_date not in snapshots_used:
                    snapshots_used.append(snap.as_of_date)

                constituents: list[Constituent] = snap.constituents
                tickers = [c.ticker for c in constituents]
                sliced_bars = {
                    t: [b for b in bars_map.get(t, []) if b.date <= dt][-lookback_bars:]
                    for t in tickers + [qqq_ticker, spy_ticker]
                }
                feats, corr = build_feature_set(
                    tickers=tickers,
                    bars_map=sliced_bars,
                    qqq_ticker=qqq_ticker,
                    spy_ticker=spy_ticker,
                )
                preds = self.committee.evaluate_universe(constituents, feats)
                proposal = self.optimizer.build_proposal(
                    as_of_date=dt,
                    predictions=preds,
                    features_map=feats,
                    corr_matrix=corr,
                    capital=equity,
                )
                new_weights = {a.ticker: a.target_weight for a in proposal.allocations}
                turnover = sum(
                    abs(new_weights.get(t, 0.0) - weights.get(t, 0.0))
                    for t in set(weights) | set(new_weights)
                )
                equity *= max(0.0, 1.0 - turnover * cost_rate)
                weights = new_weights
                rebalances += 1

            equity_curve.append({"date": dt, "equity": round(equity, 2), "positions": len(weights)})

        rets_arr = np.array(daily_returns, dtype=float)
        ann_vol = float(np.std(rets_arr, ddof=1) * math.sqrt(252)) if len(rets_arr) > 1 else 0.0
        mean_daily = float(np.mean(rets_arr)) if len(rets_arr) > 0 else 0.0
        sharpe = float((mean_daily * 252) / ann_vol) if ann_vol > 1e-8 else 0.0
        eq_arr = np.array([pt["equity"] for pt in equity_curve], dtype=float)
        running_max = np.maximum.accumulate(eq_arr)
        max_dd = float(abs(np.min((eq_arr - running_max) / running_max))) if len(eq_arr) > 0 else 0.0

        return BacktestResult(
            start_date=start_date,
            end_date=end_date,
            initial_capital=self.risk_config.initial_capital,
            final_value=round(equity, 2),
            total_return=round((equity / self.risk_config.initial_capital) - 1.0, 6),
            annualized_volatility=round(ann_vol, 6),
            sharpe_ratio=round(sharpe, 4),
            max_drawdown=round(max_dd, 6),
            rebalances_count=rebalances,
            survivorship_bias_free=survivorship_bias_free,
            bias_warning=bias_warning,
            snapshots_used=snapshots_used,
            equity_curve=equity_curve,
        )
