"""Continuous monitoring across the complete Nasdaq-100 universe.

- Evaluates every existing holding -> HOLD, INCREASE, REDUCE, SELL.
- Evaluates every unowned constituent -> WATCH, BUY, REJECT.
- Requires net improvement hurdle after transaction costs (paper/tax-independent)
  before recommending a replacement.
- Flags holdings removed from the Nasdaq-100 for review without auto-selling solely
  because of index removal.
"""

from __future__ import annotations

from nasdaq100.config import RiskConfig
from nasdaq100.models import (
    CandidateAction,
    HoldingAction,
    HoldingPosition,
    MonitoringDecision,
    PortfolioProposal,
    ResearchPrediction,
)


class PortfolioMonitor:
    """Continuously compares current holdings against the full Nasdaq-100 opportunity set."""

    def __init__(self, risk_config: RiskConfig) -> None:
        self.risk_config = risk_config

    def evaluate(
        self,
        holdings: dict[str, HoldingPosition],
        predictions: list[ResearchPrediction],
        target_proposal: PortfolioProposal,
        current_index_tickers: set[str],
        total_equity: float,
    ) -> list[MonitoringDecision]:
        pred_map = {p.ticker: p for p in predictions}
        target_map = {a.ticker: a.target_weight for a in target_proposal.allocations}
        round_trip_cost = 2.0 * (self.risk_config.transaction_cost_bps / 10_000.0)
        decisions: list[MonitoringDecision] = []

        # Best unowned buy candidates sorted by suitability score.
        unowned_targets = sorted(
            [
                pred_map[t]
                for t in target_map
                if t not in holdings and t in pred_map and pred_map[t].eligible
            ],
            key=lambda p: p.suitability_score,
            reverse=True,
        )

        # 1. Evaluate all existing holdings (including any recently removed from Nasdaq-100).
        for ticker, pos in sorted(holdings.items()):
            in_index = ticker in current_index_tickers
            pred = pred_map.get(ticker)
            curr_wt = pos.market_value / total_equity if total_equity > 0 else 0.0
            targ_wt = target_map.get(ticker, 0.0)
            score = pred.suitability_score if pred else 0.0
            exp20 = pred.expected_return_20d if pred else 0.0
            rank = pred.rank if pred else None

            idx_note = "" if in_index else "Removed from Nasdaq-100 — flagged for review (not auto-sold). "

            if pred is None or not pred.eligible:
                action = HoldingAction.REDUCE.value if in_index else HoldingAction.SELL.value
                reason = idx_note + f"Ineligible ({pred.exclusion_reason if pred else 'no prediction'})."
                decisions.append(
                    MonitoringDecision(
                        ticker=ticker,
                        is_holding=True,
                        action=action,
                        rank=rank,
                        suitability_score=score,
                        expected_return_20d=exp20,
                        current_weight=round(curr_wt, 4),
                        target_weight=0.0,
                        in_current_index=in_index,
                        reason=reason,
                    )
                )
                continue

            # Check if a better unowned candidate justifies replacement net of transaction costs.
            replacement_ticker = None
            net_improvement_bps = None
            if unowned_targets:
                best = unowned_targets[0]
                score_delta = best.suitability_score - score
                net_ret_diff = (best.expected_return_20d - exp20) - round_trip_cost
                if (
                    score_delta >= self.risk_config.replacement_min_score_delta
                    and net_ret_diff >= self.risk_config.replacement_min_net_return_hurdle
                ):
                    replacement_ticker = best.ticker
                    net_improvement_bps = round(net_ret_diff * 10_000.0, 1)

            if replacement_ticker is not None and targ_wt == 0.0:
                action = HoldingAction.SELL.value
                reason = (
                    idx_note
                    + f"Replaced by {replacement_ticker} (net +{net_improvement_bps:.0f} bps over 20d after costs)."
                )
            elif exp20 < -0.02 and score < self.risk_config.min_suitability_score - 8:
                action = HoldingAction.SELL.value
                reason = idx_note + f"Deteriorating thesis (E[20d]={exp20*100:+.2f}%, score={score:.1f})."
            elif targ_wt > curr_wt + 0.02:
                action = HoldingAction.INCREASE.value
                reason = idx_note + f"Underweight vs optimal target ({curr_wt*100:.1f}% -> {targ_wt*100:.1f}%)."
            elif targ_wt < curr_wt - 0.02:
                action = HoldingAction.REDUCE.value
                reason = idx_note + f"Trim toward optimal target ({curr_wt*100:.1f}% -> {targ_wt*100:.1f}%)."
            else:
                action = HoldingAction.HOLD.value
                reason = idx_note + (
                    "Thesis remains justified after transaction costs."
                    if in_index
                    else "Still meets quality/return thresholds despite index removal."
                )

            decisions.append(
                MonitoringDecision(
                    ticker=ticker,
                    is_holding=True,
                    action=action,
                    rank=rank,
                    suitability_score=score,
                    expected_return_20d=exp20,
                    current_weight=round(curr_wt, 4),
                    target_weight=round(targ_wt, 4),
                    in_current_index=in_index,
                    reason=reason,
                    replacement_candidate=replacement_ticker,
                    net_improvement_bps=net_improvement_bps,
                )
            )

        # 2. Evaluate all unowned current Nasdaq-100 constituents.
        for pred in predictions:
            if pred.ticker in holdings:
                continue
            targ_wt = target_map.get(pred.ticker, 0.0)
            if not pred.eligible:
                action = CandidateAction.REJECT.value
                reason = f"Ineligible: {pred.exclusion_reason or pred.data_status}"
            elif targ_wt > 0.0:
                action = CandidateAction.BUY.value
                reason = f"Selected by portfolio optimizer (target {targ_wt*100:.1f}%, score={pred.suitability_score:.1f})."
            elif pred.suitability_score >= self.risk_config.min_suitability_score - 3 and pred.expected_return_20d > 0:
                action = CandidateAction.WATCH.value
                reason = "Attractive standalone rank, awaiting diversification slot or cost-effective entry."
            else:
                action = CandidateAction.REJECT.value
                reason = f"Insufficient risk-adjusted attractiveness (score={pred.suitability_score:.1f}, E[20d]={pred.expected_return_20d*100:+.2f}%)."

            decisions.append(
                MonitoringDecision(
                    ticker=pred.ticker,
                    is_holding=False,
                    action=action,
                    rank=pred.rank,
                    suitability_score=pred.suitability_score,
                    expected_return_20d=pred.expected_return_20d,
                    current_weight=0.0,
                    target_weight=round(targ_wt, 4),
                    in_current_index=pred.ticker in current_index_tickers,
                    reason=reason,
                )
            )

        return decisions
