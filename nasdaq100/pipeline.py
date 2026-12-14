"""End-to-end Nasdaq-100 AI Hedge Fund pipeline orchestration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from nasdaq100.backtest import Backtester
from nasdaq100.config import AppConfig
from nasdaq100.data import (
    AlpacaClient,
    SyntheticMarketDataProvider,
    download_universe_market_data,
)
from nasdaq100.features import build_feature_set
from nasdaq100.models import HoldingPosition, UniverseSnapshot
from nasdaq100.monitor import PortfolioMonitor
from nasdaq100.portfolio import PortfolioOptimizer
from nasdaq100.research import ResearchCommittee, detect_ranking_shifts
from nasdaq100.telegram import TelegramReporter
from nasdaq100.universe import (
    Nasdaq100UniverseManager,
    NasdaqLiveFetcher,
    build_demo_constituents,
)


class HedgeFundPipeline:
    """Runs discovery -> data -> features -> committee ranking -> optimization -> checks -> Telegram -> optional execution."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.config.ensure_dirs()
        self.telegram = TelegramReporter(
            config=config.telegram,
            dry_run=config.dry_run,
            outbox_path=config.telegram_log_path,
        )
        if config.dry_run or not config.alpaca.is_configured:
            self.provider: AlpacaClient | SyntheticMarketDataProvider = SyntheticMarketDataProvider(seed=42)
        else:
            self.provider = AlpacaClient(config.alpaca)

        if config.dry_run:
            fetcher = lambda: (build_demo_constituents(102), "synthetic_demo_universe")
        else:
            live = NasdaqLiveFetcher(config.nasdaq_source)
            fetcher = live.fetch

        self.universe_mgr = Nasdaq100UniverseManager(
            snapshots_dir=config.snapshots_dir,
            fetcher=fetcher,
            alpaca_validator=self.provider,
            telegram=self.telegram,
        )
        self.committee = ResearchCommittee(config.risk)
        self.optimizer = PortfolioOptimizer(config.risk)
        self.monitor = PortfolioMonitor(config.risk)
        self.backtester = Backtester(config.risk)

    @property
    def _ranks_state_path(self) -> Path:
        return self.config.state_dir / "previous_ranks.json"

    def _load_previous_ranks(self) -> dict[str, int]:
        if not self._ranks_state_path.exists():
            return {}
        try:
            with self._ranks_state_path.open("r", encoding="utf-8") as fh:
                return {str(k): int(v) for k, v in json.load(fh).items()}
        except (json.JSONDecodeError, ValueError, OSError):
            return {}

    def _save_ranks(self, ranks: dict[str, int]) -> None:
        with self._ranks_state_path.open("w", encoding="utf-8") as fh:
            json.dump(ranks, fh, indent=2, sort_keys=True)

    def run_cycle(
        self,
        as_of_date: Optional[str] = None,
        existing_holdings: Optional[dict[str, HoldingPosition]] = None,
    ) -> dict[str, Any]:
        # 1. Dynamic constituent discovery & snapshot diffing
        snapshot, diff = self.universe_mgr.refresh(as_of_date=as_of_date)
        tickers = snapshot.tickers

        # 2. Download market data for every constituent + QQQ + SPY
        bars_map, fund_map, earn_map, availability = download_universe_market_data(
            tickers=tickers,
            provider=self.provider,
            days=self.config.historical_days,
            end_date=as_of_date,
            benchmarks=self.config.benchmarks,
        )
        self.telegram.notify_data_status(availability)
        avail_map = {r.ticker: r for r in availability}

        # 3. Compute full feature vectors and pairwise correlation matrix
        features_map, corr_matrix = build_feature_set(
            tickers=tickers,
            bars_map=bars_map,
            fundamentals_map=fund_map,
            earnings_map=earn_map,
            qqq_ticker=self.config.benchmarks[0],
            spy_ticker=self.config.benchmarks[1],
        )

        # 4. Evaluate and rank the COMPLETE Nasdaq-100 universe
        predictions = self.committee.evaluate_universe(
            constituents=snapshot.constituents,
            features_map=features_map,
            availability_map=avail_map,
        )
        self.telegram.notify_full_ranking_report(predictions, snapshot.as_of_date)

        # Detect major ranking shifts vs previous cycle
        prev_ranks = self._load_previous_ranks()
        current_ranks = {p.ticker: p.rank for p in predictions if p.rank is not None}
        shifts = detect_ranking_shifts(
            prev_ranks, predictions, threshold=self.config.risk.ranking_alert_delta
        )
        if shifts:
            self.telegram.notify_ranking_shifts(shifts, self.config.risk.ranking_alert_delta)
        self._save_ranks(current_ranks)

        # 5. Build diversified portfolio proposal & run all automated risk checks
        proposal = self.optimizer.build_proposal(
            as_of_date=snapshot.as_of_date,
            predictions=predictions,
            features_map=features_map,
            corr_matrix=corr_matrix,
            capital=self.config.risk.initial_capital,
        )
        self.telegram.notify_portfolio_proposal(proposal)

        # 6. Continuous monitoring across every constituent (owned + unowned)
        holdings = existing_holdings or {}
        total_equity = (
            sum(p.market_value for p in holdings.values()) + max(0.0, self.config.risk.initial_capital - sum(p.market_value for p in holdings.values()))
            if holdings
            else self.config.risk.initial_capital
        )
        decisions = self.monitor.evaluate(
            holdings=holdings,
            predictions=predictions,
            target_proposal=proposal,
            current_index_tickers=set(tickers),
            total_equity=total_equity,
        )
        if holdings:
            self.telegram.notify_monitoring_changes(decisions)

        # 7. Optional order execution ONLY after all automated checks pass
        executed_orders: list[dict[str, object]] = []
        if self.config.execute_orders and proposal.all_checks_passed:
            for alloc in proposal.allocations:
                order = self.provider.submit_market_order(
                    ticker=alloc.ticker,
                    qty=alloc.target_shares,
                    side="buy",
                )
                executed_orders.append(order)
            proposal.is_executed = True
            self.telegram.notify_executed_trades(executed_orders)

        # 8. Persist full JSON report
        report_path = self.config.reports_dir / f"report_{snapshot.as_of_date}.json"
        report_payload = {
            "snapshot": snapshot.to_dict(),
            "diff": {
                "previous_date": diff.previous_date,
                "current_date": diff.current_date,
                "added": [c.ticker for c in diff.added],
                "removed": [c.ticker for c in diff.removed],
                "ticker_changes": diff.ticker_changes,
            },
            "data_summary": {
                "total": len(availability),
                "successful": sum(1 for r in availability if r.ohlcv_available),
                "failed": sum(1 for r in availability if not r.ohlcv_available),
            },
            "full_ranking": [p.to_dict() for p in predictions],
            "ranking_shifts": shifts,
            "portfolio_proposal": proposal.to_dict(),
            "monitoring_summary": {
                action: sum(1 for d in decisions if d.action == action)
                for action in ("HOLD", "INCREASE", "REDUCE", "SELL", "WATCH", "BUY", "REJECT")
            },
            "executed_orders": executed_orders,
            "telegram_messages_sent": len(self.telegram.sent_messages),
        }
        with report_path.open("w", encoding="utf-8") as fh:
            json.dump(report_payload, fh, indent=2)

        return {
            "snapshot": snapshot,
            "diff": diff,
            "availability": availability,
            "predictions": predictions,
            "proposal": proposal,
            "decisions": decisions,
            "executed_orders": executed_orders,
            "report_path": report_path,
        }

    def run_backtest(
        self,
        snapshots: Optional[list[UniverseSnapshot]] = None,
        rebalance_every_days: int = 20,
        lookback_bars: int = 120,
    ):
        hist_snaps = snapshots if snapshots is not None else self.universe_mgr.load_historical_snapshots()
        if not hist_snaps:
            snap, _ = self.universe_mgr.refresh()
            hist_snaps = [snap]

        all_tickers = sorted({t for s in hist_snaps for t in s.tickers})
        bars_map, _, _, _ = download_universe_market_data(
            tickers=all_tickers,
            provider=self.provider,
            days=max(self.config.historical_days, lookback_bars + 140),
            benchmarks=self.config.benchmarks,
        )
        return self.backtester.run(
            bars_map=bars_map,
            historical_snapshots=hist_snaps,
            rebalance_every_days=rebalance_every_days,
            lookback_bars=lookback_bars,
            qqq_ticker=self.config.benchmarks[0],
            spy_ticker=self.config.benchmarks[1],
        )
