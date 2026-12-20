"""End-to-end Nasdaq-100 AI Hedge Fund pipeline orchestration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import strategy_tuning as tuning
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

        # 5. Load current Alpaca positions & equity (unless explicitly passed in)
        account_equity = self.provider.get_account_equity()
        portfolio_capital = account_equity if account_equity and account_equity > 0 else self.config.risk.initial_capital

        if existing_holdings is not None:
            holdings = existing_holdings
        else:
            raw_positions = self.provider.get_positions()
            sector_lookup = {c.ticker: c.sector for c in snapshot.constituents}
            ticker_set = set(tickers)
            holdings = {}
            for sym, pos_info in raw_positions.items():
                last_px = (
                    features_map[sym].last_close
                    if sym in features_map
                    else pos_info.get("current_price", 0.0)
                )
                holdings[sym] = HoldingPosition(
                    ticker=sym,
                    shares=pos_info.get("shares", 0.0),
                    avg_cost=pos_info.get("avg_cost", 0.0),
                    current_price=last_px,
                    sector=sector_lookup.get(sym, "Unknown"),
                    in_current_index=sym in ticker_set,
                )

        # 6. Build diversified portfolio proposal & run all automated risk checks
        proposal = self.optimizer.build_proposal(
            as_of_date=snapshot.as_of_date,
            predictions=predictions,
            features_map=features_map,
            corr_matrix=corr_matrix,
            capital=portfolio_capital,
        )
        self.telegram.notify_portfolio_proposal(proposal)

        # 7. Continuous monitoring across every constituent (owned + unowned)
        decisions = self.monitor.evaluate(
            holdings=holdings,
            predictions=predictions,
            target_proposal=proposal,
            current_index_tickers=set(tickers),
            total_equity=portfolio_capital,
        )
        if holdings:
            self.telegram.notify_monitoring_changes(decisions)

        # 8. Optional rebalance-aware order execution ONLY after all automated checks pass
        executed_orders: list[dict[str, object]] = []
        if self.config.execute_orders and proposal.all_checks_passed:
            target_shares_map = {a.ticker: a.target_shares for a in proposal.allocations}
            price_map = {a.ticker: a.last_price for a in proposal.allocations}
            for sym, pos in holdings.items():
                if sym not in price_map:
                    price_map[sym] = pos.current_price

            sells: list[tuple[str, float]] = []
            buys: list[tuple[str, float]] = []
            for sym in sorted(set(target_shares_map) | set(holdings)):
                current_sh = holdings[sym].shares if sym in holdings else 0.0
                target_sh = target_shares_map.get(sym, 0.0)
                delta = target_sh - current_sh
                px = price_map.get(sym, 0.0)
                if abs(delta) * px < 25.0:
                    continue
                if delta < 0:
                    sells.append((sym, abs(delta)))
                else:
                    buys.append((sym, delta))

            for sym, qty in sells:
                executed_orders.append(
                    self.provider.submit_market_order(ticker=sym, qty=qty, side="sell")
                )
            for sym, qty in buys:
                executed_orders.append(
                    self.provider.submit_market_order(ticker=sym, qty=qty, side="buy")
                )
            if executed_orders:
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
            "strategy_config": {
                "trend_momentum_weight": tuning.TREND_MOMENTUM_WEIGHT,
                "mean_reversion_weight": tuning.MEAN_REVERSION_WEIGHT,
                "risk_quality_weight": tuning.RISK_QUALITY_WEIGHT,
                "liquidity_regime_weight": tuning.LIQUIDITY_REGIME_WEIGHT,
                "max_positions": self.config.risk.max_positions,
                "min_cash_reserve_pct": self.config.risk.min_cash_reserve_pct,
                "max_position_weight": self.config.risk.max_position_weight,
                "max_sector_weight": self.config.risk.max_sector_weight,
                "min_suitability_score": self.config.risk.min_suitability_score,
            },
            "executed_orders": executed_orders,
            "telegram_messages_sent": len(self.telegram.sent_messages),
        }
        with report_path.open("w", encoding="utf-8") as fh:
            json.dump(report_payload, fh, indent=2)

        # Publish stable web feeds for pocius.fun (latest.json + history.json)
        self._write_web_feeds(report_payload)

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

    def _write_web_feeds(self, report_payload: dict[str, Any]) -> None:
        latest_path = self.config.reports_dir / "latest.json"
        with latest_path.open("w", encoding="utf-8") as fh:
            json.dump(report_payload, fh, indent=2)

        history_path = self.config.reports_dir / "history.json"
        history: list[dict[str, Any]] = []
        if history_path.exists():
            try:
                loaded = json.loads(history_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    history = loaded
            except (json.JSONDecodeError, OSError):
                history = []

        snap = report_payload["snapshot"]
        prop = report_payload["portfolio_proposal"]
        entry = {
            "date": snap["as_of_date"],
            "universe_count": snap["count"],
            "eligible_count": prop["eligible_count"],
            "positions_count": len(prop["allocations"]),
            "cash_weight": prop["cash_weight"],
            "total_capital": prop["total_capital"],
            "expected_return_20d": prop["expected_portfolio_return_20d"],
            "expected_volatility": prop["expected_portfolio_volatility"],
            "all_checks_passed": prop["all_checks_passed"],
            "executed_orders_count": len(report_payload["executed_orders"]),
            "monitoring_summary": report_payload["monitoring_summary"],
        }
        history = [h for h in history if h.get("date") != entry["date"]]
        history.append(entry)
        history.sort(key=lambda h: str(h.get("date", "")))
        with history_path.open("w", encoding="utf-8") as fh:
            json.dump(history, fh, indent=2)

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
