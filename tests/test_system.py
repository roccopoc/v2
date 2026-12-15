"""Unit and integration tests covering all mandatory Nasdaq-100 requirements."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from nasdaq100.backtest import Backtester
from nasdaq100.config import AppConfig, RiskConfig, TelegramConfig
from nasdaq100.data import SyntheticMarketDataProvider, download_universe_market_data
from nasdaq100.features import build_feature_set
from nasdaq100.models import (
    Constituent,
    ConstituentStatus,
    HoldingPosition,
    MessageCategory,
    UniverseSnapshot,
    utc_now_iso,
)
from nasdaq100.monitor import PortfolioMonitor
from nasdaq100.portfolio import PortfolioOptimizer
from nasdaq100.pipeline import HedgeFundPipeline
from nasdaq100.research import ResearchCommittee, detect_ranking_shifts
from nasdaq100.telegram import TelegramReporter
from nasdaq100.universe import (
    Nasdaq100UniverseManager,
    UniverseUnavailableError,
    build_demo_constituents,
)


class TestUniverseManager(unittest.TestCase):
    def test_supports_over_100_symbols_and_dual_share_classes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = Nasdaq100UniverseManager(
                snapshots_dir=Path(tmp) / "snapshots",
                fetcher=lambda: (build_demo_constituents(103), "test_source"),
            )
            snap, diff = mgr.refresh(as_of_date="2026-12-01")
            self.assertEqual(snap.count, 103)
            self.assertIn("GOOGL", snap.tickers)
            self.assertIn("GOOG", snap.tickers)
            self.assertTrue(diff.has_changes)

    def test_detects_additions_removals_and_ticker_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = build_demo_constituents(101)
            mgr1 = Nasdaq100UniverseManager(
                snapshots_dir=Path(tmp) / "snapshots",
                fetcher=lambda: (base, "test_source"),
            )
            mgr1.refresh(as_of_date="2026-12-01")

            updated = [c for c in base if c.ticker not in {"NDX001", "NDX002"}]
            updated.append(Constituent(ticker="NEW001", company_name="Brand New Corp", sector="Technology"))
            # Same normalized company name as NDX002 -> ticker change
            updated.append(
                Constituent(
                    ticker="NDX2X",
                    company_name="Synthetic Nasdaq Member 002 Inc.",
                    sector="Communication Services",
                )
            )
            mgr2 = Nasdaq100UniverseManager(
                snapshots_dir=Path(tmp) / "snapshots",
                fetcher=lambda: (updated, "test_source"),
            )
            _, diff = mgr2.refresh(as_of_date="2026-12-02")
            self.assertEqual([c.ticker for c in diff.added], ["NEW001"])
            self.assertEqual([c.ticker for c in diff.removed], ["NDX001"])
            self.assertEqual(len(diff.ticker_changes), 1)
            self.assertEqual(diff.ticker_changes[0]["old_ticker"], "NDX002")
            self.assertEqual(diff.ticker_changes[0]["new_ticker"], "NDX2X")

    def test_fallback_to_last_validated_snapshot_and_alerts_telegram(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tg = TelegramReporter(TelegramConfig(), dry_run=True, outbox_path=Path(tmp) / "outbox.log")
            mgr_ok = Nasdaq100UniverseManager(
                snapshots_dir=Path(tmp) / "snapshots",
                fetcher=lambda: (build_demo_constituents(101), "official"),
                telegram=tg,
            )
            mgr_ok.refresh(as_of_date="2026-12-01")

            def broken_fetcher():
                raise RuntimeError("HTTP 503")

            mgr_fail = Nasdaq100UniverseManager(
                snapshots_dir=Path(tmp) / "snapshots",
                fetcher=broken_fetcher,
                telegram=tg,
            )
            snap, _ = mgr_fail.refresh(as_of_date="2026-12-02")
            self.assertTrue(snap.is_fallback)
            self.assertEqual(snap.count, 101)
            categories = [m["category"] for m in tg.sent_messages]
            self.assertIn(MessageCategory.RISK_ALERT.value, categories)

    def test_rejects_incomplete_list_without_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = Nasdaq100UniverseManager(
                snapshots_dir=Path(tmp) / "snapshots",
                fetcher=lambda: (build_demo_constituents(10), "broken_partial"),
            )
            with self.assertRaises(UniverseUnavailableError):
                mgr.refresh(as_of_date="2026-12-01")


class TestResearchPortfolioAndMonitoring(unittest.TestCase):
    def test_missing_feed_retained_in_universe_and_excluded_explicitly(self) -> None:
        constituents = build_demo_constituents(100)
        provider = SyntheticMarketDataProvider(seed=7, missing_tickers={"NDX005"})
        bars, funds, earns, avail = download_universe_market_data(
            [c.ticker for c in constituents], provider, days=260
        )
        avail_map = {r.ticker: r for r in avail}
        self.assertFalse(avail_map["NDX005"].ohlcv_available)

        feats, corr = build_feature_set([c.ticker for c in constituents], bars, funds, earns)
        committee = ResearchCommittee(RiskConfig())
        preds = committee.evaluate_universe(constituents, feats, avail_map)
        self.assertEqual(len(preds), 100)

        missing_pred = next(p for p in preds if p.ticker == "NDX005")
        self.assertFalse(missing_pred.eligible)
        self.assertIsNone(missing_pred.rank)
        self.assertEqual(missing_pred.data_status, "missing_data")

        # Optimizer builds valid diversified portfolio satisfying all automated checks.
        opt = PortfolioOptimizer(RiskConfig())
        proposal = opt.build_proposal("2026-12-11", preds, feats, corr, capital=100_000.0)
        self.assertTrue(proposal.all_checks_passed)
        self.assertGreaterEqual(proposal.cash_weight, RiskConfig().min_cash_reserve_pct - 1e-4)
        self.assertEqual(proposal.universe_count, 100)

    def test_removed_index_holding_flagged_without_auto_sell(self) -> None:
        constituents = build_demo_constituents(95)
        provider = SyntheticMarketDataProvider(seed=12)
        bars, funds, earns, avail = download_universe_market_data(
            [c.ticker for c in constituents], provider, days=260
        )
        feats, corr = build_feature_set([c.ticker for c in constituents], bars, funds, earns)
        committee = ResearchCommittee(RiskConfig())
        preds = committee.evaluate_universe(constituents, feats, {r.ticker: r for r in avail})
        opt = PortfolioOptimizer(RiskConfig())
        proposal = opt.build_proposal("2026-12-11", preds, feats, corr, capital=100_000.0)

        # Pretend the #1 stock was just removed from the index while we own it.
        top_ticker = preds[0].ticker
        current_index = set(c.ticker for c in constituents) - {top_ticker}
        holdings = {
            top_ticker: HoldingPosition(
                ticker=top_ticker,
                shares=50.0,
                avg_cost=100.0,
                current_price=feats[top_ticker].last_close,
                sector=preds[0].sector,
                in_current_index=False,
            )
        }
        monitor = PortfolioMonitor(RiskConfig())
        decisions = monitor.evaluate(holdings, preds, proposal, current_index, 100_000.0)
        d = next(x for x in decisions if x.ticker == top_ticker)
        self.assertFalse(d.in_current_index)
        self.assertIn("not auto-sold", d.reason.lower())
        self.assertNotEqual(d.action, "SELL")

    def test_ranking_shift_detection(self) -> None:
        constituents = build_demo_constituents(95)
        provider = SyntheticMarketDataProvider(seed=9)
        bars, _, _, _ = download_universe_market_data([c.ticker for c in constituents], provider, days=160)
        feats, _ = build_feature_set([c.ticker for c in constituents], bars)
        preds = ResearchCommittee(RiskConfig()).evaluate_universe(constituents, feats)
        prev_ranks = {preds[0].ticker: 40, preds[1].ticker: 2}
        shifts = detect_ranking_shifts(prev_ranks, preds, threshold=15)
        self.assertEqual(len(shifts), 1)
        self.assertEqual(shifts[0]["ticker"], preds[0].ticker)


class TestBacktesterAndPipeline(unittest.TestCase):
    def test_single_snapshot_backtest_discloses_survivorship_bias(self) -> None:
        constituents = build_demo_constituents(25)
        snap = UniverseSnapshot(
            as_of_date="2026-12-11",
            source="test",
            fetched_at=utc_now_iso(),
            constituents=constituents,
        )
        provider = SyntheticMarketDataProvider(seed=3)
        bars, _, _, _ = download_universe_market_data([c.ticker for c in constituents], provider, days=200)
        result = Backtester(RiskConfig()).run(bars, [snap], rebalance_every_days=20, lookback_bars=80)
        self.assertFalse(result.survivorship_bias_free)
        self.assertIsNotNone(result.bias_warning)
        self.assertIn("SURVIVORSHIP BIAS WARNING", result.bias_warning or "")

    def test_full_pipeline_dry_run_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(data_dir=Path(tmp), dry_run=True, execute_orders=True)
            pipeline = HedgeFundPipeline(cfg)
            out = pipeline.run_cycle(as_of_date="2026-12-11")
            self.assertEqual(out["snapshot"].count, 102)
            self.assertTrue(out["proposal"].all_checks_passed)
            self.assertTrue(out["report_path"].exists())
            self.assertTrue(cfg.telegram_log_path.exists())
            cats = {m["category"] for m in pipeline.telegram.sent_messages}
            self.assertIn(MessageCategory.UNIVERSE_DISCOVERY.value, cats)
            self.assertIn(MessageCategory.DATA_STATUS.value, cats)
            self.assertIn(MessageCategory.RESEARCH_REPORT.value, cats)
            self.assertIn(MessageCategory.RESEARCH_RECOMMENDATION.value, cats)
            self.assertIn(MessageCategory.EXECUTED_TRADE.value, cats)

    def test_rebalance_execution_sells_unwanted_and_buys_deltas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(data_dir=Path(tmp), dry_run=True, execute_orders=True)
            pipeline = HedgeFundPipeline(cfg)
            holdings = {
                "OLDX": HoldingPosition(
                    ticker="OLDX",
                    shares=50.0,
                    avg_cost=100.0,
                    current_price=120.0,
                    sector="Technology",
                    in_current_index=False,
                )
            }
            out = pipeline.run_cycle(as_of_date="2026-12-11", existing_holdings=holdings)
            orders = out["executed_orders"]
            self.assertTrue(orders)
            self.assertEqual(orders[0]["ticker"], "OLDX")
            self.assertEqual(orders[0]["side"], "sell")
            self.assertEqual(orders[0]["qty"], 50.0)


if __name__ == "__main__":
    unittest.main()
