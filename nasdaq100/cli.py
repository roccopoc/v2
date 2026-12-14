"""Command-line interface for the Nasdaq-100 AI Hedge Fund."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from nasdaq100.config import AppConfig
from nasdaq100.pipeline import HedgeFundPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ndx-fund",
        description="Complete Dynamic Nasdaq-100 AI Hedge Fund Research & Portfolio Engine",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Directory for dated snapshots, reports, state, and Telegram outbox logs.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use live Nasdaq-100, Alpaca, and Telegram endpoints (requires env vars).",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute orders after all automated risk checks pass (paper API by default).",
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Optional override as-of date (YYYY-MM-DD).",
    )
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("run", help="Run full discovery, research ranking, portfolio proposal, and monitoring cycle.")
    bt = sub.add_parser("backtest", help="Run historical backtest with survivorship-bias disclosure.")
    bt.add_argument("--rebalance-days", type=int, default=20, help="Rebalance interval in trading days.")
    bt.add_argument("--lookback", type=int, default=120, help="Feature lookback window in trading days.")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = args.command or "run"

    config = AppConfig(
        data_dir=args.data_dir,
        dry_run=not args.live,
        execute_orders=args.execute,
    )
    pipeline = HedgeFundPipeline(config)

    if command == "backtest":
        result = pipeline.run_backtest(
            rebalance_every_days=args.rebalance_days,
            lookback_bars=args.lookback,
        )
        print(f"Backtest Window: {result.start_date} -> {result.end_date}")
        print(f"Final Equity: ${result.final_value:,.2f} (Return: {result.total_return*100:+.2f}%)")
        print(f"Annualized Vol: {result.annualized_volatility*100:.2f}% | Sharpe: {result.sharpe_ratio:.2f} | Max DD: {result.max_drawdown*100:.2f}%")
        print(f"Rebalances: {result.rebalances_count} | Snapshots used: {result.snapshots_used}")
        print(f"Survivorship-bias-free: {result.survivorship_bias_free}")
        if result.bias_warning:
            print(f"WARNING: {result.bias_warning}")
        return 0

    summary = pipeline.run_cycle(as_of_date=args.date)
    proposal = summary["proposal"]
    snapshot = summary["snapshot"]
    avail = summary["availability"]
    ok_count = sum(1 for r in avail if r.ohlcv_available)

    print(f"Universe: {snapshot.count} constituents (source: {snapshot.source})")
    print(f"Data downloads: {ok_count}/{len(avail)} succeeded")
    print(
        f"Portfolio Proposal: {len(proposal.allocations)} positions | "
        f"Cash: ${proposal.cash_dollars:,.2f} ({proposal.cash_weight*100:.1f}%) | "
        f"E[20d]: {proposal.expected_portfolio_return_20d*100:+.2f}% | "
        f"Vol: {proposal.expected_portfolio_volatility*100:.2f}%"
    )
    print(f"Automated Risk Checks: {'ALL PASSED' if proposal.all_checks_passed else 'FAILED'}")
    for chk in proposal.risk_checks:
        print(f"  [{'PASS' if chk.passed else 'FAIL'}] {chk.name}: {chk.actual_value} (limit {chk.limit_value})")
    executed = summary.get("executed_orders") or []
    print(f"Executed orders: {len(executed)}")
    for order in executed:
        err = f" | error={order['error']}" if order.get("error") else ""
        print(f"  - {str(order.get('side', '')).upper()} {order.get('ticker')} qty={order.get('qty')} status={order.get('status')}{err}")
    print(f"Full Report saved to: {summary['report_path']}")
    print(f"Telegram outbox messages: {len(pipeline.telegram.sent_messages)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
