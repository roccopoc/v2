"""Telegram notification and research reporting system.

Strictly distinguishes between research recommendations, universe changes,
risk alerts, and actual executed trades. Falls back to an outbox log file
when Telegram credentials are not configured or in dry-run mode.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from nasdaq100.config import TelegramConfig
from nasdaq100.models import (
    DataAvailabilityRecord,
    MessageCategory,
    MonitoringDecision,
    PortfolioProposal,
    ResearchPrediction,
    UniverseDiff,
    UniverseSnapshot,
)

CATEGORY_HEADERS = {
    MessageCategory.UNIVERSE_DISCOVERY: "[UNIVERSE DISCOVERY]",
    MessageCategory.UNIVERSE_CHANGE: "[UNIVERSE CHANGE]",
    MessageCategory.DATA_STATUS: "[DATA STATUS]",
    MessageCategory.RESEARCH_REPORT: "[RESEARCH REPORT — NOT AN ORDER]",
    MessageCategory.RESEARCH_RECOMMENDATION: "[RESEARCH RECOMMENDATION — NOT EXECUTED]",
    MessageCategory.EXECUTED_TRADE: "[EXECUTED TRADE — PAPER/LIVE]",
    MessageCategory.PORTFOLIO_CHANGE: "[PORTFOLIO CHANGE]",
    MessageCategory.RANKING_ALERT: "[RANKING ALERT]",
    MessageCategory.RISK_ALERT: "[RISK ALERT]",
}


class TelegramReporter:
    """Sends chunked, categorized notifications to Telegram or a local outbox log."""

    def __init__(
        self,
        config: TelegramConfig,
        dry_run: bool = True,
        outbox_path: Optional[Path] = None,
    ) -> None:
        self.config = config
        self.dry_run = dry_run
        self.outbox_path = outbox_path
        self.sent_messages: list[dict[str, str]] = []

    def send(self, category: MessageCategory, body: str) -> list[str]:
        header = CATEGORY_HEADERS.get(category, f"[{category.value}]")
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        full_text = f"{header}\n({timestamp})\n\n{body.strip()}"
        chunks = self._chunk_text(full_text, self.config.max_message_length)

        for idx, chunk in enumerate(chunks, start=1):
            label = chunk if len(chunks) == 1 else f"[{idx}/{len(chunks)}]\n{chunk}"
            self.sent_messages.append({"category": category.value, "text": label})
            if self.dry_run or not self.config.is_configured:
                self._write_outbox(category.value, label)
            else:
                self._post_telegram(label)
        return chunks

    def _chunk_text(self, text: str, max_len: int) -> list[str]:
        if len(text) <= max_len:
            return [text]
        chunks: list[str] = []
        lines = text.splitlines()
        current: list[str] = []
        current_len = 0
        for line in lines:
            add_len = len(line) + 1
            if current and current_len + add_len > max_len:
                chunks.append("\n".join(current))
                current = [line]
                current_len = len(line) + 1
            else:
                current.append(line)
                current_len += add_len
        if current:
            chunks.append("\n".join(current))
        return chunks

    def _write_outbox(self, category: str, text: str) -> None:
        if not self.outbox_path:
            return
        self.outbox_path.parent.mkdir(parents=True, exist_ok=True)
        with self.outbox_path.open("a", encoding="utf-8") as fh:
            fh.write("=" * 60 + "\n")
            fh.write(f"CATEGORY: {category}\n")
            fh.write(text + "\n")

    def _post_telegram(self, text: str) -> None:
        url = f"https://api.telegram.org/bot{self.config.bot_token}/sendMessage"
        payload = json.dumps(
            {
                "chat_id": self.config.chat_id,
                "text": text,
                "disable_web_page_preview": True,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.request_timeout_seconds):
                pass
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            # Log locally so notifications are never silently dropped on transient errors.
            self._write_outbox("TELEGRAM_DELIVERY_FAILED", f"{exc}\n\n{text}")

    # --- High-level reporting helpers ---

    def notify_universe_discovery(self, snapshot: UniverseSnapshot) -> None:
        fallback_note = " (FALLBACK SNAPSHOT)" if snapshot.is_fallback else ""
        alpaca_note = "Validated" if snapshot.validated_against_alpaca else "Not validated"
        body = (
            f"As of: {snapshot.as_of_date}\n"
            f"Source: {snapshot.source}{fallback_note}\n"
            f"Total constituents discovered: {snapshot.count}\n"
            f"Alpaca asset validation: {alpaca_note}"
        )
        self.send(MessageCategory.UNIVERSE_DISCOVERY, body)

    def notify_universe_diff(self, diff: UniverseDiff) -> None:
        if not diff.has_changes:
            return
        lines = [
            f"Previous snapshot: {diff.previous_date or 'none'}",
            f"Current snapshot: {diff.current_date}",
        ]
        if diff.added:
            lines.append(f"\nAdded ({len(diff.added)}):")
            for c in diff.added:
                lines.append(f"  + {c.ticker} — {c.company_name} [{c.sector}]")
        if diff.removed:
            lines.append(f"\nRemoved ({len(diff.removed)}) [flagged for review, NOT auto-sold]:")
            for c in diff.removed:
                lines.append(f"  - {c.ticker} — {c.company_name} [{c.sector}]")
        if diff.ticker_changes:
            lines.append(f"\nTicker changes ({len(diff.ticker_changes)}):")
            for ch in diff.ticker_changes:
                lines.append(f"  ~ {ch['old_ticker']} -> {ch['new_ticker']} ({ch.get('company_name', '')})")
        self.send(MessageCategory.UNIVERSE_CHANGE, "\n".join(lines))

    def notify_universe_fallback(self, reason: str, snapshot: UniverseSnapshot) -> None:
        body = (
            f"Official Nasdaq-100 source unavailable.\n"
            f"Reason: {reason}\n"
            f"Using last validated snapshot: {snapshot.as_of_date} ({snapshot.count} constituents).\n"
            f"No incomplete list was substituted."
        )
        self.send(MessageCategory.RISK_ALERT, body)

    def notify_data_status(self, records: list[DataAvailabilityRecord]) -> None:
        ok = [r for r in records if r.ohlcv_available]
        failed = [r for r in records if not r.ohlcv_available]
        lines = [
            f"Total universe symbols processed: {len(records)}",
            f"Successful OHLCV downloads: {len(ok)}",
            f"Failed OHLCV downloads: {len(failed)}",
        ]
        if failed:
            lines.append("\nFailed symbols (retained in universe, marked unavailable):")
            for r in failed:
                lines.append(f"  ! {r.ticker}: {r.error or 'no data'}")
        self.send(MessageCategory.DATA_STATUS, "\n".join(lines))

    def notify_full_ranking_report(self, predictions: list[ResearchPrediction], as_of_date: str) -> None:
        lines = [
            f"Complete Nasdaq-100 Ranked Research Report ({as_of_date})",
            f"Total evaluated: {len(predictions)} | Eligible: {sum(1 for p in predictions if p.eligible)}",
            "",
            "Rank | Ticker | Score | E[20d] | Vol | P(>0) | Uncert | RAR | Status",
            "-" * 74,
        ]
        for p in predictions:
            rank_s = f"{p.rank:>4d}" if p.rank is not None else "  --"
            status = "OK" if p.eligible else f"EXCL ({p.exclusion_reason or p.data_status})"
            lines.append(
                f"{rank_s} | {p.ticker:<6s} | {p.suitability_score:5.1f} | "
                f"{p.expected_return_20d*100:+6.2f}% | {p.expected_volatility*100:4.1f}% | "
                f"{p.prob_positive_20d*100:4.0f}% | {p.prediction_uncertainty*100:5.2f}% | "
                f"{p.risk_adjusted_return:+5.2f} | {status}"
            )
        self.send(MessageCategory.RESEARCH_REPORT, "\n".join(lines))

    def notify_portfolio_proposal(self, proposal: PortfolioProposal) -> None:
        lines = [
            f"Initial/Target Portfolio Proposal ({proposal.as_of_date})",
            f"Capital: ${proposal.total_capital:,.2f} | Selected: {len(proposal.allocations)} / {proposal.universe_count}",
            f"Cash Reserve: ${proposal.cash_dollars:,.2f} ({proposal.cash_weight*100:.1f}%)",
            f"Expected 20d Return: {proposal.expected_portfolio_return_20d*100:+.2f}%",
            f"Expected Annualized Vol: {proposal.expected_portfolio_volatility*100:.2f}%",
            f"Automated Risk Checks: {'ALL PASSED' if proposal.all_checks_passed else 'FAILED'}",
            "",
            "Selected Allocations:",
        ]
        for a in proposal.allocations:
            lines.append(
                f"  - {a.ticker:<6s} {a.target_weight*100:5.2f}% (${a.target_dollars:>9,.2f}, "
                f"{a.target_shares:7.2f} sh) | Rank #{a.rank} | Score {a.suitability_score:.1f} | {a.rationale}"
            )
        if proposal.excluded_top_candidates:
            lines.append("\nExcluded Highly Ranked Candidates:")
            for ex in proposal.excluded_top_candidates:
                lines.append(
                    f"  x {ex.ticker:<6s} (Rank #{ex.rank}, Score {ex.suitability_score:.1f}): {ex.reason}"
                )
        lines.append("\nRisk Checks:")
        for chk in proposal.risk_checks:
            mark = "PASS" if chk.passed else "FAIL"
            lines.append(f"  [{mark}] {chk.name}: {chk.actual_value} (limit: {chk.limit_value})")
        self.send(MessageCategory.RESEARCH_RECOMMENDATION, "\n".join(lines))

    def notify_executed_trades(self, orders: list[dict[str, object]]) -> None:
        if not orders:
            return
        lines = [f"Executed {len(orders)} orders:"]
        for o in orders:
            err = f" | error={o['error']}" if o.get("error") else ""
            lines.append(
                f"  {o.get('side', '').upper()} {o.get('ticker')} | "
                f"qty={o.get('qty')} | status={o.get('status')} | mode={o.get('mode', 'paper')}{err}"
            )
        self.send(MessageCategory.EXECUTED_TRADE, "\n".join(lines))

    def notify_monitoring_changes(self, decisions: list[MonitoringDecision]) -> None:
        actionable = [d for d in decisions if d.action in {"BUY", "SELL", "INCREASE", "REDUCE"}]
        if not actionable:
            return
        lines = [f"Actionable Portfolio Monitoring Signals ({len(actionable)}):"]
        for d in actionable:
            idx_flag = "" if d.in_current_index else " [REMOVED FROM NDX]"
            repl = f" -> replace with {d.replacement_candidate}" if d.replacement_candidate else ""
            lines.append(
                f"  {d.action:<8s} {d.ticker:<6s}{idx_flag} | Rank #{d.rank} | "
                f"wt {d.current_weight*100:.1f}% -> {d.target_weight*100:.1f}% | {d.reason}{repl}"
            )
        self.send(MessageCategory.PORTFOLIO_CHANGE, "\n".join(lines))

    def notify_ranking_shifts(self, shifts: list[dict[str, object]], threshold: int) -> None:
        if not shifts:
            return
        lines = [f"Major Ranking Changes (|delta| >= {threshold}):"]
        for s in shifts:
            lines.append(
                f"  {s['ticker']:<6s}: #{s['previous_rank']} -> #{s['current_rank']} ({s['delta']:+d})"
            )
        self.send(MessageCategory.RANKING_ALERT, "\n".join(lines))
