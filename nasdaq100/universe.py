"""Dynamic Nasdaq-100 constituent universe manager.

- Fetches the live official Nasdaq-100 constituent list (no hardcoded permanent list).
- Preserves multiple share classes (e.g., GOOGL & GOOG) with NO 100-symbol cap.
- Saves dated snapshots and tracks additions, removals, ticker changes, and sector changes.
- Validates symbols against Alpaca asset metadata.
- Falls back strictly to the last validated snapshot and alerts Telegram if unavailable.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from typing import Callable, Optional, Protocol

from nasdaq100.config import NasdaqSourceConfig
from nasdaq100.models import (
    Constituent,
    ConstituentStatus,
    UniverseDiff,
    UniverseSnapshot,
    utc_now_iso,
)
from nasdaq100.telegram import TelegramReporter

MIN_PLAUSIBLE_NDX_CONSTITUENTS = 90


class UniverseUnavailableError(RuntimeError):
    """Raised when live Nasdaq-100 source fails and no validated snapshot exists."""


class AlpacaAssetValidator(Protocol):
    """Protocol for validating symbols against Alpaca asset info."""

    def get_asset(self, ticker: str) -> Optional[dict[str, object]]:
        ...


class NasdaqLiveFetcher:
    """Fetches current Nasdaq-100 constituents from Nasdaq's public index endpoint."""

    def __init__(self, config: NasdaqSourceConfig) -> None:
        self.config = config

    def fetch(self) -> tuple[list[Constituent], str]:
        req = urllib.request.Request(
            self.config.api_constituents_url,
            headers={
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.request_timeout_seconds) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            raise UniverseUnavailableError(f"Failed to fetch Nasdaq-100 API: {exc}") from exc

        rows = (
            raw.get("data", {})
            .get("data", {})
            .get("rows", [])
        )
        if not rows:
            raise UniverseUnavailableError("Nasdaq-100 API returned empty rows")

        constituents: list[Constituent] = []
        for row in rows:
            ticker = str(row.get("symbol", "")).strip().upper()
            if not ticker:
                continue
            name = str(row.get("companyName", ticker)).strip()
            sector = str(row.get("sector", "Unknown")).strip() or "Unknown"
            share_class = _infer_share_class(ticker, name)
            constituents.append(
                Constituent(
                    ticker=ticker,
                    company_name=name,
                    sector=sector,
                    status=ConstituentStatus.ACTIVE,
                    share_class=share_class,
                )
            )
        if len(constituents) < MIN_PLAUSIBLE_NDX_CONSTITUENTS:
            raise UniverseUnavailableError(
                f"Incomplete Nasdaq-100 list received ({len(constituents)} symbols < {MIN_PLAUSIBLE_NDX_CONSTITUENTS})"
            )
        return constituents, self.config.api_constituents_url


def _infer_share_class(ticker: str, name: str) -> Optional[str]:
    lower = name.lower()
    if "class a" in lower:
        return "A"
    if "class b" in lower:
        return "B"
    if "class c" in lower:
        return "C"
    if ticker in {"GOOGL", "FOXA", "NWSA"}:
        return "A"
    if ticker in {"GOOG", "FOX", "NWS"}:
        return "C" if ticker == "GOOG" else "B"
    return None


def _normalize_company_name(name: str) -> str:
    tokens = (
        name.lower()
        .replace(",", "")
        .replace(".", "")
        .replace("inc", "")
        .replace("corp", "")
        .replace("corporation", "")
        .replace("ltd", "")
        .replace("plc", "")
        .replace("class a", "")
        .replace("class b", "")
        .replace("class c", "")
        .split()
    )
    return " ".join(tokens)


class Nasdaq100UniverseManager:
    """Manages dated snapshots, diffs, Alpaca validation, and fallback safety."""

    def __init__(
        self,
        snapshots_dir: Path,
        fetcher: Optional[Callable[[], tuple[list[Constituent], str]]] = None,
        alpaca_validator: Optional[AlpacaAssetValidator] = None,
        telegram: Optional[TelegramReporter] = None,
        min_expected_count: int = MIN_PLAUSIBLE_NDX_CONSTITUENTS,
    ) -> None:
        self.snapshots_dir = snapshots_dir
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.fetcher = fetcher
        self.alpaca_validator = alpaca_validator
        self.telegram = telegram
        self.min_expected_count = min_expected_count

    def list_snapshot_paths(self) -> list[Path]:
        return sorted(self.snapshots_dir.glob("ndx_*.json"))

    def load_snapshot(self, path: Path) -> UniverseSnapshot:
        with path.open("r", encoding="utf-8") as fh:
            return UniverseSnapshot.from_dict(json.load(fh))

    def load_latest_snapshot(self, validated_only: bool = False) -> Optional[UniverseSnapshot]:
        paths = self.list_snapshot_paths()
        for path in reversed(paths):
            snap = self.load_snapshot(path)
            if validated_only and snap.is_fallback:
                continue
            return snap
        return None

    def load_historical_snapshots(self) -> list[UniverseSnapshot]:
        """Return all dated snapshots sorted oldest to newest for bias-protected backtesting."""
        return [self.load_snapshot(p) for p in self.list_snapshot_paths()]

    def save_snapshot(self, snapshot: UniverseSnapshot) -> Path:
        path = self.snapshots_dir / f"ndx_{snapshot.as_of_date}.json"
        with path.open("w", encoding="utf-8") as fh:
            json.dump(snapshot.to_dict(), fh, indent=2, sort_keys=True)
        return path

    def refresh(self, as_of_date: Optional[str] = None) -> tuple[UniverseSnapshot, UniverseDiff]:
        """Refresh the Nasdaq-100 universe, validate with Alpaca, save snapshot, and notify."""
        today = as_of_date or date.today().isoformat()
        previous = self.load_latest_snapshot()

        try:
            if self.fetcher is None:
                raise UniverseUnavailableError("No constituent fetcher configured")
            constituents, source = self.fetcher()
            if len(constituents) < self.min_expected_count:
                raise UniverseUnavailableError(
                    f"Incomplete constituent list ({len(constituents)} < {self.min_expected_count})"
                )
            # Deduplicate strictly by ticker while retaining all share classes (no 100-symbol cap).
            seen: dict[str, Constituent] = {}
            for c in constituents:
                seen[c.ticker.upper()] = c
            deduped = sorted(seen.values(), key=lambda x: x.ticker)

            validated = False
            if self.alpaca_validator is not None:
                self._validate_with_alpaca(deduped)
                validated = True

            snapshot = UniverseSnapshot(
                as_of_date=today,
                source=source,
                fetched_at=utc_now_iso(),
                constituents=deduped,
                validated_against_alpaca=validated,
                is_fallback=False,
            )
            self.save_snapshot(snapshot)
            diff = self.compute_diff(previous, snapshot)
            if self.telegram:
                self.telegram.notify_universe_discovery(snapshot)
                if diff.has_changes:
                    self.telegram.notify_universe_diff(diff)
            return snapshot, diff

        except Exception as exc:
            fallback = self.load_latest_snapshot(validated_only=True) or previous
            if fallback is None:
                raise UniverseUnavailableError(
                    f"Official source failed ({exc}) and no previously validated snapshot exists."
                ) from exc
            fallback_copy = UniverseSnapshot(
                as_of_date=fallback.as_of_date,
                source=fallback.source,
                fetched_at=fallback.fetched_at,
                constituents=fallback.constituents,
                validated_against_alpaca=fallback.validated_against_alpaca,
                is_fallback=True,
                metadata={**fallback.metadata, "fallback_reason": str(exc)},
            )
            if self.telegram:
                self.telegram.notify_universe_fallback(str(exc), fallback_copy)
            diff = UniverseDiff(previous_date=fallback.as_of_date, current_date=fallback.as_of_date)
            return fallback_copy, diff

    def _validate_with_alpaca(self, constituents: list[Constituent]) -> None:
        assert self.alpaca_validator is not None
        for c in constituents:
            asset = self.alpaca_validator.get_asset(c.ticker)
            if asset is None:
                c.alpaca_tradable = False
                c.alpaca_active = False
                c.notes = "Not found in Alpaca asset catalog"
                continue
            c.alpaca_tradable = bool(asset.get("tradable", False))
            c.alpaca_active = str(asset.get("status", "")).lower() == "active"
            c.alpaca_fractionable = bool(asset.get("fractionable", False))
            c.exchange = str(asset.get("exchange", "")) or None

    @staticmethod
    def compute_diff(previous: Optional[UniverseSnapshot], current: UniverseSnapshot) -> UniverseDiff:
        if previous is None:
            return UniverseDiff(
                previous_date=None,
                current_date=current.as_of_date,
                added=list(current.constituents),
            )

        prev_map = {c.ticker: c for c in previous.constituents if c.status == ConstituentStatus.ACTIVE}
        curr_map = {c.ticker: c for c in current.constituents if c.status == ConstituentStatus.ACTIVE}

        added_tickers = sorted(set(curr_map) - set(prev_map))
        removed_tickers = sorted(set(prev_map) - set(curr_map))

        added = [curr_map[t] for t in added_tickers]
        removed = [prev_map[t] for t in removed_tickers]

        # Detect likely ticker changes via matching CUSIP or normalized company name.
        ticker_changes: list[dict[str, str]] = []
        matched_added: set[str] = set()
        matched_removed: set[str] = set()

        for rem in removed:
            rem_norm = _normalize_company_name(rem.company_name)
            for add in added:
                if add.ticker in matched_added:
                    continue
                cusip_match = bool(rem.cusip and add.cusip and rem.cusip == add.cusip)
                name_match = bool(rem_norm and rem_norm == _normalize_company_name(add.company_name))
                if cusip_match or name_match:
                    ticker_changes.append(
                        {
                            "old_ticker": rem.ticker,
                            "new_ticker": add.ticker,
                            "company_name": add.company_name,
                            "match_type": "cusip" if cusip_match else "company_name",
                        }
                    )
                    matched_added.add(add.ticker)
                    matched_removed.add(rem.ticker)
                    break

        added = [c for c in added if c.ticker not in matched_added]
        removed = [c for c in removed if c.ticker not in matched_removed]

        sector_changes: list[dict[str, str]] = []
        for t in sorted(set(curr_map) & set(prev_map)):
            if prev_map[t].sector != curr_map[t].sector:
                sector_changes.append(
                    {
                        "ticker": t,
                        "old_sector": prev_map[t].sector,
                        "new_sector": curr_map[t].sector,
                    }
                )

        return UniverseDiff(
            previous_date=previous.as_of_date,
            current_date=current.as_of_date,
            added=added,
            removed=removed,
            ticker_changes=ticker_changes,
            sector_changes=sector_changes,
        )


def build_demo_constituents(count: int = 102) -> list[Constituent]:
    """Generate a realistic 102-symbol synthetic universe (incl. dual share classes) ONLY for dry-run/tests.

    This is NOT used as a live fallback or permanent universe.
    """
    sectors = [
        "Technology",
        "Communication Services",
        "Consumer Discretionary",
        "Health Care",
        "Industrials",
        "Consumer Staples",
        "Utilities",
        "Energy",
    ]
    constituents: list[Constituent] = [
        Constituent(
            ticker="GOOGL",
            company_name="Alphabet Inc. Class A",
            sector="Communication Services",
            share_class="A",
        ),
        Constituent(
            ticker="GOOG",
            company_name="Alphabet Inc. Class C",
            sector="Communication Services",
            share_class="C",
        ),
    ]
    idx = 1
    while len(constituents) < count:
        sector = sectors[(idx - 1) % len(sectors)]
        ticker = f"NDX{idx:03d}"
        constituents.append(
            Constituent(
                ticker=ticker,
                company_name=f"Synthetic Nasdaq Member {idx:03d} Inc.",
                sector=sector,
            )
        )
        idx += 1
    return constituents
