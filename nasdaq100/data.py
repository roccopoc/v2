"""Alpaca market data, asset validation, and paper/live execution providers.

Includes a deterministic SyntheticMarketDataProvider for dry-run and unit tests.
Tracks per-constituent data availability so missing feeds never silently drop stocks.

Checks whether a STOCK:
* Has gone up or down Lately
* Is calm or volatile
* The liquidity of the stock (is it easy to buy)
* Which stocks move together like twins (check whether there are any correlations)
* Theres any missiing data
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta
from typing import Optional

import numpy as np

from nasdaq100.config import AlpacaConfig
from nasdaq100.models import (
    DataAvailabilityRecord,
    EarningsData,
    FundamentalData,
    OHLCVBar,
)


class AlpacaClient:
    """Minimal REST client for Alpaca Trading & Market Data v2 APIs using stdlib urllib."""

    def __init__(self, config: AlpacaConfig) -> None:
        self.config = config

    def _headers(self) -> dict[str, str]:
        return {
            "APCA-API-KEY-ID": self.config.api_key,
            "APCA-API-SECRET-KEY": self.config.secret_key,
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

    def _get_json(self, url: str) -> dict:
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        with urllib.request.urlopen(req, timeout=self.config.request_timeout_seconds) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def get_asset(self, ticker: str) -> Optional[dict[str, object]]:
        if not self.config.is_configured:
            return None
        url = f"{self.config.trading_base_url.rstrip('/')}/v2/assets/{urllib.parse.quote(ticker)}"
        try:
            return self._get_json(url)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            return None
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            return None

    def get_bars(
        self,
        ticker: str,
        days: int = 320,
        end_date: Optional[str] = None,
    ) -> list[OHLCVBar]:
        if not self.config.is_configured:
            raise RuntimeError("Alpaca API credentials are not configured.")
        end_dt = date.fromisoformat(end_date) if end_date else date.today()
        start_dt = end_dt - timedelta(days=int(days * 1.55))
        params = urllib.parse.urlencode(
            {
                "timeframe": "1Day",
                "start": f"{start_dt.isoformat()}T00:00:00Z",
                "end": f"{end_dt.isoformat()}T23:59:59Z",
                "adjustment": "split",
                "feed": self.config.feed,
                "limit": 1000,
            }
        )
        bars: list[OHLCVBar] = []
        page_token: Optional[str] = None
        while True:
            q = f"{params}&page_token={urllib.parse.quote(page_token)}" if page_token else params
            url = f"{self.config.data_base_url.rstrip('/')}/v2/stocks/{urllib.parse.quote(ticker)}/bars?{q}"
            data = self._get_json(url)
            for item in data.get("bars") or []:
                bars.append(
                    OHLCVBar(
                        date=str(item["t"])[:10],
                        open=float(item["o"]),
                        high=float(item["h"]),
                        low=float(item["l"]),
                        close=float(item["c"]),
                        volume=float(item["v"]),
                    )
                )
            page_token = data.get("next_page_token")
            if not page_token:
                break
        return bars[-days:]

    def get_fundamentals(self, ticker: str) -> FundamentalData:
        # Alpaca stock data v2 does not natively include full fundamentals; return explicit unavailable marker.
        return FundamentalData(ticker=ticker, available=False)

    def get_earnings(self, ticker: str) -> EarningsData:
        return EarningsData(ticker=ticker, available=False)

    def get_account_equity(self) -> Optional[float]:
        if not self.config.is_configured:
            return None
        url = f"{self.config.trading_base_url.rstrip('/')}/v2/account"
        try:
            data = self._get_json(url)
            return float(data["equity"])
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, KeyError, ValueError):
            return None

    def get_positions(self) -> dict[str, dict[str, float]]:
        if not self.config.is_configured:
            return {}
        url = f"{self.config.trading_base_url.rstrip('/')}/v2/positions"
        try:
            req = urllib.request.Request(url, headers=self._headers(), method="GET")
            with urllib.request.urlopen(req, timeout=self.config.request_timeout_seconds) as resp:
                items = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            return {}
        positions: dict[str, dict[str, float]] = {}
        for item in items or []:
            sym = str(item.get("symbol", "")).upper()
            if not sym:
                continue
            positions[sym] = {
                "shares": float(item.get("qty", 0.0)),
                "avg_cost": float(item.get("avg_entry_price", 0.0)),
                "current_price": float(item.get("current_price", 0.0)),
            }
        return positions

    def submit_market_order(self, ticker: str, qty: float, side: str) -> dict[str, object]:
        if not self.config.is_configured:
            raise RuntimeError("Alpaca API credentials are not configured.")
        url = f"{self.config.trading_base_url.rstrip('/')}/v2/orders"
        mode = "paper" if "paper-api" in self.config.trading_base_url else "live"
        payload = json.dumps(
            {
                "symbol": ticker,
                "qty": str(round(qty, 4)),
                "side": side.lower(),
                "type": "market",
                "time_in_force": "day",
            }
        ).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers=self._headers(), method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.config.request_timeout_seconds) as resp:
                result = json.loads(resp.read().decode("utf-8"))
            return {
                "ticker": ticker,
                "qty": round(qty, 4),
                "side": side.lower(),
                "status": result.get("status", "submitted"),
                "order_id": result.get("id"),
                "mode": mode,
            }
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            return {
                "ticker": ticker,
                "qty": round(qty, 4),
                "side": side.lower(),
                "status": "rejected",
                "error": f"HTTP {exc.code}: {err_body}",
                "mode": mode,
            }
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            return {
                "ticker": ticker,
                "qty": round(qty, 4),
                "side": side.lower(),
                "status": "error",
                "error": str(exc),
                "mode": mode,
            }


class SyntheticMarketDataProvider:
    """Deterministic market data generator for dry-run demos and automated tests."""

    def __init__(
        self,
        seed: int = 42,
        missing_tickers: Optional[set[str]] = None,
    ) -> None:
        self.seed = seed
        self.missing_tickers = set(missing_tickers or set())
        self._cache: dict[str, list[OHLCVBar]] = {}

    def get_asset(self, ticker: str) -> Optional[dict[str, object]]:
        if ticker in self.missing_tickers:
            return {"symbol": ticker, "tradable": True, "status": "active", "fractionable": True, "exchange": "NASDAQ"}
        return {
            "symbol": ticker,
            "tradable": True,
            "status": "active",
            "fractionable": True,
            "exchange": "NASDAQ",
        }

    def _trading_dates(self, days: int, end_date: Optional[str]) -> list[str]:
        end_dt = date.fromisoformat(end_date) if end_date else date(2026, 12, 11)
        dates: list[str] = []
        cursor = end_dt
        while len(dates) < days:
            if cursor.weekday() < 5:
                dates.append(cursor.isoformat())
            cursor -= timedelta(days=1)
        dates.reverse()
        return dates

    def _market_factors(self, days: int, end_date: Optional[str]) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.seed)
        spy = rng.normal(0.00045, 0.0095, size=days)
        qqq = 1.18 * spy + rng.normal(0.00015, 0.006, size=days)
        return qqq, spy

    def get_bars(
        self,
        ticker: str,
        days: int = 320,
        end_date: Optional[str] = None,
    ) -> list[OHLCVBar]:
        if ticker in self.missing_tickers:
            raise RuntimeError(f"Simulated data feed outage for {ticker}")
        cache_key = f"{ticker}:{days}:{end_date or 'default'}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        dates = self._trading_dates(days, end_date)
        qqq_rets, spy_rets = self._market_factors(days, end_date)

        if ticker == "QQQ":
            rets = qqq_rets
            start_price = 480.0
            base_vol = 35_000_000.0
        elif ticker == "SPY":
            rets = spy_rets
            start_price = 560.0
            base_vol = 60_000_000.0
        else:
            ticker_seed = self.seed + sum((i + 1) * ord(ch) for i, ch in enumerate(ticker))
            rng = np.random.default_rng(ticker_seed)
            beta = float(rng.uniform(0.55, 1.65))
            alpha = float(rng.normal(0.00025, 0.00095))
            idio_vol = float(rng.uniform(0.008, 0.026))
            # Make dual share classes GOOGL/GOOG tightly correlated.
            if ticker in {"GOOGL", "GOOG"}:
                shared_rng = np.random.default_rng(self.seed + 9999)
                shared = shared_rng.normal(0.0005, 0.012, size=days)
                rets = 1.05 * qqq_rets + shared * 0.5 + rng.normal(0.0, 0.0012, size=days)
                start_price = 185.0
                base_vol = 20_000_000.0
            else:
                rets = alpha + beta * qqq_rets + rng.normal(0.0, idio_vol, size=days)
                start_price = float(rng.uniform(35.0, 520.0))
                base_vol = float(rng.uniform(800_000.0, 18_000_000.0))

        price = start_price
        rng_bar = np.random.default_rng(self.seed + hash(ticker) % 100000)
        bars: list[OHLCVBar] = []
        for dt, r in zip(dates, rets):
            r_clamped = float(np.clip(r, -0.18, 0.18))
            close = max(1.0, price * (1.0 + r_clamped))
            open_p = max(1.0, price * (1.0 + float(rng_bar.normal(0.0, 0.0025))))
            spread = abs(r_clamped) * 0.5 + float(rng_bar.uniform(0.004, 0.014))
            high = max(open_p, close) * (1.0 + spread * 0.5)
            low = min(open_p, close) * (1.0 - spread * 0.5)
            vol = max(1000.0, base_vol * float(rng_bar.lognormal(0.0, 0.25)))
            bars.append(
                OHLCVBar(
                    date=dt,
                    open=round(open_p, 4),
                    high=round(high, 4),
                    low=round(low, 4),
                    close=round(close, 4),
                    volume=round(vol, 2),
                )
            )
            price = close

        self._cache[cache_key] = bars
        return bars

    def get_fundamentals(self, ticker: str) -> FundamentalData:
        if ticker in self.missing_tickers:
            return FundamentalData(ticker=ticker, available=False)
        rng = np.random.default_rng(self.seed + sum(ord(c) for c in ticker) * 13)
        return FundamentalData(
            ticker=ticker,
            pe_ratio=round(float(rng.uniform(14.0, 58.0)), 2),
            revenue_growth_yoy=round(float(rng.uniform(-0.04, 0.35)), 4),
            profit_margin=round(float(rng.uniform(0.06, 0.38)), 4),
            debt_to_equity=round(float(rng.uniform(0.10, 1.80)), 2),
            market_cap=round(float(rng.uniform(18e9, 2.5e12)), 0),
            available=True,
        )

    def get_earnings(self, ticker: str) -> EarningsData:
        if ticker in self.missing_tickers:
            return EarningsData(ticker=ticker, available=False)
        rng = np.random.default_rng(self.seed + sum(ord(c) for c in ticker) * 29)
        est = round(float(rng.uniform(0.8, 5.5)), 2)
        surprise_pct = round(float(rng.normal(0.04, 0.08)), 4)
        actual = round(est * (1.0 + surprise_pct), 2)
        return EarningsData(
            ticker=ticker,
            next_earnings_date=(date(2027, 1, 20) + timedelta(days=int(rng.integers(0, 25)))).isoformat(),
            last_eps_actual=actual,
            last_eps_estimate=est,
            eps_surprise_pct=surprise_pct,
            available=True,
        )

    def get_account_equity(self) -> Optional[float]:
        return None

    def get_positions(self) -> dict[str, dict[str, float]]:
        return {}

    def submit_market_order(self, ticker: str, qty: float, side: str) -> dict[str, object]:
        return {
            "ticker": ticker,
            "qty": round(qty, 4),
            "side": side.lower(),
            "status": "simulated_fill",
            "mode": "dry_run",
        }


def download_universe_market_data(
    tickers: list[str],
    provider: AlpacaClient | SyntheticMarketDataProvider,
    days: int = 320,
    end_date: Optional[str] = None,
    benchmarks: tuple[str, ...] = ("QQQ", "SPY"),
) -> tuple[
    dict[str, list[OHLCVBar]],
    dict[str, FundamentalData],
    dict[str, EarningsData],
    list[DataAvailabilityRecord],
]:
    """Download OHLCV, fundamentals, and earnings for every constituent plus benchmarks.

    Never drops a ticker silently when a feed fails — returns an explicit
    DataAvailabilityRecord for every symbol.
    """
    bars_map: dict[str, list[OHLCVBar]] = {}
    fundamentals_map: dict[str, FundamentalData] = {}
    earnings_map: dict[str, EarningsData] = {}
    availability: list[DataAvailabilityRecord] = []

    for bench in benchmarks:
        try:
            bars_map[bench] = provider.get_bars(bench, days=days, end_date=end_date)
        except Exception:
            bars_map[bench] = []

    for ticker in tickers:
        missing: list[str] = []
        error_msg: Optional[str] = None
        ohlcv_ok = False
        last_dt: Optional[str] = None
        bars: list[OHLCVBar] = []

        try:
            bars = provider.get_bars(ticker, days=days, end_date=end_date)
            if bars:
                bars_map[ticker] = bars
                ohlcv_ok = True
                last_dt = bars[-1].date
            else:
                missing.append("ohlcv")
                error_msg = "Empty bars returned"
        except Exception as exc:
            missing.append("ohlcv")
            error_msg = str(exc)

        fund = provider.get_fundamentals(ticker)
        fundamentals_map[ticker] = fund
        if not fund.available:
            missing.append("fundamentals")

        earn = provider.get_earnings(ticker)
        earnings_map[ticker] = earn
        if not earn.available:
            missing.append("earnings")

        availability.append(
            DataAvailabilityRecord(
                ticker=ticker,
                ohlcv_available=ohlcv_ok,
                bars_count=len(bars),
                fundamentals_available=fund.available,
                earnings_available=earn.available,
                missing_fields=missing,
                error=error_msg,
                last_date=last_dt,
            )
        )

    return bars_map, fundamentals_map, earnings_map, availability
