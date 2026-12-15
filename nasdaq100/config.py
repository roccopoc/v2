"""Configuration dataclasses and environment loading."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def load_dotenv(env_path: Path = Path(".env")) -> None:
    """Populate os.environ from a local .env file without overriding existing env vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


load_dotenv()


@dataclass
class NasdaqSourceConfig:
    """Authoritative Nasdaq-100 source references."""

    official_overview_url: str = "https://indexes.nasdaq.com/Index/Overview/NDX"
    official_methodology_url: str = "https://indexes.nasdaq.com/docs/methodology_NDX.pdf"
    api_constituents_url: str = "https://api.nasdaq.com/api/quote/list-type/nasdaq100"
    request_timeout_seconds: int = 20


@dataclass
class AlpacaConfig:
    """Alpaca Markets API configuration (paper trading by default)."""

    api_key: str = field(default_factory=lambda: os.getenv("ALPACA_API_KEY", ""))
    secret_key: str = field(default_factory=lambda: os.getenv("ALPACA_SECRET_KEY", ""))
    trading_base_url: str = field(
        default_factory=lambda: os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")
    )
    data_base_url: str = field(
        default_factory=lambda: os.getenv("ALPACA_DATA_URL", "https://data.alpaca.markets")
    )
    feed: str = field(default_factory=lambda: os.getenv("ALPACA_DATA_FEED", "iex"))
    request_timeout_seconds: int = 20

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.secret_key)


@dataclass
class TelegramConfig:
    """Telegram Bot reporting configuration."""

    bot_token: str = field(default_factory=lambda: os.getenv("TELEGRAM_BOT_TOKEN", ""))
    chat_id: str = field(default_factory=lambda: os.getenv("TELEGRAM_CHAT_ID", ""))
    max_message_length: int = 3900
    request_timeout_seconds: int = 15

    @property
    def is_configured(self) -> bool:
        return bool(self.bot_token and self.chat_id)


@dataclass
class RiskConfig:
    """Portfolio construction and monitoring risk limits."""

    initial_capital: float = 100_000.0
    min_cash_reserve_pct: float = 0.03
    max_cash_reserve_pct: float = 1.00
    max_position_weight: float = 0.18
    min_position_weight: float = 0.015
    max_sector_weight: float = 0.50
    max_portfolio_volatility: float = 0.48
    max_stock_volatility: float = 0.95
    max_drawdown_limit: float = 0.60
    min_avg_daily_dollar_volume: float = 5_000_000.0
    max_adv_participation: float = 0.01
    max_pairwise_correlation: float = 0.90
    min_suitability_score: float = 42.0
    max_positions: int = 25
    transaction_cost_bps: float = 10.0  # round-trip slippage + fees estimate per side
    replacement_min_score_delta: float = 8.0
    replacement_min_net_return_hurdle: float = 0.005  # 50 bps over 20d net of costs
    ranking_alert_delta: int = 15


@dataclass
class AppConfig:
    """Top-level system configuration."""

    data_dir: Path = field(default_factory=lambda: Path(os.getenv("NDX_DATA_DIR", "data")))
    dry_run: bool = True
    execute_orders: bool = False
    historical_days: int = 320
    benchmarks: tuple[str, ...] = ("QQQ", "SPY")
    nasdaq_source: NasdaqSourceConfig = field(default_factory=NasdaqSourceConfig)
    alpaca: AlpacaConfig = field(default_factory=AlpacaConfig)
    telegram: TelegramConfig = field(default_factory=TelegramConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)

    @property
    def snapshots_dir(self) -> Path:
        return self.data_dir / "snapshots"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def state_dir(self) -> Path:
        return self.data_dir / "state"

    @property
    def telegram_log_path(self) -> Path:
        return self.data_dir / "telegram_outbox.log"

    def ensure_dirs(self) -> None:
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)
