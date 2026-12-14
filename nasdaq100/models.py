"""Core domain data models for the Nasdaq-100 AI Hedge Fund."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ConstituentStatus(str, Enum):
    ACTIVE = "active"
    REMOVED = "removed"
    PENDING_REVIEW = "pending_review"
    TICKER_CHANGED = "ticker_changed"


class HoldingAction(str, Enum):
    HOLD = "HOLD"
    INCREASE = "INCREASE"
    REDUCE = "REDUCE"
    SELL = "SELL"


class CandidateAction(str, Enum):
    WATCH = "WATCH"
    BUY = "BUY"
    REJECT = "REJECT"


class MessageCategory(str, Enum):
    UNIVERSE_DISCOVERY = "UNIVERSE_DISCOVERY"
    UNIVERSE_CHANGE = "UNIVERSE_CHANGE"
    DATA_STATUS = "DATA_STATUS"
    RESEARCH_REPORT = "RESEARCH_REPORT"
    RESEARCH_RECOMMENDATION = "RESEARCH_RECOMMENDATION"
    EXECUTED_TRADE = "EXECUTED_TRADE"
    PORTFOLIO_CHANGE = "PORTFOLIO_CHANGE"
    RANKING_ALERT = "RANKING_ALERT"
    RISK_ALERT = "RISK_ALERT"


@dataclass
class Constituent:
    """Single Nasdaq-100 security (supports multiple share classes, no 100-symbol cap)."""

    ticker: str
    company_name: str
    sector: str = "Unknown"
    status: ConstituentStatus = ConstituentStatus.ACTIVE
    share_class: Optional[str] = None
    index_weight: Optional[float] = None
    cusip: Optional[str] = None
    alpaca_tradable: Optional[bool] = None
    alpaca_active: Optional[bool] = None
    alpaca_fractionable: Optional[bool] = None
    exchange: Optional[str] = None
    notes: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Constituent:
        d = dict(data)
        d["status"] = ConstituentStatus(d.get("status", "active"))
        return cls(**d)


@dataclass
class UniverseSnapshot:
    """Dated snapshot of the complete Nasdaq-100 constituent universe."""

    as_of_date: str  # YYYY-MM-DD
    source: str
    fetched_at: str
    constituents: list[Constituent]
    validated_against_alpaca: bool = False
    is_fallback: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def tickers(self) -> list[str]:
        return [c.ticker for c in self.constituents if c.status == ConstituentStatus.ACTIVE]

    @property
    def count(self) -> int:
        return len(self.tickers)

    def to_dict(self) -> dict[str, Any]:
        return {
            "as_of_date": self.as_of_date,
            "source": self.source,
            "fetched_at": self.fetched_at,
            "validated_against_alpaca": self.validated_against_alpaca,
            "is_fallback": self.is_fallback,
            "count": self.count,
            "metadata": self.metadata,
            "constituents": [c.to_dict() for c in self.constituents],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UniverseSnapshot:
        return cls(
            as_of_date=data["as_of_date"],
            source=data["source"],
            fetched_at=data.get("fetched_at", utc_now_iso()),
            constituents=[Constituent.from_dict(c) for c in data["constituents"]],
            validated_against_alpaca=bool(data.get("validated_against_alpaca", False)),
            is_fallback=bool(data.get("is_fallback", False)),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class UniverseDiff:
    """Detected changes between two Nasdaq-100 snapshots."""

    previous_date: Optional[str]
    current_date: str
    added: list[Constituent] = field(default_factory=list)
    removed: list[Constituent] = field(default_factory=list)
    ticker_changes: list[dict[str, str]] = field(default_factory=list)
    sector_changes: list[dict[str, str]] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.removed or self.ticker_changes or self.sector_changes)


@dataclass
class OHLCVBar:
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class DataAvailabilityRecord:
    """Per-constituent data feed status so missing feeds never silently drop stocks."""

    ticker: str
    ohlcv_available: bool
    bars_count: int
    fundamentals_available: bool = False
    earnings_available: bool = False
    missing_fields: list[str] = field(default_factory=list)
    error: Optional[str] = None
    last_date: Optional[str] = None


@dataclass
class FundamentalData:
    ticker: str
    pe_ratio: Optional[float] = None
    revenue_growth_yoy: Optional[float] = None
    profit_margin: Optional[float] = None
    debt_to_equity: Optional[float] = None
    market_cap: Optional[float] = None
    available: bool = False


@dataclass
class EarningsData:
    ticker: str
    next_earnings_date: Optional[str] = None
    last_eps_actual: Optional[float] = None
    last_eps_estimate: Optional[float] = None
    eps_surprise_pct: Optional[float] = None
    available: bool = False


@dataclass
class ConstituentFeatures:
    """Full research feature vector computed for a Nasdaq-100 constituent."""

    ticker: str
    as_of_date: str
    last_close: float
    bars_count: int
    returns: dict[str, Optional[float]]  # 1d, 5d, 10d, 20d, 60d, 120d, 252d
    rsi_14: Optional[float]
    macd_line: Optional[float]
    macd_signal: Optional[float]
    macd_histogram: Optional[float]
    ema_12: Optional[float]
    ema_26: Optional[float]
    ema_50: Optional[float]
    ema_200: Optional[float]
    sma_20: Optional[float]
    sma_50: Optional[float]
    sma_200: Optional[float]
    bb_upper: Optional[float]
    bb_middle: Optional[float]
    bb_lower: Optional[float]
    bb_pct_b: Optional[float]
    bb_bandwidth: Optional[float]
    atr_14: Optional[float]
    adx_14: Optional[float]
    relative_volume: Optional[float]
    volatility_20d: Optional[float]
    volatility_60d: Optional[float]
    beta_qqq_60d: Optional[float]
    beta_spy_60d: Optional[float]
    max_drawdown: Optional[float]
    corr_qqq_60d: Optional[float]
    corr_spy_60d: Optional[float]
    avg_daily_volume_20d: Optional[float]
    avg_daily_dollar_volume_20d: Optional[float]
    volume_cv_20d: Optional[float]
    intraday_range_pct_20d: Optional[float]
    fundamentals: Optional[FundamentalData] = None
    earnings: Optional[EarningsData] = None
    data_status: str = "ok"
    missing_fields: list[str] = field(default_factory=list)


@dataclass
class ResearchPrediction:
    """AI Investment Research Committee output for a single constituent."""

    ticker: str
    company_name: str
    sector: str
    rank: Optional[int]
    eligible: bool
    expected_return_1d: float
    expected_return_5d: float
    expected_return_20d: float
    expected_volatility: float
    prob_positive_20d: float
    downside_risk_cvar_95: float
    prediction_uncertainty: float
    suitability_score: float
    risk_adjusted_return: float
    sub_model_signals: dict[str, float] = field(default_factory=dict)
    rationale: str = ""
    exclusion_reason: Optional[str] = None
    data_status: str = "ok"
    recommended_max_weight: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RiskCheckResult:
    name: str
    passed: bool
    actual_value: str
    limit_value: str
    details: str = ""


@dataclass
class PortfolioAllocation:
    ticker: str
    company_name: str
    sector: str
    target_weight: float
    target_dollars: float
    target_shares: float
    last_price: float
    expected_return_20d: float
    suitability_score: float
    risk_adjusted_return: float
    rank: Optional[int]
    rationale: str


@dataclass
class ExcludedCandidate:
    ticker: str
    rank: Optional[int]
    suitability_score: float
    expected_return_20d: float
    reason: str


@dataclass
class PortfolioProposal:
    """Complete pre-execution portfolio proposal for Telegram review & automated checks."""

    as_of_date: str
    total_capital: float
    allocations: list[PortfolioAllocation]
    excluded_top_candidates: list[ExcludedCandidate]
    cash_dollars: float
    cash_weight: float
    expected_portfolio_return_20d: float
    expected_portfolio_volatility: float
    sector_weights: dict[str, float]
    risk_checks: list[RiskCheckResult]
    all_checks_passed: bool
    universe_count: int
    eligible_count: int
    is_executed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HoldingPosition:
    ticker: str
    shares: float
    avg_cost: float
    current_price: float
    sector: str = "Unknown"
    in_current_index: bool = True

    @property
    def market_value(self) -> float:
        return self.shares * self.current_price


@dataclass
class MonitoringDecision:
    ticker: str
    is_holding: bool
    action: str  # HoldingAction or CandidateAction value
    rank: Optional[int]
    suitability_score: float
    expected_return_20d: float
    current_weight: float
    target_weight: float
    in_current_index: bool
    reason: str
    replacement_candidate: Optional[str] = None
    net_improvement_bps: Optional[float] = None


@dataclass
class BacktestResult:
    start_date: str
    end_date: str
    initial_capital: float
    final_value: float
    total_return: float
    annualized_volatility: float
    sharpe_ratio: float
    max_drawdown: float
    rebalances_count: int
    survivorship_bias_free: bool
    bias_warning: Optional[str]
    snapshots_used: list[str]
    equity_curve: list[dict[str, Any]] = field(default_factory=list)
