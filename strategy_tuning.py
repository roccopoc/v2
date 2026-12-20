"""Easy Strategy & Factor Strength Tuning File.

Edit the numbers in this file to adjust how aggressively the AI picks stocks,
how much it trusts each factor, and how it sizes positions—without touching
the core engine code inside `nasdaq100/`.
"""

# ==============================================================================
# 1. SUB-MODEL BLEND WEIGHTS (Should roughly sum to 1.0)
# ==============================================================================
TREND_MOMENTUM_WEIGHT = 0.30    # Weight on price trend & multi-horizon momentum
MEAN_REVERSION_WEIGHT = 0.36    # Weight on contrarian RSI / Bollinger pullbacks
RISK_QUALITY_WEIGHT = 0.22      # Weight on low-vol, fundamentals & earnings
LIQUIDITY_REGIME_WEIGHT = 0.12  # Weight on institutional volume & spread quality

# ==============================================================================
# 2. TREND & MOMENTUM FACTOR STRENGTHS
# ==============================================================================
MOMENTUM_20D_STRENGTH = 0.10    # 1-month return multiplier
MOMENTUM_60D_STRENGTH = 0.07    # 3-month return multiplier
MOMENTUM_120D_STRENGTH = 0.05   # 6-month return multiplier
MOMENTUM_252D_STRENGTH = 0.03   # 12-month return multiplier
MA_TREND_STRENGTH = 0.012       # Bonus/penalty for price vs SMA20 / SMA50
MA200_TREND_STRENGTH = 0.010    # Bonus/penalty for price vs SMA200
MACD_STRENGTH = 4.0             # MACD histogram multiplier
ADX_STRONG_TREND_MULT = 1.15    # Multiplier when ADX >= 25 (strong trend)
ADX_WEAK_TREND_MULT = 0.85      # Multiplier when ADX < 15 (choppy market)

# ==============================================================================
# 3. MEAN-REVERSION & QUALITY FACTOR STRENGTHS
# ==============================================================================
RSI_EXTREME_STRENGTH = 0.022    # Tilt when RSI < 30 (oversold) or > 75 (overbought)
RSI_MODERATE_STRENGTH = 0.008   # Tilt when RSI < 40 or > 65
BB_EXTREME_STRENGTH = 0.012     # Bollinger %B extreme reversal tilt
SHORT_PULLBACK_5D_STRENGTH = 0.18  # Contrarian weight on 5-day return

LOW_VOL_PREFERENCE = 0.05       # Positive = prefers calmer stocks (set 0.0 to ignore vol)
LOW_DRAWDOWN_PREFERENCE = 0.05  # Positive = prefers smaller historical drawdowns
FUNDAMENTALS_STRENGTH = 0.04    # Weight on YoY revenue growth & profit margins
EARNINGS_SURPRISE_STRENGTH = 0.08  # Weight on latest EPS surprise %

# ==============================================================================
# 4. PORTFOLIO AGGRESSIVENESS & POSITION LIMITS
# ==============================================================================
MAX_POSITIONS = None            # None = unlimited positions (buy every qualifying stock)
MIN_CASH_RESERVE_PCT = 0.03     # Target 97% capital deployed (3% cash buffer)
MAX_POSITION_WEIGHT = 0.18      # Max % of portfolio in any single stock (0.18 = 18%)
MIN_POSITION_WEIGHT = 0.015     # Drop tiny dust positions below 1.5%
MAX_SECTOR_WEIGHT = 0.50        # Max % in any single sector (0.50 = 50%)
MAX_PORTFOLIO_VOLATILITY = 0.48 # Annualized portfolio vol ceiling before scaling down
MIN_SUITABILITY_SCORE = 42.0    # Minimum 0-100 score required to qualify

# ==============================================================================
# 5. POSITION SIZING CURVE (How strongly winners get bigger weights)
# ==============================================================================
CONVICTION_EXPONENT = 1.3       # Higher = more concentrated in top suitability scores
RAR_EXPONENT = 1.5              # Higher = more concentrated in top risk-adjusted returns
VOLATILITY_PENALTY_POWER = 0.5  # 0.5 = sqrt(vol) penalty; 0.0 = ignore vol; 1.0 = full 1/vol
CORRELATION_PENALTY = 0.55      # 0.0 = ignore correlation; higher = penalize correlated names
