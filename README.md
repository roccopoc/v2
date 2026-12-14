# Nasdaq-100 AI Hedge Fund System

## HOW IT WORKS


1. it takes a roll cell from universe.py (which is a list of tickers that are in the nasdaq 100)
2. it checks the data directory to see if there is a snapshot of the nasdaq 100 for the current date

3. COllects data from data.py and features.py
    It asks for:
        * whether the stock has gone up or down lately
        * Is it calm or volatile
        * The liquidity of the stock (is it easy to buy)
        * Some other features (For now - none)
        * Missing data

4. 4 Different ML models look and track the following
    1. one checks whether the stock is climbing
    2. Checks whether the stock has dropped by a lot or has jumped too fast
    3. RISK MODEL - checks whether a stock is steady or risky
    4. CROWD model - checks whether a lot of people are currently trading the specific stock 

5. Packs a safe portfolio
    * keeps a 10% cash reserve for safety
    * Never puts a stock at more than 12% and a 30% in a sector
    * Wont buy twin stocks (like GOOGL and GOOG) 
    * Runs safety checks which (if they fail) will block a placement of a trade

6. Watchdog
    * tracks the performance of all 100+ stocks and only suggests swapping a stock if the new one is clearly better than the old one after paying the costs of swapping

7. Telegram
    * Sends you a message of its ranked list, what it wants to buy and what it wants to sell, why it skipped other stocks, etc.

# AI STUFF:

## Features
- **Dynamic Universe Manager (`nasdaq100/universe.py`)**: Fetches live official Nasdaq-100 constituents (no hardcoded permanent list, no 100-symbol cap — preserves dual share classes like `GOOGL`/`GOOG`), saves dated snapshots (`data/snapshots/ndx_YYYY-MM-DD.json`), detects additions/removals/ticker changes/sector shifts, validates symbols against Alpaca, and falls back strictly to the last validated snapshot with a Telegram alert.
- **Market Data & Availability Tracking (`nasdaq100/data.py`)**: Alpaca Markets v2 REST client (paper trading by default) plus deterministic synthetic dry-run provider. Tracks per-constituent feed status (`DataAvailabilityRecord`) so missing data never silently removes a stock.
- **Complete Feature Pipeline (`nasdaq100/features.py`)**: 1d/5d/10d/20d/60d/120d/252d returns, RSI(14), MACD, EMA(12/26/50/200), SMA(20/50/200), Bollinger Bands, ATR(14), ADX(14), relative volume, 20d/60d annualized volatility, rolling beta & correlation vs `QQQ` and `SPY`, max drawdown, pairwise correlation matrix, liquidity metrics, and optional fundamentals/earnings.
- **AI Investment Research Committee (`nasdaq100/research.py`)**: Multi-model ensemble (trend/momentum, mean-reversion, risk/quality, liquidity/regime) predicting 1d/5d/20d returns, volatility, probability of positive return, 95% CVaR downside risk, prediction uncertainty, risk-adjusted return, and suitability score. Ranks the complete universe.
- **Portfolio Optimizer (`nasdaq100/portfolio.py`)**: Optimizes the $100,000 portfolio holistically using correlation/diversification penalties, sector caps, ADV liquidity limits, volatility ceiling, and minimum cash reserves, returning explicit pass/fail risk checks and explanations for excluded top-ranked stocks.
- **Continuous Monitoring (`nasdaq100/monitor.py`)**: Evaluates every constituent (`HOLD`/`INCREASE`/`REDUCE`/`SELL` for holdings; `WATCH`/`BUY`/`REJECT` for unowned). Replacement requires clearing transaction costs. Index removals are flagged for review without auto-selling solely for removal.
- **Historical Bias Protection (`nasdaq100/backtest.py`)**: Uses dated point-in-time snapshots when available and explicitly sets `survivorship_bias_free = False` with a prominent warning otherwise.
- **Telegram Reporting (`nasdaq100/telegram.py`)**: Categorizes and chunks messages (distinguishing research recommendations from executed trades). Logs locally to `data/telegram_outbox.log` in dry-run mode or when credentials are unset.

## Quickstart
```bash
# Run full dry-run research & portfolio proposal cycle (no API keys required)
python3 -m nasdaq100.cli run

# Run historical backtest with survivorship-bias disclosure
python3 -m nasdaq100.cli backtest

# Run tests
python3 -m unittest discover -s tests -v
```

## Live Mode
Copy `.env.example` to your environment and export `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, `TELEGRAM_BOT_TOKEN`, and `TELEGRAM_CHAT_ID`, then run:
```bash
python3 -m nasdaq100.cli --live run
# Add --execute only when ready to submit orders after automated risk checks pass
```
