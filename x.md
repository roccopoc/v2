Got it. **The AI hedge fund should research and select from the entire Nasdaq-100 universe, not a handpicked list of 50–200 stocks.**

That changes the portfolio construction requirements in the master prompt.

The system should:

- Automatically obtain the complete, current Nasdaq-100 constituent list.
- Download historical data for every constituent through Alpaca.
- Evaluate all constituents using the same research and prediction pipeline.
- Rank all 100+ companies.
- Select only the strongest opportunities.
- Construct its initial $100,000 portfolio from those candidates.
- Continuously monitor every constituent, including stocks it doesn't own.
- Detect when an existing holding should be replaced by a better opportunity.

The Nasdaq-100 is a dynamic index, so the constituent list must be updated periodically rather than hardcoded. It also includes non-financial companies, so the system should not assume it represents the entire US stock market.

## **1. Replace Section 3 of the master prompt with this**

# NASDAQ-100 COMPLETE INVESTMENT UNIVERSE — MANDATORY

The AI hedge fund must use the **entire Nasdaq-100 index constituent universe** as its exclusive stock-selection universe.

Do not use a manually selected list of stocks.

Do not limit research to the largest companies.

Do not select stocks based on predefined preferences.

## A. Dynamic constituent discovery

Implement a dedicated Nasdaq-100 constituent manager.

It must:

1. Retrieve the latest official Nasdaq-100 constituent list from a reliable source.
2. Maintain all current index constituents, including multiple eligible share classes.
3. Record ticker, company name, sector, and constituent status.
4. Save dated snapshots of constituent lists.
5. Detect additions, removals, ticker changes, and corporate actions.
6. Update the research universe following official index changes.
7. Validate symbols against Alpaca's asset information.
8. Alert Telegram when the constituent universe changes.

Use Nasdaq's official index information and methodology as the authoritative reference:

[https://indexes.nasdaq.com/Index/Overview/NDX](https://indexes.nasdaq.com/Index/Overview/NDX)

[https://indexes.nasdaq.com/docs/methodology_NDX.pdf](https://indexes.nasdaq.com/docs/methodology_NDX.pdf)

Do not hardcode a static constituent list as the permanent universe.

If the official constituent source is unavailable, use the last successfully validated snapshot and alert Telegram. Never silently substitute an incomplete list.

The Nasdaq-100 can temporarily contain more than 100 securities, including multiple share classes, so do not impose an arbitrary 100-symbol limit.

## B. Complete market research

Every constituent must pass through the same research pipeline.

Collect:

- Historical OHLCV data.
- 1-day, 5-day, 10-day, 20-day, 60-day, 120-day and 252-day returns.
- RSI.
- MACD.
- EMA and SMA.
- Bollinger Bands.
- ATR.
- ADX.
- Relative volume.
- Historical volatility.
- Rolling beta.
- Maximum drawdown.
- Correlation with other constituents.
- Correlation with QQQ and SPY.
- Liquidity metrics.
- Fundamental data where available.
- Earnings information where available.

Use Alpaca as the primary market data and execution provider.

Track data availability individually for each constituent. A missing data feed must not silently remove a stock from the research universe.

## C. AI investment research committee

The AI must analyze every Nasdaq-100 constituent and produce:

- Expected 1-day return.
- Expected 5-day return.
- Expected 20-day return.
- Expected volatility.
- Probability of positive returns.
- Downside risk.
- Prediction uncertainty.
- Investment suitability score.
- Risk-adjusted expected return.

Rank every eligible constituent.

Produce a complete ranked research report, not just the top 10.

The AI must be able to conclude that an asset is unattractive and assign it a zero allocation.

## D. Initial $100,000 portfolio

The AI must autonomously select investments from the complete Nasdaq-100 universe.

It must not be required to buy every constituent.

The portfolio optimizer should choose the best opportunities based on:

- Expected return.
- Risk-adjusted return.
- Prediction uncertainty.
- Diversification.
- Correlation.
- Sector exposure.
- Liquidity.
- Volatility.
- Drawdown risk.
- Cash reserves.

Use the existing portfolio risk limits.

Do not simply buy the 10 highest predicted-return stocks. Optimize the portfolio as a whole.

Before executing initial orders:

1. Rank the complete universe.
2. Generate the proposed portfolio.
3. Explain every selected investment.
4. Explain why other highly ranked stocks were excluded.
5. Calculate cash allocation.
6. Validate all risk constraints.
7. Send the complete proposal to Telegram.
8. Execute only after all automated checks pass.

## E. Continuous monitoring

The AI must continue monitoring every current Nasdaq-100 constituent, not just its holdings.

This allows it to discover opportunities outside its current portfolio.

For existing holdings, determine whether to:

- Hold.
- Increase.
- Reduce.
- Sell.

For unowned constituents, determine whether to:

- Watch.
- Buy.
- Reject.

A better-ranked investment does not automatically trigger a trade. Any replacement must account for transaction costs, tax-independent paper accounting, portfolio impact, and risk constraints.

## F. Index changes

When a stock leaves the Nasdaq-100:

- Flag it for portfolio review.
- Alert Telegram.
- Reevaluate whether holding it remains justified.
- Do not automatically sell solely because of index removal.

When a new stock enters:

- Download its available history.
- Validate data.
- Generate its features.
- Evaluate it with the same models.
- Add it to the investment ranking.

## G. Historical bias protection

For historical backtesting, use historical Nasdaq-100 constituent membership whenever available.

Never backtest the entire historical period using today's constituents alone.

This would introduce survivorship bias by excluding companies that previously belonged to the index but later left it.

If historical constituent snapshots are unavailable, clearly disclose this limitation and do not present the backtest as survivorship-bias-free.

## H. Telegram research reporting

Send notifications for:

- Initial complete universe discovery.
- Total constituents discovered.
- Successful and failed data downloads.
- Newly added constituents.
- Removed constituents.
- Complete ranked investment report.
- Initial portfolio recommendation.
- Portfolio changes.
- Major changes in investment rankings.

The Telegram system must distinguish between research recommendations and actual executed trades.

The complete Nasdaq-100 universe must remain the AI hedge fund's investment opportunity set throughout its operation.

## **2. One technical detail worth emphasizing**

The Nasdaq-100 isn't necessarily exactly 100 tradable ticker symbols at every moment. For example, Alphabet has two share classes, and index methodology can permit temporary constituent counts above 100.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://beta.indexes.nasdaq.com\&sz=32)

beta.indexes.nasdaq.com+2



I'd also insist on **historical constituent membership** for proper backtesting. Otherwise, your AI could appear much more profitable than it really is.

**The intended behavior is: research the entire Nasdaq-100, select the best portfolio, and continuously look for better opportunities across the entire index.**