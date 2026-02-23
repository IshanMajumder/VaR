import yfinance as yf


def get_spot_price():
    """
    Fetch S&P 500 closing price on Jan 30, 2026 (pricing date)

    Returns
    -------
    S0 : float : S&P 500 closing price on Jan 30, 2026
    """
    raw = yf.download(
        "^GSPC",
        start="2026-01-30",
        end="2026-01-31",
        progress=False,
        auto_adjust=True
    )
    S0 = float(raw["Close"].squeeze())
    return S0


def get_historical_returns():
    """
    Fetch S&P 500 historical prices from Jan 1 2025 to Dec 31 2025
    and calculate returns using the slide convention:

    Return = (S_t-1 - S_t) / S_t

    Returns
    -------
    prices  : pd.Series : Daily closing prices
    returns : pd.Series : Daily returns
    """
    raw = yf.download(
        "^GSPC",
        start="2025-01-01",
        end="2025-12-31",
        progress=False,
        auto_adjust=True
    )

    # Squeeze converts DataFrame to Series
    prices = raw["Close"].squeeze().dropna()

    # Slide convention: (S_t-1 - S_t) / S_t
    returns = (prices.shift(1) - prices) / prices
    returns = returns.dropna()

    return prices, returns


if __name__ == "__main__":

    # Test 1: Get spot price
    print("Fetching spot price...")
    S0 = get_spot_price()
    print(f"S&P 500 on Jan 30 2026 : {S0:.2f}")

    # Test 2: Get historical data
    print("\nFetching historical data...")
    prices, returns = get_historical_returns()
    print(f"Historical Data:")
    print(f"  Trading days     : {len(prices)}")
    print(f"  Return scenarios : {len(returns)}")
    print(f"  First date       : {prices.index[0].date()}")
    print(f"  Last date        : {prices.index[-1].date()}")
    print(f"  First price      : {float(prices.iloc[0]):.2f}")
    print(f"  Last price       : {float(prices.iloc[-1]):.2f}")
    print(f"  Mean return      : {float(returns.mean()):.6f}")
    print(f"  Min return       : {float(returns.min()):.6f}")
    print(f"  Max return       : {float(returns.max()):.6f}")
    print(f"\nFirst 5 prices:")
    print(prices.head())
    print(f"\nFirst 5 returns:")
    print(returns.head())