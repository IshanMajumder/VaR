import numpy as np
from scipy.stats import norm


def black_scholes_call(S, K, T, r, q, sigma):
    """
    Price a European Call Option using Black-Scholes formula

    Parameters
    ----------
    S     : float : Current spot price
    K     : float : Strike price
    T     : float : Time to expiry in years
    r     : float : Risk-free rate
    q     : float : Dividend yield
    sigma : float : Volatility

    Returns
    -------
    price : float : Option price
    d1    : float : d1 term
    d2    : float : d2 term
    """
    # Step 1: Calculate d1
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))

    # Step 2: Calculate d2
    d2 = d1 - sigma * np.sqrt(T)

    # Step 3: Calculate call price
    call = (S * np.exp(-q * T) * norm.cdf(d1)
            - K * np.exp(-r * T) * norm.cdf(d2))

    return call, d1, d2


def compute_greeks(S, K, T, r, q, sigma):
    """
    Compute the four key Greeks of a European Call Option

    Parameters
    ----------
    S     : float : Spot price
    K     : float : Strike price
    T     : float : Time to expiry in years
    r     : float : Risk-free rate
    q     : float : Dividend yield
    sigma : float : Volatility

    Returns
    -------
    dict with keys: price, delta, gamma, vega, rho
    """
    # Get price and d1, d2 from Black-Scholes
    price, d1, d2 = black_scholes_call(S, K, T, r, q, sigma)

    # Delta: dV/dS
    delta = np.exp(-q * T) * norm.cdf(d1)

    # Gamma: d²V/dS²
    gamma = (np.exp(-q * T) * norm.pdf(d1)) / (S * sigma * np.sqrt(T))

    # Vega: dV/dσ per 1% vol move
    vega = S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T) / 100

    # Rho: dV/dr per 1% rate move
    rho = K * T * np.exp(-r * T) * norm.cdf(d2) / 100

    return {
        "price" : price,
        "delta" : delta,
        "gamma" : gamma,
        "vega"  : vega,
        "rho"   : rho
    }


if __name__ == "__main__":
    from datetime import date

    S     = 6939.03     # ← real S0 now!
    K     = 6935
    T     = (date(2026, 6, 30) - date(2026, 1, 30)).days / 365
    r     = 0.03
    q     = 0.02
    sigma = 0.1147

    price, d1, d2 = black_scholes_call(S, K, T, r, q, sigma)
    greeks = compute_greeks(S, K, T, r, q, sigma)

    print(f"S     = {S}")
    print(f"T     = {T:.4f} years")
    print(f"d1    = {d1:.6f}")
    print(f"d2    = {d2:.6f}")
    print(f"Price = ${price:.4f}")
    print(f"Portfolio Value = ${price * 500:,.2f}")
    print(f"\nGreeks:")
    for key, val in greeks.items():
        print(f"  {key:6s} = {val:.6f}")
    print(f"\nDollar Greeks (scaled by position):")
    print(f"  Dollar Delta = ${greeks['delta'] * S * 500:,.2f}")
    print(f"  Dollar Gamma = ${greeks['gamma'] * S**2 * 500:,.2f}")