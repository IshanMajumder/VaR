import numpy as np
from scipy.stats import norm


def black_scholes_call(S, K, T, r, q, sigma):
    """
    Price a European Call Option using Black-Scholes formula

    Parameters
    ----------
    S     : float : Current spot price (e.g. S&P 500 level)
    K     : float : Strike price (6935)
    T     : float : Time to expiry in years (151/365 = 0.4137)
    r     : float : Risk-free rate (0.03)
    q     : float : Dividend yield (0.02)
    sigma : float : Volatility (0.1147)

    Returns
    -------
    price : float : Option price
    d1    : float : d1 term (used for Greeks)
    d2    : float : d2 term (used for Greeks)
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
    # How much option price changes per $1 move in spot
    delta = np.exp(-q * T) * norm.cdf(d1)

    # Gamma: d²V/dS²
    # How much DELTA changes per $1 move in spot
    # norm.pdf = height of bell curve at d1
    gamma = (np.exp(-q * T) * norm.pdf(d1)) / (S * sigma * np.sqrt(T))

    # Vega: dV/dσ
    # How much option price changes per 1% move in volatility
    # Divided by 100 to express per 1% vol move
    vega = S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T) / 100

    # Rho: dV/dr
    # How much option price changes per 1% move in interest rate
    # Divided by 100 to express per 1% rate move
    rho = K * T * np.exp(-r * T) * norm.cdf(d2) / 100

    return {
        "price" : price,
        "delta" : delta,
        "gamma" : gamma,
        "vega"  : vega,
        "rho"   : rho
    }