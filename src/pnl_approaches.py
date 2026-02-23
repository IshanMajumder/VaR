import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from bs_model import black_scholes_call, compute_greeks
from grid import build_grid, SPOT_SHIFTS, VOL_SHIFTS


def sensitivity_pnl(S0, greeks, returns, position=500):
    """
    Approach 1: Sensitivity-Based P&L (Taylor Expansion)

    P&L = dollar_delta x r_t  +  0.5 x dollar_gamma x r_t²

    Where:
        dollar_delta = delta x S0 x position
        dollar_gamma = gamma x S0² x position

    Parameters
    ----------
    S0       : float     : Spot price on pricing date
    greeks   : dict      : Greeks from compute_greeks()
    returns  : pd.Series : Historical returns
    position : int       : Number of units (500)

    Returns
    -------
    pnl : pd.Series : P&L for each scenario
    """
    # Convert greeks to dollar terms
    dollar_delta = greeks['delta'] * S0 * position
    dollar_gamma = greeks['gamma'] * S0**2 * position

    print(f"  Dollar Delta = ${dollar_delta:,.2f}")
    print(f"  Dollar Gamma = ${dollar_gamma:,.2f}")

    # Taylor expansion: first order + second order
    pnl = dollar_delta * returns + 0.5 * dollar_gamma * returns**2

    return pnl


def full_reval_pnl(S0, K, T, r, q, sigma, returns, position=500):
    """
    Approach 2: Full Revaluation P&L

    Re-price the option under each historical scenario:
    P&L_t = BS(S0*(1+r_t), K, T, r, q, sigma) - BS(S0,...)

    Only spot is shocked (as per assignment instructions)
    Vol, rates, dividends remain unchanged

    Parameters
    ----------
    S0       : float     : Spot price on pricing date
    K        : float     : Strike price
    T        : float     : Time to expiry in years
    r        : float     : Risk-free rate
    q        : float     : Dividend yield
    sigma    : float     : Volatility
    returns  : pd.Series : Historical returns
    position : int       : Number of units (500)

    Returns
    -------
    pnl : pd.Series : P&L for each scenario
    """
    # Base price with no shocks
    base_price, _, _ = black_scholes_call(S0, K, T, r, q, sigma)
    print(f"  Base price = ${base_price:.4f}")

    pnl_vector = []
    for r_t in returns:
        # Apply relative shock to spot
        S_shocked = S0 * (1 + float(r_t))

        # Reprice with shocked spot only
        shocked_price, _, _ = black_scholes_call(
            S_shocked, K, T, r, q, sigma
        )

        # P&L = change in price x position
        pnl = (shocked_price - base_price) * position
        pnl_vector.append(pnl)

    return pd.Series(pnl_vector, index=returns.index)


def grid_based_pnl(S0, K, T, r, q, sigma, returns, position=500):
    """
    Approach 3: Grid-Based P&L

    Interpolate pre-computed grid for each historical scenario:
        - Spot shift = r_t (historical return)
        - Vol shift  = 0.0 (vol not shocked per assignment)

    Parameters
    ----------
    S0       : float     : Spot price on pricing date
    K        : float     : Strike price
    T        : float     : Time to expiry in years
    r        : float     : Risk-free rate
    q        : float     : Dividend yield
    sigma    : float     : Volatility
    returns  : pd.Series : Historical returns
    position : int       : Number of units (500)

    Returns
    -------
    pnl : pd.Series : P&L for each scenario
    """
    # Build the grid
    grid, spot_shifts, vol_shifts = build_grid(
        S0, K, T, r, q, sigma, position
    )

    # Sort for interpolator (requires strictly increasing values)
    sort_s = np.argsort(spot_shifts)
    sort_v = np.argsort(vol_shifts)

    sorted_spot = spot_shifts[sort_s]
    sorted_vol  = vol_shifts[sort_v]
    sorted_grid = grid[np.ix_(sort_s, sort_v)]

    # Build interpolator
    interpolator = RegularGridInterpolator(
        (sorted_spot, sorted_vol),
        sorted_grid,
        method='linear',
        bounds_error=False,
        fill_value=None
    )

    # Interpolate for each historical scenario
    pnl_vector = []
    for r_t in returns:
        # Vol not shocked → vol_shift = 0.0
        pnl = float(interpolator([[float(r_t), 0.0]])[0])
        pnl_vector.append(pnl)

    return pd.Series(pnl_vector, index=returns.index)


if __name__ == "__main__":
    from datetime import date
    from data import get_spot_price, get_historical_returns

    # Parameters
    K     = 6935
    T     = (date(2026, 6, 30) - date(2026, 1, 30)).days / 365
    r     = 0.03
    q     = 0.02
    sigma = 0.1147

    # Fetch real data
    print("Fetching data...")
    S0 = get_spot_price()
    prices, returns = get_historical_returns()
    print(f"S0 = {S0:.2f}")
    print(f"Scenarios = {len(returns)}")

    # Compute greeks
    greeks = compute_greeks(S0, K, T, r, q, sigma)

    # Approach 1: Sensitivity Based
    print("\n--- Sensitivity Based P&L ---")
    pnl_s = sensitivity_pnl(S0, greeks, returns)
    print(f"  Mean P&L : ${float(pnl_s.mean()):,.2f}")
    print(f"  Std P&L  : ${float(pnl_s.std()):,.2f}")
    print(f"  Min P&L  : ${float(pnl_s.min()):,.2f}")
    print(f"  Max P&L  : ${float(pnl_s.max()):,.2f}")

    # Approach 2: Full Revaluation
    print("\n--- Full Revaluation P&L ---")
    pnl_f = full_reval_pnl(S0, K, T, r, q, sigma, returns)
    print(f"  Mean P&L : ${float(pnl_f.mean()):,.2f}")
    print(f"  Std P&L  : ${float(pnl_f.std()):,.2f}")
    print(f"  Min P&L  : ${float(pnl_f.min()):,.2f}")
    print(f"  Max P&L  : ${float(pnl_f.max()):,.2f}")

    # Approach 3: Grid Based
    print("\n--- Grid Based P&L ---")
    pnl_g = grid_based_pnl(S0, K, T, r, q, sigma, returns)
    print(f"  Mean P&L : ${float(pnl_g.mean()):,.2f}")
    print(f"  Std P&L  : ${float(pnl_g.std()):,.2f}")
    print(f"  Min P&L  : ${float(pnl_g.min()):,.2f}")
    print(f"  Max P&L  : ${float(pnl_g.max()):,.2f}")

    # Compare all three approaches
    print("\n--- Comparison (First 10 Scenarios) ---")
    comparison = pd.DataFrame({
        'Sensitivity' : pnl_s,
        'Full Reval'  : pnl_f,
        'Grid Based'  : pnl_g
    })
    print(comparison.head(10).round(2))

    # Difference between approaches
    print("\n--- Differences ---")
    print(f"  Sens vs Full Reval (mean abs diff) : "
          f"${float((pnl_s - pnl_f).abs().mean()):,.2f}")
    print(f"  Grid vs Full Reval (mean abs diff) : "
          f"${float((pnl_g - pnl_f).abs().mean()):,.2f}")
    