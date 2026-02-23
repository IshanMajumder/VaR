import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from bs_model import black_scholes_call, compute_greeks


# Grid dimensions from the assignment
# Spot shifts (rows) - 7 values, no ±2%
SPOT_SHIFTS = np.array([0.10,  0.05,  0.01,
                        0.0,  -0.01, -0.05, -0.10])

# Vol shifts (columns) - 9 values, has ±2%
VOL_SHIFTS  = np.array([0.10,  0.05,  0.02,  0.01,
                        0.0,  -0.01, -0.02, -0.05, -0.10])


def build_grid(S0, K, T, r, q, sigma, position=500):
    """
    Build spot-vol grid of P&Ls

    For each combination of spot shift and vol shift:
        Grid(ds, dv) = BS(S0*(1+ds), K, T, r, q, sigma+dv) - BS(S0,...)

    Parameters
    ----------
    S0       : float : Spot price on pricing date
    K        : float : Strike price
    T        : float : Time to expiry in years
    r        : float : Risk-free rate
    q        : float : Dividend yield
    sigma    : float : Volatility
    position : int   : Number of units (500)

    Returns
    -------
    grid        : 2D numpy array of P&Ls
    spot_shifts : array of spot shift values
    vol_shifts  : array of vol shift values
    """
    # Base price with no shocks
    base_price, _, _ = black_scholes_call(S0, K, T, r, q, sigma)

    # Initialize empty grid
    grid = np.zeros((len(SPOT_SHIFTS), len(VOL_SHIFTS)))

    # Fill each grid point
    for i, ds in enumerate(SPOT_SHIFTS):
        for j, dv in enumerate(VOL_SHIFTS):

            # Apply relative shock to spot
            S_shocked = S0 * (1 + ds)

            # Apply absolute shock to vol
            vol_shocked = sigma + dv

            # Reprice with shocked inputs
            shocked_price, _, _ = black_scholes_call(
                S_shocked, K, T, r, q, vol_shocked
            )

            # P&L = change in price x position
            grid[i, j] = (shocked_price - base_price) * position

    return grid, SPOT_SHIFTS, VOL_SHIFTS


def build_stripped_grid(S0, K, T, r, q, sigma, position=500):
    """
    Stripped Grid = Grid(x,y) - x*DollarDelta - y*DollarVega

    Removes linear delta and vega components
    so only higher order risks remain (gamma, vanna, volga)

    Parameters
    ----------
    Same as build_grid

    Returns
    -------
    stripped    : 2D numpy array of stripped P&Ls
    spot_shifts : array of spot shift values
    vol_shifts  : array of vol shift values
    """
    # Get the raw grid first
    grid, spot_shifts, vol_shifts = build_grid(
        S0, K, T, r, q, sigma, position
    )

    # Get indices for zero shifts
    s0_idx = np.where(spot_shifts == 0.0)[0][0]
    v0_idx = np.where(vol_shifts  == 0.0)[0][0]

    # Calculate delta from grid (central difference)
    # Delta = (Grid(+1%, 0) - Grid(-1%, 0)) / (0.01 - (-0.01))
    delta_grid = (grid[SPOT_SHIFTS == 0.01][0][v0_idx] -
                  grid[SPOT_SHIFTS == -0.01][0][v0_idx]) / 0.02

    # Calculate vega from grid (forward difference)
    # Vega = (Grid(0, +1%) - Grid(0, 0)) / 0.01
    vega_grid  = (grid[s0_idx][VOL_SHIFTS == 0.01][0] -
                  grid[s0_idx][v0_idx]) / 0.01

    # Strip delta and vega from each grid point
    stripped = np.zeros_like(grid)
    for i, ds in enumerate(spot_shifts):
        for j, dv in enumerate(vol_shifts):
            stripped[i, j] = (grid[i, j]
                              - ds * delta_grid
                              - dv * vega_grid)

    return stripped, spot_shifts, vol_shifts


def get_grid_pnl(S0, K, T, r, q, sigma, returns, position=500):
    """
    Interpolate grid to get P&L for each historical scenario

    For each return r_t:
        - Spot shift = r_t
        - Vol shift  = 0 (vol not shocked per assignment)
        - Interpolate grid at (r_t, 0)

    Parameters
    ----------
    returns : pd.Series : Historical returns

    Returns
    -------
    pnl : pd.Series : P&L for each scenario
    """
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
        pnl = float(interpolator([[float(r_t), 0.0]]))
        pnl_vector.append(pnl)

    return pd.Series(pnl_vector, index=returns.index)


if __name__ == "__main__":
    from datetime import date

    # Parameters
    S0    = 6939.03
    K     = 6935
    T     = (date(2026, 6, 30) - date(2026, 1, 30)).days / 365
    r     = 0.03
    q     = 0.02
    sigma = 0.1147

    # Test 1: Build grid
    print("Building grid...")
    grid, spot_shifts, vol_shifts = build_grid(S0, K, T, r, q, sigma)

    # Display grid as DataFrame
    grid_df = pd.DataFrame(
        grid,
        index   = [f"Spot {s*100:.0f}%" for s in spot_shifts],
        columns = [f"Vol {v*100:.0f}%"  for v in vol_shifts]
    )
    print("\nGrid P&L (500 units):")
    print(grid_df.round(2))

    # Test 2: Build stripped grid
    print("\nBuilding stripped grid...")
    stripped, _, _ = build_stripped_grid(S0, K, T, r, q, sigma)

    stripped_df = pd.DataFrame(
        stripped,
        index   = [f"Spot {s*100:.0f}%" for s in spot_shifts],
        columns = [f"Vol {v*100:.0f}%"  for v in vol_shifts]
    )
    print("\nStripped Grid P&L:")
    print(stripped_df.round(2))