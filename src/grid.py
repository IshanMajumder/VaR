import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from bs_model import black_scholes_call


# ============================================================
# GRID DEFINITIONS — EXACTLY AS IN ASSIGNMENT (Page 19)
# ============================================================

# Spot shifts (rows): 9 values INCLUDING ±2%
# Relative changes
SPOT_SHIFTS = np.array([
    0.10, 0.05, 0.02, 0.01,
    0.0,
   -0.01, -0.02, -0.05, -0.10
])

# Vol shifts (columns): 7 values (NO ±2%)
# Absolute changes
VOL_SHIFTS = np.array([
    0.10, 0.05, 0.01,
    0.0,
   -0.01, -0.05, -0.10
])


# ============================================================
# BUILD GRID OF P&L VALUES
# ============================================================

def build_grid(S0, K, T, r, q, sigma, position=500):
    """
    Build spot-vol grid of option P&Ls.

    Grid(ds, dv) = V(S0*(1+ds), sigma+dv) - V(S0, sigma)

    Spot shift  : relative change
    Vol shift   : absolute change
    Position    : 500 units (per assignment)
    """

    base_price, _, _ = black_scholes_call(S0, K, T, r, q, sigma)

    grid = np.zeros((len(SPOT_SHIFTS), len(VOL_SHIFTS)))

    for i, ds in enumerate(SPOT_SHIFTS):
        for j, dv in enumerate(VOL_SHIFTS):

            # Relative shock to spot
            S_shocked = S0 * (1 + ds)

            # Absolute shock to volatility
            sigma_shocked = sigma + dv

            shocked_price, _, _ = black_scholes_call(
                S_shocked, K, T, r, q, sigma_shocked
            )

            # P&L scaled by position
            grid[i, j] = (shocked_price - base_price) * position

    return grid, SPOT_SHIFTS, VOL_SHIFTS


# ============================================================
# GRID-BASED P&L VIA INTERPOLATION
# ============================================================

def get_grid_pnl(S0, K, T, r, q, sigma, returns, position=500):
    """
    Compute grid-based P&L for each historical scenario.

    Spot shift = historical return r_t
    Vol shift  = 0 (per assignment)
    """

    grid, spot_shifts, vol_shifts = build_grid(
        S0, K, T, r, q, sigma, position
    )

    # Interpolator requires sorted axes
    sort_s = np.argsort(spot_shifts)
    sort_v = np.argsort(vol_shifts)

    sorted_spot = spot_shifts[sort_s]
    sorted_vol  = vol_shifts[sort_v]
    sorted_grid = grid[np.ix_(sort_s, sort_v)]

    interpolator = RegularGridInterpolator(
        (sorted_spot, sorted_vol),
        sorted_grid,
        method='linear',
        bounds_error=False,
        fill_value=None
    )

    pnl_vector = []

    for r_t in returns:
        pnl = float(interpolator([[float(r_t), 0.0]])[0])
        pnl_vector.append(pnl)

    return pd.Series(pnl_vector, index=returns.index)


# ============================================================
# TEST BLOCK
# ============================================================

if __name__ == "__main__":
    from datetime import date

    S0    = 6939.03
    K     = 6935
    T     = (date(2026, 6, 30) - date(2026, 1, 30)).days / 365
    r     = 0.03
    q     = 0.02
    sigma = 0.1147

    grid, spot_shifts, vol_shifts = build_grid(S0, K, T, r, q, sigma)

    grid_df = pd.DataFrame(
        grid,
        index   = [f"Spot {s*100:.0f}%" for s in spot_shifts],
        columns = [f"Vol {v*100:.0f}%"  for v in vol_shifts]
    )

    print("\nAssignment Spot-Vol Grid (P&L, 500 units):")
    print(grid_df.round(2))