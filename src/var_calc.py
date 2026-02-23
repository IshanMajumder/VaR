import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import date
from data import get_spot_price, get_historical_returns
from bs_model import black_scholes_call, compute_greeks
from pnl_approaches import sensitivity_pnl, full_reval_pnl, grid_based_pnl


def calculate_var(pnl_vector, confidence=0.95):
    """
    Calculate Value at Risk (VaR)

    VaR = negative of the (1-confidence) percentile
    At 95% confidence → 5th percentile of losses

    Parameters
    ----------
    pnl_vector : pd.Series : P&L for each scenario
    confidence : float     : Confidence level (default 0.95)

    Returns
    -------
    var : float : VaR value (positive number = loss)
    """
    return -np.percentile(pnl_vector, (1 - confidence) * 100)


def var_summary(pnl_s, pnl_f, pnl_g):
    """
    Print VaR comparison across all three approaches

    Parameters
    ----------
    pnl_s : pd.Series : Sensitivity based P&L
    pnl_f : pd.Series : Full revaluation P&L
    pnl_g : pd.Series : Grid based P&L

    Returns
    -------
    var_s, var_f, var_g : float : VaR values
    """
    var_s = calculate_var(pnl_s)
    var_f = calculate_var(pnl_f)
    var_g = calculate_var(pnl_g)

    print("=" * 50)
    print("  VaR Results (95% Confidence, 1-day)")
    print("=" * 50)
    print(f"  Sensitivity-Based VaR : ${var_s:,.2f}")
    print(f"  Grid-Based VaR        : ${var_g:,.2f}")
    print(f"  Full Revaluation VaR  : ${var_f:,.2f}")
    print("=" * 50)
    print(f"\n  Full Reval is benchmark (most accurate)")
    print(f"  Sens vs Full Reval    : ${abs(var_s - var_f):,.2f}")
    print(f"  Grid vs Full Reval    : ${abs(var_g - var_f):,.2f}")

    return var_s, var_f, var_g


def plot_pnl_distributions(pnl_s, pnl_f, pnl_g,
                           var_s, var_f, var_g):
    """
    Plot P&L distributions for all three approaches

    Parameters
    ----------
    pnl_s, pnl_f, pnl_g : pd.Series : P&L vectors
    var_s, var_f, var_g : float      : VaR values
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(
        "P&L Distribution and VaR — Three Approaches",
        fontsize=14,
        fontweight='bold'
    )

    approaches = [
        (pnl_s, var_s, "Sensitivity-Based", "steelblue"),
        (pnl_g, var_g, "Grid-Based",        "darkorange"),
        (pnl_f, var_f, "Full Revaluation",  "green"),
    ]

    for ax, (pnl, var, title, color) in zip(axes, approaches):
        ax.hist(
            pnl,
            bins=50,
            color=color,
            alpha=0.7,
            edgecolor='black',
            linewidth=0.5
        )
        ax.axvline(
            -var,
            color='red',
            linestyle='--',
            linewidth=2,
            label=f'95% VaR = ${var:,.0f}'
        )
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel("P&L ($)", fontsize=10)
        ax.set_ylabel("Frequency", fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("var_distributions.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("\nChart saved as var_distributions.png")


def plot_pnl_over_time(pnl_s, pnl_f, pnl_g):
    """
    Plot P&L over time for all three approaches

    Parameters
    ----------
    pnl_s, pnl_f, pnl_g : pd.Series : P&L vectors
    """
    fig, ax = plt.subplots(figsize=(14, 6))

    ax.plot(pnl_f.index, pnl_f,
            label='Full Reval',   color='green',
            linewidth=1.5, alpha=0.9)
    ax.plot(pnl_s.index, pnl_s,
            label='Sensitivity',  color='steelblue',
            linewidth=1,   alpha=0.7, linestyle='--')
    ax.plot(pnl_g.index, pnl_g,
            label='Grid Based',   color='darkorange',
            linewidth=1,   alpha=0.7, linestyle=':')

    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_title(
        "Daily P&L Over Time — Three Approaches",
        fontsize=13,
        fontweight='bold'
    )
    ax.set_xlabel("Date", fontsize=10)
    ax.set_ylabel("P&L ($)", fontsize=10)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("var_pnl_over_time.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("Chart saved as var_pnl_over_time.png")


if __name__ == "__main__":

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
    print(f"S0        = {S0:.2f}")
    print(f"T         = {T:.4f} years")
    print(f"Scenarios = {len(returns)}")

    # Compute greeks
    print("\nComputing Greeks...")
    greeks = compute_greeks(S0, K, T, r, q, sigma)
    print(f"  Price = ${greeks['price']:.4f}")
    print(f"  Delta = {greeks['delta']:.6f}")
    print(f"  Gamma = {greeks['gamma']:.6f}")
    print(f"  Vega  = {greeks['vega']:.6f}")
    print(f"  Rho   = {greeks['rho']:.6f}")

    # Calculate P&L vectors
    print("\nCalculating P&L vectors...")

    print("\n  Sensitivity Based:")
    pnl_s = sensitivity_pnl(S0, greeks, returns)

    print("\n  Full Revaluation:")
    pnl_f = full_reval_pnl(S0, K, T, r, q, sigma, returns)

    print("\n  Grid Based:")
    pnl_g = grid_based_pnl(S0, K, T, r, q, sigma, returns)

    # Calculate and print VaR
    print("\nCalculating VaR...")
    var_s, var_f, var_g = var_summary(pnl_s, pnl_f, pnl_g)

    # Plot distributions
    print("\nPlotting distributions...")
    plot_pnl_distributions(pnl_s, pnl_f, pnl_g,
                           var_s, var_f, var_g)

    # Plot P&L over time
    plot_pnl_over_time(pnl_s, pnl_f, pnl_g)

    # Final summary table
    print("\n--- Final Summary ---")
    summary = pd.DataFrame({
        'Approach'  : ['Sensitivity', 'Grid Based', 'Full Reval'],
        'Mean P&L'  : [float(pnl_s.mean()),
                       float(pnl_g.mean()),
                       float(pnl_f.mean())],
        'Std P&L'   : [float(pnl_s.std()),
                       float(pnl_g.std()),
                       float(pnl_f.std())],
        'Min P&L'   : [float(pnl_s.min()),
                       float(pnl_g.min()),
                       float(pnl_f.min())],
        'Max P&L'   : [float(pnl_s.max()),
                       float(pnl_g.max()),
                       float(pnl_f.max())],
        '95% VaR'   : [var_s, var_g, var_f]
    })
    print(summary.round(2).to_string(index=False))