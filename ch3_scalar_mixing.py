
"""
Chapter 3 — Scalar Mixing Companion Module
==========================================

This module accompanies the "Scalar Mixing" chapter and its notebooks.
It provides:
  • Data loaders for the three companion CSV datasets (shear, buoyancy-stable, buoyancy-unstable)
  • Minimal mixing-length closures for momentum (ν_t) and scalars (κ_t) with gradient–diffusion
  • Helpers to compute scalar flux q_y and scalar-variance production P_θ from profiles
  • Simple plotting utilities for quick diagnostics
  • A demo() that will run even without datasets by generating a synthetic profile

Datasets (filenames expected in the working directory by default)
-----------------------------------------------------------------
- Chapter3Companion_ScalarMixing_Shear.csv
  columns: y, S_1_per_s, lm_m, nu_t_m2_per_s, Pr_t, kappa_t_m2_per_s, dTdy_K_per_m, P_theta_K2_per_s, q_y_K_m_per_s
- Chapter3Companion_ScalarMixing_Buoyancy_Stable.csv
  columns: y, lm_m, nu_t_m2_per_s, Pr_t, kappa_t_m2_per_s, N2_1_per_s2, P_b_m2_per_s3, dTdy_K_per_m, P_theta_K2_per_s, q_y_K_m_per_s, stability
- Chapter3Companion_ScalarMixing_Buoyancy_Unstable.csv
  (same columns as stable; stability flag should indicate "unstable")

Typical usage
-------------
>>> import ch3_scalar_mixing as ch3
>>> df = ch3.load_shear()          # or specify path
>>> ch3.quick_plot_shear(df)
>>> # Or build from a mixing-length + mean gradients:
>>> out = ch3.shear_mixing_from_profile(y=df['y'], lm=df['lm_m'],
...                                     dUdy=df['S_1_per_s'], Pr_t=df['Pr_t'],
...                                     dTdy=df['dTdy_K_per_m'])
>>> out.head()

Author: Chapter 3 Teaching Team
License: MIT (for teaching/demo)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple, Union

import numpy as np
import pandas as pd

# Matplotlib is optional; plotting functions will check availability.
try:
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except Exception:
    _HAS_MPL = False

# ------------------------------
# File names and expected schema
# ------------------------------

SHEAR_FILE = "Chapter3Companion_ScalarMixing_Shear.csv"
BUOY_STABLE_FILE = "Chapter3Companion_ScalarMixing_Buoyancy_Stable.csv"
BUOY_UNSTABLE_FILE = "Chapter3Companion_ScalarMixing_Buoyancy_Unstable.csv"

SHEAR_COLUMNS = [
    "y", "S_1_per_s", "lm_m", "nu_t_m2_per_s", "Pr_t", "kappa_t_m2_per_s",
    "dTdy_K_per_m", "P_theta_K2_per_s", "q_y_K_m_per_s"
]

BUOY_COLUMNS = [
    "y", "lm_m", "nu_t_m2_per_s", "Pr_t", "kappa_t_m2_per_s",
    "N2_1_per_s2", "P_b_m2_per_s3", "dTdy_K_per_m",
    "P_theta_K2_per_s", "q_y_K_m_per_s", "stability"
]


# ------------------------------
# Utilities
# ------------------------------

def _validate_columns(df: pd.DataFrame, required: Iterable[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"{name}: missing required columns: {missing}. "
            f"Found: {list(df.columns)}"
        )


def _as_path(p: Optional[Union[str, Path]]) -> Optional[Path]:
    if p is None:
        return None
    return Path(p)


# ------------------------------
# Data loaders
# ------------------------------

def load_shear(path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """
    Load shear-driven scalar mixing dataset.
    If 'path' is None, looks for SHEAR_FILE in the current directory.
    """
    src = _as_path(path) or Path.cwd() / SHEAR_FILE
    if not src.exists():
        raise FileNotFoundError(f"Shear dataset not found at: {src}")
    df = pd.read_csv(src)
    _validate_columns(df, SHEAR_COLUMNS, "Shear dataset")
    return df


def load_buoyancy_stable(path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """
    Load buoyancy (stable) dataset.
    """
    src = _as_path(path) or Path.cwd() / BUOY_STABLE_FILE
    if not src.exists():
        raise FileNotFoundError(f"Stable buoyancy dataset not found at: {src}")
    df = pd.read_csv(src)
    _validate_columns(df, BUOY_COLUMNS, "Buoyancy (stable) dataset")
    return df


def load_buoyancy_unstable(path: Optional[Union[str, Path]] = None) -> pd.DataFrame:
    """
    Load buoyancy (unstable) dataset.
    """
    src = _as_path(path) or Path.cwd() / BUOY_UNSTABLE_FILE
    if not src.exists():
        raise FileNotFoundError(f"Unstable buoyancy dataset not found at: {src}")
    df = pd.read_csv(src)
    _validate_columns(df, BUOY_COLUMNS, "Buoyancy (unstable) dataset")
    return df


# ------------------------------
# Closures & profile builders
# ------------------------------

def eddy_viscosity_from_mixing_length(lm: np.ndarray, dUdy: np.ndarray) -> np.ndarray:
    """
    ν_t = l_m^2 * |dU/dy|
    Units: [m^2/s] if l_m [m] and dU/dy [1/s].
    """
    lm = np.asarray(lm, dtype=float)
    dUdy = np.asarray(dUdy, dtype=float)
    return (lm ** 2) * np.abs(dUdy)


def eddy_diffusivity_from_Pr_t(nu_t: np.ndarray, Pr_t: Union[float, np.ndarray]) -> np.ndarray:
    """
    κ_t = ν_t / Pr_t; Pr_t can be scalar or array (commonly ~0.85–0.9 in shear flows).
    """
    nu_t = np.asarray(nu_t, dtype=float)
    Pr_t = np.asarray(Pr_t, dtype=float)
    return nu_t / Pr_t


def scalar_flux_from_gradient(kappa_t: np.ndarray, dTdy: np.ndarray) -> np.ndarray:
    """
    q_y = - κ_t * dT/dy
    Units: [K·m/s] if κ_t [m^2/s] and dT/dy [K/m].
    """
    return -np.asarray(kappa_t, dtype=float) * np.asarray(dTdy, dtype=float)


def scalar_variance_production(kappa_t: np.ndarray, dTdy: np.ndarray) -> np.ndarray:
    """
    P_θ = 2 κ_t (dT/dy)^2   (common modeling form stemming from gradient–diffusion assumption).
    Result units: [K^2/s].
    """
    kappa_t = np.asarray(kappa_t, dtype=float)
    dTdy = np.asarray(dTdy, dtype=float)
    return 2.0 * kappa_t * (dTdy ** 2)


def shear_mixing_from_profile(
    y: Iterable[float],
    lm: Iterable[float],
    dUdy: Iterable[float],
    Pr_t: Union[float, Iterable[float]],
    dTdy: Iterable[float]
) -> pd.DataFrame:
    """
    Build a shear-mixing profile from mixing length and mean gradients.

    Inputs
    ------
    y      : vertical coordinate [m] or [non-dim 0..1]
    lm     : mixing length l_m [m]
    dUdy   : mean shear dU/dy [1/s]
    Pr_t   : turbulent Prandtl (-); scalar or array
    dTdy   : mean scalar gradient dT/dy [K/m]

    Returns
    -------
    DataFrame with: y, lm_m, S_1_per_s, nu_t_m2_per_s, Pr_t, kappa_t_m2_per_s,
                    dTdy_K_per_m, P_theta_K2_per_s, q_y_K_m_per_s
    """
    y = np.asarray(y, dtype=float)
    lm = np.asarray(lm, dtype=float)
    dUdy = np.asarray(dUdy, dtype=float)
    dTdy = np.asarray(dTdy, dtype=float)
    if np.isscalar(Pr_t):
        Pr_t_arr = np.full_like(y, float(Pr_t))
    else:
        Pr_t_arr = np.asarray(Pr_t, dtype=float)

    nu_t = eddy_viscosity_from_mixing_length(lm, dUdy)
    kappa_t = eddy_diffusivity_from_Pr_t(nu_t, Pr_t_arr)
    qy = scalar_flux_from_gradient(kappa_t, dTdy)
    Ptheta = scalar_variance_production(kappa_t, dTdy)

    return pd.DataFrame({
        "y": y,
        "lm_m": lm,
        "S_1_per_s": dUdy,
        "nu_t_m2_per_s": nu_t,
        "Pr_t": Pr_t_arr,
        "kappa_t_m2_per_s": kappa_t,
        "dTdy_K_per_m": dTdy,
        "P_theta_K2_per_s": Ptheta,
        "q_y_K_m_per_s": qy
    })


def buoyancy_mixing_from_profile(
    y: Iterable[float],
    lm: Iterable[float],
    dUdy: Iterable[float],
    Pr_t: Union[float, Iterable[float]],
    dTdy: Iterable[float],
    N2: Iterable[float]
) -> pd.DataFrame:
    """
    Build a buoyancy-influenced mixing profile.

    Notes
    -----
    - We compute ν_t and κ_t exactly as in shear (mixing length + Pr_t).
    - We pass-through the given N^2 (Brunt–Väisälä frequency squared).
    - We compute Ri_g = N^2 / (dU/dy)^2 (guarding against divide-by-zero).
    - We compute q_y, P_θ as in shear (gradient–diffusion for the scalar).
    - P_b (buoyant TKE production) is dataset-provided; we do not re-derive it here.
    """
    y = np.asarray(y, dtype=float)
    lm = np.asarray(lm, dtype=float)
    dUdy = np.asarray(dUdy, dtype=float)
    dTdy = np.asarray(dTdy, dtype=float)
    N2 = np.asarray(N2, dtype=float)

    if np.isscalar(Pr_t):
        Pr_t_arr = np.full_like(y, float(Pr_t))
    else:
        Pr_t_arr = np.asarray(Pr_t, dtype=float)

    nu_t = eddy_viscosity_from_mixing_length(lm, dUdy)
    kappa_t = eddy_diffusivity_from_Pr_t(nu_t, Pr_t_arr)
    qy = scalar_flux_from_gradient(kappa_t, dTdy)
    Ptheta = scalar_variance_production(kappa_t, dTdy)

    # Gradient Richardson number (avoid division by ~0)
    denom = np.maximum(dUdy**2, 1e-16)
    Ri_g = N2 / denom

    return pd.DataFrame({
        "y": y,
        "lm_m": lm,
        "S_1_per_s": dUdy,
        "nu_t_m2_per_s": nu_t,
        "Pr_t": Pr_t_arr,
        "kappa_t_m2_per_s": kappa_t,
        "dTdy_K_per_m": dTdy,
        "q_y_K_m_per_s": qy,
        "P_theta_K2_per_s": Ptheta,
        "N2_1_per_s2": N2,
        "Ri_g": Ri_g
    })


# ------------------------------
# Quick plotting helpers
# ------------------------------

def _require_mpl():
    if not _HAS_MPL:
        raise RuntimeError("matplotlib is not available in this environment. Install it to use plotting.")

def quick_plot_shear(df: pd.DataFrame) -> None:
    """
    Plot key shear mixing quantities vs y.
    """
    _require_mpl()
    _validate_columns(df, SHEAR_COLUMNS, "Shear dataset")
    fig, axes = [], []
    for col in ["nu_t_m2_per_s", "kappa_t_m2_per_s", "q_y_K_m_per_s", "P_theta_K2_per_s"]:
        plt.figure()
        plt.plot(df["y"], df[col])
        plt.xlabel("y")
        plt.ylabel(col)
        plt.title(f"Shear: {col} vs y")
        plt.grid(True)
        plt.tight_layout()


def quick_plot_buoyancy(df: pd.DataFrame) -> None:
    """
    Plot key buoyancy mixing quantities vs y.
    """
    _require_mpl()
    _validate_columns(df, BUOY_COLUMNS, "Buoyancy dataset")
    for col in ["nu_t_m2_per_s", "kappa_t_m2_per_s", "q_y_K_m_per_s", "P_theta_K2_per_s", "N2_1_per_s2"]:
        plt.figure()
        plt.plot(df["y"], df[col])
        plt.xlabel("y")
        plt.ylabel(col)
        plt.title(f"Buoyancy: {col} vs y")
        plt.grid(True)
        plt.tight_layout()


# ------------------------------
# Demo (works without datasets)
# ------------------------------

def _synthetic_profile(n=101, case="shear"):
    """
    Generate a simple synthetic profile on y∈[0,1] with plausible shapes.
    """
    y = np.linspace(0, 1, n)
    # Mixing length: linear growth with damping near y=0 (just a toy shape)
    lm = 0.1 * y * (1 - np.exp(-y/0.05))
    # Mean shear: stronger near wall, decays aloft
    dUdy = 20.0 * np.exp(-y/0.2)  # [1/s]
    # Scalar gradient: linear with a sign convention
    dTdy = -50.0 * (1 - y)  # [K/m]
    # Pr_t mildly varying around 0.9
    Pr_t = 0.9 + 0.1 * (y - 0.5)

    if case == "shear":
        return shear_mixing_from_profile(y=y, lm=lm, dUdy=dUdy, Pr_t=Pr_t, dTdy=dTdy)
    else:
        # Buoyancy: set N^2 positive (stable) or negative (unstable) by case flag
        sign = +1.0 if case == "stable" else -1.0
        N2 = sign * (0.5 + 0.5 * y)  # [1/s^2]
        return buoyancy_mixing_from_profile(y=y, lm=lm, dUdy=dUdy, Pr_t=Pr_t, dTdy=dTdy, N2=N2)


def demo(show_plots: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Try to load real datasets; if not found, fall back to synthetic ones.
    Returns (shear_df, stable_df, unstable_df).
    """
    # Shear
    try:
        shear_df = load_shear()
    except FileNotFoundError:
        shear_df = _synthetic_profile(case="shear")

    # Stable buoyancy
    try:
        stable_df = load_buoyancy_stable()
    except FileNotFoundError:
        stable_df = _synthetic_profile(case="stable")

    # Unstable buoyancy
    try:
        unstable_df = load_buoyancy_unstable()
    except FileNotFoundError:
        unstable_df = _synthetic_profile(case="unstable")

    if show_plots and _HAS_MPL:
        quick_plot_shear(shear_df)
        # Build a combined-like frame to satisfy plot validator
        def _to_buoy_for_plot(df: pd.DataFrame, stability: str) -> pd.DataFrame:
            out = df.copy()
            out["stability"] = stability
            # Ensure all BUOY_COLUMNS exist
            for c in BUOY_COLUMNS:
                if c not in out.columns:
                    out[c] = np.nan
            return out
        quick_plot_buoyancy(_to_buoy_for_plot(stable_df, "stable"))
        quick_plot_buoyancy(_to_buoy_for_plot(unstable_df, "unstable"))

    return shear_df, stable_df, unstable_df


# ------------------------------
# CLI entry (optional)
# ------------------------------

def _main():
    import argparse
    p = argparse.ArgumentParser(description="Chapter 3 Scalar Mixing — quick demo")
    p.add_argument("--show-plots", action="store_true", help="Display diagnostic plots if matplotlib is available")
    p.add_argument("--root", type=str, default=".", help="Directory containing the CSV datasets")
    args = p.parse_args()

    cwd = Path(args.root)
    if cwd.exists():
        try:
            df = load_shear(cwd / SHEAR_FILE)
            print(f"Loaded shear dataset: {df.shape} from {cwd / SHEAR_FILE}")
        except Exception as e:
            print(f"Shear: {e} — using synthetic")
        try:
            df = load_buoyancy_stable(cwd / BUOY_STABLE_FILE)
            print(f"Loaded stable dataset: {df.shape} from {cwd / BUOY_STABLE_FILE}")
        except Exception as e:
            print(f"Stable: {e} — using synthetic")
        try:
            df = load_buoyancy_unstable(cwd / BUOY_UNSTABLE_FILE)
            print(f"Loaded unstable dataset: {df.shape} from {cwd / BUOY_UNSTABLE_FILE}")
        except Exception as e:
            print(f"Unstable: {e} — using synthetic")

    shear_df, stable_df, unstable_df = demo(show_plots=args.show_plots)
    print("Shear sample:\n", shear_df.head())
    print("Stable sample:\n", stable_df.head())
    print("Unstable sample:\n", unstable_df.head())

if __name__ == "__main__":
    _main()
