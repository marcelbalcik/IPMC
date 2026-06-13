"""Plotting helpers (require the optional ``matplotlib`` dependency).

All functions accept a :class:`ipmc.recorder.Result` and save a figure to
``path`` using a non-interactive backend, so they work headless.
"""

from __future__ import annotations

import numpy as np

from .recorder import Result


def _mpl():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Plotting requires matplotlib. Install with: pip install 'ipmc[viz]'"
        ) from exc
    return plt


def plot_growth(result: Result, path: str) -> None:
    """Conversion, film thickness, crosslink density and Mw vs time."""
    plt = _mpl()
    t = result.time
    s = result.series
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))

    ax[0, 0].plot(t, s["amine_conversion"], label="amine")
    ax[0, 0].plot(t, s["acyl_conversion"], label="acyl (total)")
    ax[0, 0].plot(t, s["amide_fraction"], "--", label="acyl->amide")
    ax[0, 0].plot(t, s["hydrolysis_fraction"], ":", label="acyl->COOH")
    ax[0, 0].set(xlabel="time (s)", ylabel="conversion", title="Conversion")
    ax[0, 0].legend(fontsize=8)

    ax[0, 1].plot(t, s["film_thickness_nm"], color="C3")
    ax[0, 1].set(xlabel="time (s)", ylabel="thickness (nm)",
                 title="Self-limiting film growth")

    ax[1, 0].plot(t, s["crosslink_density"], color="C2", label="crosslink density")
    ax[1, 0].plot(t, s["largest_cluster_fraction"], color="C4",
                  label="gel fraction")
    ax[1, 0].set(xlabel="time (s)", ylabel="fraction",
                 title="Crosslinking & gelation")
    ax[1, 0].legend(fontsize=8)

    ax[1, 1].plot(t, s["Mn"], label="Mn")
    ax[1, 1].plot(t, s["Mw"], label="Mw")
    ax[1, 1].set(xlabel="time (s)", ylabel="molar mass (g/mol)",
                 title="Average molar mass (sol+gel)")
    ax[1, 1].legend(fontsize=8)

    for a in ax.flat:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_profiles(result: Result, path: str) -> None:
    """Final spatial profiles of film density and crosslink count."""
    plt = _mpl()
    x = result.layer_centers_nm
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, result.density_profile, label="bonded monomers", color="C0")
    ax.plot(x, result.crosslink_profile, label="full crosslinks", color="C2")
    ax.axvline(result.interface_nm, ls="--", color="k", alpha=0.6,
               label="interface")
    ax.set(xlabel="depth (nm)", ylabel="count per layer",
           title="Final film structure across the interface")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_mwd(result: Result, path: str) -> None:
    """Histogram of the final molecular-weight distribution."""
    plt = _mpl()
    masses = result.mwd_masses
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if masses.size > 0:
        positive = masses[masses > 0]
        bins = np.geomspace(positive.min(), positive.max() + 1, 40) \
            if positive.size > 1 and positive.max() > positive.min() else 40
        ax.hist(positive, bins=bins, color="C5", edgecolor="k", alpha=0.8)
        ax.set_xscale("log")
    ax.set(xlabel="molar mass (g/mol)", ylabel="number of molecules",
           title="Molecular-weight distribution")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_all(result: Result, prefix: str) -> list[str]:
    paths = [f"{prefix}_growth.png", f"{prefix}_profiles.png", f"{prefix}_mwd.png"]
    plot_growth(result, paths[0])
    plot_profiles(result, paths[1])
    plot_mwd(result, paths[2])
    return paths
