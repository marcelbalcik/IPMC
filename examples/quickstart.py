"""Minimal programmatic use of the IPMC engine.

    python examples/quickstart.py
"""

from ipmc import Config, run_simulation


def main() -> None:
    cfg = Config()  # default MPD-TMC chemistry

    # A couple of quick parameter tweaks, just to show the API:
    cfg.transport.partition_mpd = 0.6
    cfg.run.seed = 1

    result = run_simulation(cfg, progress=True)

    final = result.final()
    print("\n--- final state ---")
    print(f"amine conversion   : {final['amine_conversion']:.3f}")
    print(f"crosslink density  : {final['crosslink_density']:.3f}")
    print(f"film thickness     : {final['film_thickness_nm']:.1f} nm")
    print(f"gel fraction       : {final['largest_cluster_fraction']:.3f}")
    print(f"Mn / Mw            : {final['Mn']:.0f} / {final['Mw']:.0f} g/mol")
    print(f"dispersity (Mw/Mn) : {final['dispersity']:.2f}")

    # Save outputs (npz + csv) for later analysis.
    result.save_npz("quickstart_result.npz")
    result.save_timeseries_csv("quickstart_timeseries.csv")
    print("\nsaved quickstart_result.npz and quickstart_timeseries.csv")


if __name__ == "__main__":
    main()
