"""Command-line interface for IPMC.

Examples
--------
    ipmc demo                              # built-in MPD-TMC example
    ipmc run config.yaml -o runs/a         # run from a YAML config
    ipmc run --model models/mpd_tmc.scheme # run with an mcPolymer-style scheme
    ipmc run config.yaml --plot            # also render figures (needs matplotlib)
    ipmc init my_config.yaml               # write a default YAML config
    ipmc init my_model.scheme --scheme     # write a default reaction scheme
"""

from __future__ import annotations

import argparse
import json
import os

from .config import Config, default_scheme
from .engine import run_simulation
from .modelfile import parse_model_file, to_model_text


def _run(config: Config, outdir: str, plot: bool, progress: bool) -> None:
    os.makedirs(outdir, exist_ok=True)
    print(f"[ipmc] {config.geometry.n_layers} layers, "
          f"interface at layer {config.geometry.n_aqueous_layers}; running...")
    print(f"       amidation k1/k2/k3 = "
          + "/".join(f"{k:g}" for k in config.scheme.k_amidation()))
    result = run_simulation(config, progress=progress)

    result.save_npz(os.path.join(outdir, "result.npz"))
    result.save_timeseries_csv(os.path.join(outdir, "timeseries.csv"))
    config.to_yaml(os.path.join(outdir, "config.yaml"))
    with open(os.path.join(outdir, "scheme.txt"), "w") as fh:
        fh.write(to_model_text(config.scheme))
    with open(os.path.join(outdir, "summary.json"), "w") as fh:
        json.dump(result.final(), fh, indent=2)

    final = result.final()
    print(f"[ipmc] done: {result.n_events:,} events, t={result.time[-1]:.4g}s")
    print(f"       amine conversion : {final['amine_conversion']:.3f}")
    print(f"       acyl conversion  : {final['acyl_conversion']:.3f} "
          f"(amide {final['amide_fraction']:.3f}, "
          f"COOH {final['hydrolysis_fraction']:.3f})")
    print(f"       crosslink density: {final['crosslink_density']:.3f}")
    print(f"       film thickness   : {final['film_thickness_nm']:.2f} nm")
    print(f"       gel fraction     : {final['largest_cluster_fraction']:.3f}")
    print(f"       Mn / Mw / D      : {final['Mn']:.0f} / {final['Mw']:.0f} / "
          f"{final['dispersity']:.2f}")

    if plot:
        from . import viz

        paths = viz.plot_all(result, os.path.join(outdir, "plot"))
        print("[ipmc] figures: " + ", ".join(paths))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ipmc", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="run a simulation")
    p_run.add_argument("config", nargs="?", help="path to a YAML config file")
    p_run.add_argument("--model", help="path to an mcPolymer-style scheme file "
                                       "(overrides the config's chemistry)")
    p_run.add_argument("-o", "--outdir", default="out", help="output directory")
    p_run.add_argument("--plot", action="store_true", help="render figures")
    p_run.add_argument("--progress", action="store_true", help="print progress")

    p_demo = sub.add_parser("demo", help="run the built-in MPD-TMC example")
    p_demo.add_argument("-o", "--outdir", default="out_demo", help="output directory")
    p_demo.add_argument("--plot", action="store_true", help="render figures")
    p_demo.add_argument("--progress", action="store_true", help="print progress")

    p_init = sub.add_parser("init", help="write a default config or scheme")
    p_init.add_argument("path", help="destination path")
    p_init.add_argument("--scheme", action="store_true",
                        help="write a reaction-scheme file instead of YAML config")

    args = parser.parse_args(argv)

    if args.cmd == "init":
        if args.scheme:
            with open(args.path, "w") as fh:
                fh.write(to_model_text(default_scheme()))
            print(f"[ipmc] wrote default reaction scheme to {args.path}")
        else:
            Config().to_yaml(args.path)
            print(f"[ipmc] wrote default config to {args.path}")
        return 0

    if args.cmd == "demo":
        _run(Config(), args.outdir, args.plot, args.progress)
        return 0

    if args.cmd == "run":
        if not args.config and not args.model:
            parser.error("provide a config file and/or --model scheme file")
        config = Config.from_yaml(args.config) if args.config else Config()
        if args.model:
            config.scheme = parse_model_file(args.model)
        _run(config, args.outdir, args.plot, args.progress)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
