# IPMC — Interfacial Polymerization Monte Carlo

A spatially-resolved **kinetic Monte Carlo** engine for interfacial
polycondensation, built for systems like **MPD–TMC** (m-phenylenediamine /
trimesoyl chloride), the chemistry of polyamide thin-film-composite membranes.

Well-mixed kMC tools (e.g. `mcPolymer`) assume a single homogeneous reactor.
Interfacial polymerization is the opposite regime — a two-phase
**reaction–diffusion** problem with a sharp interface, monomer partitioning, a
**self-limiting** nascent film, and **crosslinked network** formation. IPMC adds
all of that on top of a Gillespie core, while keeping an explicit molecular graph
so it can report topology (molecular-weight distribution, gelation, crosslink
density), not just concentrations.

## What it models

- A 1D stack of layers across the aqueous|organic interface (RDME-style:
  Gillespie SSA per layer + diffusive hops between layers).
- **Amidation** (amine + acyl → amide) with TMC substitution effects.
- **Hydrolysis** of acyl chloride → carboxylic acid (the side reaction that
  sets membrane charge).
- **Diffusion** with interface partitioning and a film-density throttle that
  produces self-limiting growth; networked monomers are immobilized.
- Explicit connectivity via union-find → crosslink density, gel detection, MWD.

## Install

```bash
pip install -e .          # core
pip install -e '.[viz]'   # + matplotlib for plots
pip install -e '.[dev]'   # + pytest
```

Requires Python ≥ 3.10, NumPy and PyYAML.

## Quick start

```bash
# built-in MPD-TMC example, with figures
ipmc demo --plot --progress

# from a config file
ipmc init my_config.yaml
ipmc run my_config.yaml -o runs/a --plot
```

Or from Python:

```python
from ipmc import Config, run_simulation

cfg = Config()                       # default MPD-TMC chemistry
cfg.chemistry.k_amidation = 60.0
cfg.transport.partition_mpd = 0.6
cfg.run.t_end_s = 0.4

result = run_simulation(cfg)
print(result.final())                # conversion, thickness, crosslink density, Mn/Mw...
result.save_npz("result.npz")
```

See `examples/quickstart.py` and `examples/mpd_tmc.yaml`.

## Outputs

- **Time series** (`timeseries.csv`): amine/acyl conversion, amide vs. COOH
  fraction, film thickness, crosslink density, gel fraction, Mn/Mw/dispersity.
- **Final spatial profiles**: bonded-monomer density and crosslink count per
  layer across the interface.
- **Molecular-weight distribution**: cluster sizes and masses.
- **Figures** (with `--plot`): growth curves, film-structure profile, MWD.

## Project layout

```
ipmc/
  config.py       parameters (geometry, chemistry, transport, initial, run)
  species.py      MPD/TMC definitions and constants
  indexedset.py   O(1) sample/insert/remove population structure
  unionfind.py    molecular connectivity / cluster sizes
  state.py        system state + elementary kMC events
  engine.py       Gillespie driver (propensity matrix + sampling loop)
  observables.py  conversion, thickness, crosslinking, MWD, profiles
  recorder.py     trajectory recording + Result container
  viz.py          matplotlib plots (optional)
  cli.py          `ipmc` command-line interface
examples/         example config + quickstart script
tests/            pytest suite (kinetics, partitioning, conservation, MWD)
docs/theory.md    model, algorithm, assumptions, limitations
```

## Validation

`pytest` checks the engine against analytic second-order kinetics, verifies the
diffusion/partition equilibrium, and asserts mass/group/topology conservation.

```bash
pytest
```

## Status & roadmap

This is a v0.1 core. The model and its assumptions (notably reduced effective
diffusivities and free-monomer-only mobility) are documented in
[`docs/theory.md`](docs/theory.md). Natural next steps: experimental calibration
of timescales, Rouse-like oligomer diffusion, and a 3D-lattice variant for
surface roughness and pore morphology.

## License

GPL-3.0-or-later.
