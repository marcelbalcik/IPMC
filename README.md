# IPMC — Interfacial Polymerization Monte Carlo

A spatially-resolved **kinetic Monte Carlo** engine for interfacial
polycondensation, built for systems like **MPD–TMC** (m-phenylenediamine /
trimesoyl chloride), the chemistry of polyamide thin-film-composite membranes.

Like `mcPolymer`, the chemistry is **declared as a reaction scheme with explicit
rate coefficients** — not hard-coded. Unlike `mcPolymer` (a single homogeneous
reactor), IPMC resolves space: the layers are **coupled control volumes** and
diffusion is a hop reaction between them, so it captures the two-phase
**reaction–diffusion** regime of interfacial polymerization — a sharp interface,
monomer partitioning, a **self-limiting** nascent film, and **crosslinked
network** formation. An explicit molecular graph reports topology (MWD,
gelation, crosslink density), which chain-length-indexed engines cannot do for
networks.

### Reaction scheme (mcPolymer-style)

Write the chemistry as reactions, each with its own rate coefficient. Successive
acyl groups on a TMC react with distinct coefficients (unequal reactivity
`k1 > k2 > k3`):

```
temperature  K=298.15
species  MPD  108.14  amine=2
species  TMC  265.48  acyl=3
solvent  H2O

amine + acyl{0}  --k= 4000  --> amide      # 1st acyl
amine + acyl{1}  --k= 2000  --> amide      # 2nd
amine + acyl{2}  --k=  800  --> amide      # 3rd (full crosslink)

acyl{0} + H2O    --k= 0.50  --> COOH       # hydrolysis side reaction
acyl{1} + H2O    --k= 0.25  --> COOH
acyl{2} + H2O    --k= 0.10  --> COOH

hop MPD  D=140  partition=0.6  crowding=free_volume   # diffusion; D in nm^2/s
hop TMC  D=15   partition=0.0  crowding=free_volume
```

Rate coefficients accept a plain value or an Arrhenius pair
(`--k= A=4.31e9 Ea=35000`). Self-limiting growth is the `crowding` term on the
hops (a free-volume / occupancy-dependent diffusion coefficient — the
rate-coefficient analogue of mcPolymer's conversion-dependent `kt`). See
`models/mpd_tmc.scheme`.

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

# run with an mcPolymer-style reaction scheme
ipmc run --model models/mpd_tmc.scheme -o runs/a --plot

# or from a YAML config
ipmc init my_config.yaml
ipmc run my_config.yaml -o runs/a --plot

# write an editable default scheme
ipmc init my_model.scheme --scheme
```

Or from Python:

```python
from ipmc import Config, run_simulation, parse_model_file

cfg = Config()                          # default MPD-TMC scheme
cfg.scheme = parse_model_file("models/mpd_tmc.scheme")   # or load a scheme
cfg.scheme.amidation[0].k.value = 6000  # tweak an explicit rate coefficient

result = run_simulation(cfg)
print(result.final())                   # conversion, thickness, crosslink density, Mn/Mw...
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
  scheme.py       reaction scheme: species + reactions + rate coefficients
  modelfile.py    parser/writer for mcPolymer-style .scheme text files
  config.py       parameters (geometry, scheme, initial, run, environment)
  species.py      MPD/TMC definitions and constants
  indexedset.py   O(1) sample/insert/remove population structure
  unionfind.py    molecular connectivity / cluster sizes
  state.py        system state + elementary kMC events (populations/topology)
  engine.py       Gillespie driver: propensities from the scheme's coefficients
  observables.py  conversion, thickness, crosslinking, MWD, profiles
  recorder.py     trajectory recording + Result container
  viz.py          matplotlib plots (optional)
  cli.py          `ipmc` command-line interface
models/           mcPolymer-style reaction scheme files
examples/         quickstart script
tests/            pytest suite (kinetics, partitioning, conservation, MWD, scheme)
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
