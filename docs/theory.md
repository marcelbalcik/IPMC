# IPMC model and algorithm

This document describes the physical model, the kinetic Monte Carlo (kMC)
algorithm, and the simplifying assumptions behind IPMC. It is meant to be read
alongside the source in `ipmc/`.

## 1. Why a new tool

Well-mixed kMC engines (such as `mcPolymer`) integrate the chemical master
equation in a single, spatially homogeneous control volume. That is ideal for
bulk/solution polymerization, but interfacial polymerization (IP) is
intrinsically **spatial**:

* two immiscible phases — aqueous (amine, MPD) and organic (acyl chloride, TMC);
* the amine **partitions** into the organic phase and reacts near the interface;
* the nascent polyamide film **throttles diffusion**, producing *self-limiting*
  growth;
* the acyl monomer is **trifunctional**, so the product is a crosslinked
  **network**, not linear chains; the competing **hydrolysis** of acyl chloride
  to carboxylic acid sets the film's residual charge.

IPMC keeps mcPolymer's core idea -- the **chemistry is a declarative reaction
scheme**, a list of reactions each with its own explicit rate coefficient -- and
adds space, diffusion, partitioning and explicit network topology on top of the
Gillespie core. Reactions are defined in `ipmc/scheme.py` and can be written as
mcPolymer-style model files (`ipmc/modelfile.py`, `models/mpd_tmc.scheme`).

## 2. Geometry

Space is discretized into a 1D stack of `n_layers` layers normal to the
interface, each of thickness `dx` and cross-sectional area `A`
(layer volume `V = A·dx`). Layers `[0, i_int)` are the aqueous phase, loaded
with MPD; layers `[i_int, n_layers)` are the organic phase, loaded with TMC. The
interface lies between layers `i_int−1` and `i_int`.

Initial monomer counts per layer come from the loading concentrations:

    N = round(c[M] · 0.602214 · V[nm³])

## 3. Species and reactions

* **MPD** — diamine, functionality 2 (two `-NH2`).
* **TMC** — triacyl chloride, functionality 3 (three `-COCl`).

Three reaction families act *within a layer* (reactions are local; spatial
coupling is via diffusion):

1. **Amidation** `-NH2 + -COCl -> -CONH- + HCl`. Forms a permanent bond,
   merging the two monomers' molecular clusters.
2. **Hydrolysis** `-COCl + H2O -> -COOH + HCl`. A side reaction that consumes
   acyl groups without forming a bond; pseudo-first-order (water in excess),
   modulated by a per-layer water fraction.
3. **Diffusion** — a monomer hops to an adjacent layer.

### Substitution effects (unequal reactivity)

The reactivity of a group depends on how many groups on the same monomer have
already reacted (substitution class `s`). Rather than a base `k` times a
dimensionless factor, **each substitution state has its own rate coefficient** —
the classic step-growth treatment. The scheme provides `k₁, k₂, k₃` for the 1st,
2nd and 3rd acyl group of a TMC (and optionally amine-state-resolved
coefficients), assembled into a table `K[sa, sc]` (sa ∈ {0,1}, sc ∈ {0,1,2}).
The per-layer free-group counts are

    amine_groups(L)[sa] = (2−sa) · #MPD(L, class sa)
    acyl_groups(L)[sc]  = (3−sc) · #TMC(L, class sc)

## 4. Diffusion, partitioning and self-limiting growth

Diffusion is modeled as hopping between adjacent layers (a reaction-diffusion
master equation, RDME). The single-particle hop rate is `D/dx²`. Three
modifiers apply:

* **Mobility.** Only unbonded monomers (clusters at or below
  `mobile_cluster_max`, default = free monomers) diffuse; once a monomer joins
  the network it is immobilized. This is the dominant transport pathway (free
  MPD migrating to the reaction front) and keeps the bookkeeping O(1).
* **Partitioning.** Crossing the interface from aqueous to organic is scaled by
  the partition coefficient `K = partition_mpd`; the reverse hop by 1. Detailed
  balance then gives an equilibrium organic fraction `K/(1+K)`. TMC cannot cross
  into the aqueous phase.
* **Crowding (self-limiting growth).** Hopping *into* a layer `L` is scaled by a
  crowding term in `φ(L)`, the bonded-monomer fraction of the layer: `exp(−β·φ)`
  (`crowding=exp`), `1−φ` (`crowding=free_volume`), or `1` (`crowding=none`).
  This is a **conversion-dependent diffusion coefficient** — the
  rate-coefficient analogue of mcPolymer's conversion-dependent `kt` for the gel
  effect. As the near-interface film densifies it becomes a diffusion barrier and
  growth stalls — the hallmark of IP. The default scheme uses `exp` with β=0.5.

## 5. The kMC algorithm (Gillespie direct method)

Propensities live in a `(6, n_layers)` matrix; the six categories are amidation,
hydrolysis, and MPD/TMC diffusion up/down:

    a_AMID(L) = c_vol · Σ_{sa,sc} K[sa,sc] · amine_groups(L)[sa] · acyl_groups(L)[sc]
                with c_vol = 1 / (0.602214 · V)
    a_HYD(L)  = water(L) · Σ_sc k_hyd[sc] · acyl_groups(L)[sc]
    a_DIFF    = (D/dx²) · (#mobile) · crowding(dest) · partition

All coefficients (`K`, `k_hyd`, `D`, `partition`, `crowding`) come from the
reaction scheme; the engine contains no hard-coded rates.

Each step:

1. `a0 = Σ a`. Draw waiting time `τ = −ln(u)/a0`, advance `t += τ`.
2. Select a (category, layer) cell with probability `a_cell/a0`.
3. Execute the event: pick the substitution class and a specific reactant by
   weighted/uniform sampling, update per-layer populations, the union-find
   connectivity, and reaction counters.
4. Refresh only the affected cells (the event layer, its neighbors for an
   amidation since bonding changes `throttle`, and the destination for a hop).

Sampling a specific reactant in O(1) and removing it on a state change uses the
`IndexedSet` structure; connectivity uses union-by-size / path-halving
union-find.

## 6. Observables

* **Conversion** — reacted fraction of amine and of acyl groups (split into
  amide vs. COOH).
* **Film thickness** — span of contiguous layers whose bonded density exceeds a
  threshold, measured from the interface.
* **Crosslink density** — fraction of TMC that are full (3-amide) network nodes;
  also mean amides per TMC.
* **Gelation** — largest-cluster fraction (union-find).
* **Molecular-weight distribution** — cluster sizes and masses, with `Mn`, `Mw`
  and dispersity `Mw/Mn`.
* **Spatial profiles** — bonded-monomer and crosslink counts per layer.

## 7. Assumptions and known limitations

* **Reduced effective diffusivities.** Physical monomer diffusivities
  (~10⁹ nm²/s) make pure SSA diffusion-dominated and intractable. The defaults
  use reduced `D` that preserve a tractable reaction/diffusion (Damköhler)
  balance. The qualitative regimes (reaction- vs. diffusion-limited) are tunable
  via `D`, `k_amidation` and `film_resistance_beta`; absolute timescales are not
  yet calibrated to experiment.
* **Oligomer diffusion neglected.** Only free monomers diffuse (`mobile_cluster_max`).
  A Rouse-like `D ∝ 1/N` mobility for small oligomers is a natural extension.
* **Intra-layer reactions only.** Bonds form between groups in the same layer;
  cross-layer bonding at the front is not modeled.
* **1D / mean-field within a layer.** No in-plane structure, so surface roughness
  and pore morphology are out of scope for this version (they would need the 3D
  lattice variant).
* **No explicit HCl / pH coupling** beyond counting released HCl.

## 8. Suggested validation against experiment

* Self-limiting thickness vs. monomer concentration and time.
* Degree of crosslinking / COOH fraction vs. organic-phase water content.
* Sol-fraction MWD before gelation vs. Flory–Stockmayer for an Af + B2 system.

## References (background)

* Drache & Drache, *Simulating Controlled Radical Polymerizations with
  mcPolymer — A Monte Carlo Approach*, Polymers 4 (2012) 1416.
* Intrinsic kinetics of the mPDA–TMC interfacial polycondensation, Polymer (2020).
* Gillespie, *Exact stochastic simulation of coupled chemical reactions*,
  J. Phys. Chem. 81 (1977) 2340.
* Multiscale simulation of polyamide membrane formation by interfacial
  polymerization, J. Membr. Sci. (2017).
