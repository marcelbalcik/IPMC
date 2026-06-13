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

IPMC therefore adds space, diffusion, partitioning and explicit network
topology on top of a Gillespie core.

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

### Substitution effects

The reactivity of a group depends on how many groups on the same monomer have
already reacted (substitution class `s`). A reactivity-weighted free-group count
is precomputed per layer:

    amine_eff(L) = Σ_s  fa[s] · (2−s) · #MPD(L, class s)        s ∈ {0,1}
    acyl_eff(L)  = Σ_s  fc[s] · (3−s) · #TMC(L, class s)        s ∈ {0,1,2}

so that the amidation propensity factorizes (Section 5).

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
* **Film resistance (self-limiting growth).** Hopping *into* a layer `L` is
  scaled by `exp(−β · φ(L))`, where `φ(L)` is the bonded-monomer fraction of the
  layer and `β = film_resistance_beta`. As the near-interface film densifies, it
  becomes a diffusion barrier and growth stalls — the hallmark of IP.

## 5. The kMC algorithm (Gillespie direct method)

Propensities live in a `(6, n_layers)` matrix; the six categories are amidation,
hydrolysis, and MPD/TMC diffusion up/down:

    a_AMID(L) = c_am · amine_eff(L) · acyl_eff(L),   c_am = k_am / (0.602214 · V)
    a_HYD(L)  = k_hyd · water(L) · acyl_eff_hyd(L)
    a_DIFF    = (D/dx²) · (#mobile) · throttle(dest) · partition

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
