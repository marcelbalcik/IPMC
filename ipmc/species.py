"""Monomer/species definitions and physical constants.

The default chemistry is the MPD-TMC polyamide system, but the representation is
generic: an "amine" monomer of functionality ``f_amine`` reacting with an
"acyl" monomer of functionality ``f_acyl``. Trifunctional acyl (TMC) is what
makes the product a crosslinked network rather than linear chains.
"""

from __future__ import annotations

# --- Monomer type codes (used as integer indices throughout the engine) ---
MPD = 0  # m-phenylenediamine  -> diamine, the "amine" monomer
TMC = 1  # trimesoyl chloride  -> triacyl chloride, the "acyl" monomer

# --- Functionalities (number of reactive groups per monomer) ---
F_AMINE = 2  # MPD: two -NH2 groups
F_ACYL = 3  # TMC: three -COCl groups

# --- Molar masses (g/mol) for molecular-weight bookkeeping ---
M_MPD = 108.14  # m-phenylenediamine
M_TMC = 265.48  # trimesoyl chloride
M_HCL = 36.46  # released per amide bond (condensation by-product)
M_H2O = 18.02
M_AMIDE_LINK_LOSS = M_HCL  # mass lost from the pair when an amide bond forms

# Conversion factor: molecules per cubic nanometre per 1 mol/L (molar).
#   1 mol/L = 6.02214076e23 / 1e24 nm^3 = 0.602214076 molecules / nm^3
MOLECULES_PER_NM3_PER_MOLAR = 0.602214076


def molar_mass(mtype: int) -> float:
    return M_MPD if mtype == MPD else M_TMC


def functionality(mtype: int) -> int:
    return F_AMINE if mtype == MPD else F_ACYL
