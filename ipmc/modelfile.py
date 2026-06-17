"""Parser/writer for mcPolymer-style text model files.

A model file declares the chemistry as reactions with explicit rate
coefficients, e.g.::

    # MPD-TMC interfacial polycondensation
    temperature  K=298.15
    species  MPD  108.14  amine=2
    species  TMC  265.48  acyl=3
    solvent  H2O

    # amidation: amine + acyl(s already reacted) -> amide   (k1, k2, k3)
    amine + acyl{0} + H2O? --k= 12.0  --> amide      # 1st acyl
    amine + acyl{1}        --k= 6.0   --> amide      # 2nd
    amine + acyl{2}        --k= 2.4   --> amide      # 3rd

    # hydrolysis: acyl(s) + water -> COOH
    acyl{0} + H2O --k= 0.50 --> COOH
    acyl{1} + H2O --k= 0.25 --> COOH
    acyl{2} + H2O --k= 0.10 --> COOH

    # transport (diffusion between layers); D in nm^2/s
    hop MPD  D=140  partition=0.6  crowding=free_volume
    hop TMC  D=15   partition=0.0  crowding=free_volume

Rate coefficients accept either a plain value (``--k= 12.0``) or an Arrhenius
pair (``--k= A=4.31e15 Ea=131700``, Ea in J/mol). Comments start with ``#`` or
``//``. Trailing unit tokens after a value are ignored.
"""

from __future__ import annotations

import re

from .scheme import Amidation, Hop, Hydrolysis, RateCoefficient, ReactionScheme

_FLOAT = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"


def _strip_comment(line: str) -> str:
    for marker in ("#", "//"):
        i = line.find(marker)
        if i != -1:
            line = line[:i]
    return line.strip()


def _parse_rate(segment: str) -> RateCoefficient:
    """Parse the text between ``--k=`` and ``-->`` into a RateCoefficient."""
    mA = re.search(rf"A=\s*({_FLOAT})", segment)
    if mA:
        mEa = re.search(rf"Ea=\s*({_FLOAT})", segment)
        return RateCoefficient(A=float(mA.group(1)),
                               Ea=float(mEa.group(1)) if mEa else 0.0)
    m = re.search(_FLOAT, segment)
    if not m:
        raise ValueError(f"no rate coefficient found in {segment!r}")
    return RateCoefficient(value=float(m.group(0)))


def parse_model(text: str) -> ReactionScheme:
    scheme = ReactionScheme(amidation=[], hydrolysis=[], hops=[])
    for raw in text.splitlines():
        line = _strip_comment(raw)
        if not line:
            continue
        low = line.lower()

        if low.startswith("temperature"):
            m = re.search(rf"({_FLOAT})", line)
            if m:
                scheme.temperature_K = float(m.group(1))
            continue
        if low.startswith("species") or low.startswith("solvent"):
            continue  # informational; engine uses fixed MPD/TMC + water

        if low.startswith("hop"):
            sp = "MPD" if "mpd" in low else "TMC"
            D = re.search(rf"D=\s*({_FLOAT})", line)
            part = re.search(rf"partition=\s*({_FLOAT})", line)
            crowd = re.search(r"crowding=\s*(\w+)", line)
            beta = re.search(rf"beta=\s*({_FLOAT})", line)
            scheme.hops.append(Hop(
                species=sp,
                k=RateCoefficient(value=float(D.group(1)) if D else 0.0),
                partition=float(part.group(1)) if part else 1.0,
                crowding=crowd.group(1) if crowd else "free_volume",
                crowding_beta=float(beta.group(1)) if beta else 4.0,
            ))
            continue

        if "-->" in line:
            lhs, rhs = line.split("-->", 1)
            # rate spec lives between '--k=' and '-->'
            mk = re.search(r"--k=", lhs)
            reactants = lhs[:mk.start()] if mk else lhs
            rate_seg = lhs[mk.end():] if mk else ""
            rate = _parse_rate(rate_seg)

            acyl = re.search(r"acyl\{(\d)\}", reactants)
            amine = re.search(r"amine(?:\{(\d)\})?", reactants)
            products = rhs.lower()

            if "amide" in products or (amine and acyl):
                if acyl is None:
                    raise ValueError(f"amidation needs acyl{{s}}: {line!r}")
                sa = amine.group(1) if (amine and amine.group(1)) else None
                scheme.amidation.append(Amidation(
                    acyl_state=int(acyl.group(1)),
                    amine_state=int(sa) if sa is not None else None,
                    k=rate,
                ))
            elif "cooh" in products or "h2o" in reactants.lower():
                if acyl is None:
                    raise ValueError(f"hydrolysis needs acyl{{s}}: {line!r}")
                scheme.hydrolysis.append(Hydrolysis(
                    acyl_state=int(acyl.group(1)), k=rate))
            else:
                raise ValueError(f"unrecognized reaction: {line!r}")
            continue

        raise ValueError(f"cannot parse model line: {raw!r}")

    scheme.validate()
    return scheme


def parse_model_file(path: str) -> ReactionScheme:
    with open(path) as fh:
        return parse_model(fh.read())


def to_model_text(scheme: ReactionScheme) -> str:
    """Serialize a scheme back to model-file text (round-trippable)."""
    lines = ["# IPMC reaction scheme (mcPolymer-style)",
             f"temperature  K={scheme.temperature_K}",
             "species  MPD  108.14  amine=2",
             "species  TMC  265.48  acyl=3",
             "solvent  H2O", ""]

    def fmt(rc: RateCoefficient) -> str:
        return f"A={rc.A} Ea={rc.Ea}" if rc.A is not None else f"{rc.value}"

    lines.append("# amidation: amine + acyl{s} -> amide   (explicit k per state)")
    for ch in sorted(scheme.amidation, key=lambda c: c.acyl_state):
        amine = f"amine{{{ch.amine_state}}}" if ch.amine_state is not None else "amine"
        lines.append(f"{amine} + acyl{{{ch.acyl_state}}} --k= {fmt(ch.k)} --> amide")
    lines.append("")
    lines.append("# hydrolysis: acyl{s} + H2O -> COOH")
    for ch in sorted(scheme.hydrolysis, key=lambda c: c.acyl_state):
        lines.append(f"acyl{{{ch.acyl_state}}} + H2O --k= {fmt(ch.k)} --> COOH")
    lines.append("")
    lines.append("# transport: diffusion between layers; D in nm^2/s")
    for h in scheme.hops:
        lines.append(f"hop {h.species}  D={h.k.value}  partition={h.partition}  "
                     f"crowding={h.crowding}  beta={h.crowding_beta}")
    return "\n".join(lines) + "\n"
