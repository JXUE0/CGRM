"""Scientific kernel for CGRM: SI Dimensional Analysis, CODATA 2022, and IUPAC Periodic Table.

Provides deterministic float64 physical unit conversion, strict 7-base SI dimensional
algebra [m, kg, s, A, K, mol, cd], CODATA 2022 fundamental constants with official
uncertainties, 118-element IUPAC molar mass parsing, and physical bound guardrails.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

# 7 SI base dimensions: (m, kg, s, A, K, mol, cd)
Dims = tuple[int, int, int, int, int, int, int]
ZERO_DIMS: Dims = (0, 0, 0, 0, 0, 0, 0)

_DIM_NAMES = ("m", "kg", "s", "A", "K", "mol", "cd")


class DimensionError(ValueError):
    """Raised when an operation violates SI dimensional homogeneity."""


class PhysicalBoundError(ValueError):
    """Raised when an assertion violates a fundamental physical bound (e.g., T < 0 K)."""


# Largest exponent of a base unit. Physics needs far smaller ones, and the native core stores them in 32 bits.
_MAX_EXPONENT = 99


def _checked(*dims: int) -> Dims:
    if max(map(abs, dims)) > _MAX_EXPONENT:
        raise DimensionError(f"A unit has an exponent beyond {_MAX_EXPONENT}.")
    return dims  # type: ignore[return-value]


def dims_add(a: Dims, b: Dims) -> Dims:
    return _checked(a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3], a[4] + b[4], a[5] + b[5], a[6] + b[6])


def dims_sub(a: Dims, b: Dims) -> Dims:
    return _checked(a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3], a[4] - b[4], a[5] - b[5], a[6] - b[6])


def dims_neg(a: Dims) -> Dims:
    return (-a[0], -a[1], -a[2], -a[3], -a[4], -a[5], -a[6])


def dims_scale(a: Dims, factor: float) -> Dims:
    if a == ZERO_DIMS:
        return ZERO_DIMS
    out: list[int] = []
    for exp in a:
        scaled = exp * factor
        rounded = round(scaled)
        if abs(scaled - rounded) > 1e-9:
            raise DimensionError(
                f"Fractional SI dimension from exponent {factor} on [{format_dims(a)}]."
            )
        out.append(int(rounded))
    return _checked(*out)


def dims_sqrt(a: Dims) -> Dims:
    if a == ZERO_DIMS:
        return ZERO_DIMS
    for exp in a:
        if exp % 2 != 0:
            raise DimensionError(
                f"Cannot take sqrt of [{format_dims(a)}]: odd SI exponent produces non-integer dimension."
            )
    return (a[0] // 2, a[1] // 2, a[2] // 2, a[3] // 2, a[4] // 2, a[5] // 2, a[6] // 2)


# Canonical named derived SI units for human-readable output
_CANONICAL_DIMS: dict[Dims, str] = {
    ZERO_DIMS: "1",
    (1, 0, 0, 0, 0, 0, 0): "m",
    (0, 1, 0, 0, 0, 0, 0): "kg",
    (0, 0, 1, 0, 0, 0, 0): "s",
    (0, 0, 0, 1, 0, 0, 0): "A",
    (0, 0, 0, 0, 1, 0, 0): "K",
    (0, 0, 0, 0, 0, 1, 0): "mol",
    (0, 0, 0, 0, 0, 0, 1): "cd",
    (1, 0, -1, 0, 0, 0, 0): "m/s",
    (1, 0, -2, 0, 0, 0, 0): "m/s^2",
    (1, 1, -2, 0, 0, 0, 0): "N",
    (-1, 1, -2, 0, 0, 0, 0): "Pa",
    (2, 1, -2, 0, 0, 0, 0): "J",
    (2, 1, -3, 0, 0, 0, 0): "W",
    (0, 0, 1, 1, 0, 0, 0): "C",
    (2, 1, -3, -1, 0, 0, 0): "V",
    (-2, -1, 4, 2, 0, 0, 0): "F",
    (2, 1, -3, -2, 0, 0, 0): "ohm",
    (0, 1, -2, -1, 0, 0, 0): "T",
    (2, 1, -2, -1, 0, 0, 0): "Wb",
    (2, 1, -2, -2, 0, 0, 0): "H",
    (0, 1, 0, 0, 0, -1, 0): "kg/mol",
    (2, 1, -2, 0, -1, -1, 0): "J/(mol*K)",
    (2, 1, -2, 0, -1, 0, 0): "J/K",
    (-3, 1, 0, 0, 0, 0, 0): "kg/m^3",
    (2, 0, 0, 0, 0, 0, 0): "m^2",
    (3, 0, 0, 0, 0, 0, 0): "m^3",
}


def format_dims(dims: Dims) -> str:
    """Format SI dimension vector into a clean canonical unit string."""
    if dims in _CANONICAL_DIMS:
        return _CANONICAL_DIMS[dims]
    num: list[str] = []
    den: list[str] = []
    for name, exp in zip(_DIM_NAMES, dims):
        if exp > 0:
            num.append(name if exp == 1 else f"{name}^{exp}")
        elif exp < 0:
            ae = -exp
            den.append(name if ae == 1 else f"{name}^{ae}")
    num_s = "*".join(num) if num else "1"
    if not den:
        return num_s
    den_s = "*".join(den)
    return f"{num_s}/({den_s})" if len(den) > 1 else f"{num_s}/{den_s}"


@dataclass(frozen=True)
class UnitSpec:
    """SI conversion specification: val_si = val * scale + offset."""

    scale: float
    dims: Dims
    offset: float = 0.0
    is_temperature_abs: bool = False


# Base & derived unit definitions: symbol -> (scale_to_si, dims, allow_si_prefix)
_UNIT_ATOMS: dict[str, tuple[float, Dims, bool]] = {
    "1": (1.0, ZERO_DIMS, False),
    "dimensionless": (1.0, ZERO_DIMS, False),
    "rad": (1.0, ZERO_DIMS, True),
    "deg": (math.pi / 180.0, ZERO_DIMS, False),
    "m": (1.0, (1, 0, 0, 0, 0, 0, 0), True),
    "g": (1e-3, (0, 1, 0, 0, 0, 0, 0), True),
    "s": (1.0, (0, 0, 1, 0, 0, 0, 0), True),
    "A": (1.0, (0, 0, 0, 1, 0, 0, 0), True),
    "K": (1.0, (0, 0, 0, 0, 1, 0, 0), True),
    # Temperature differences: same size as a kelvin, no 273.15 offset, may be negative
    "delta_degC": (1.0, (0, 0, 0, 0, 1, 0, 0), False),
    "delta_K": (1.0, (0, 0, 0, 0, 1, 0, 0), False),
    "mol": (1.0, (0, 0, 0, 0, 0, 1, 0), True),
    "cd": (1.0, (0, 0, 0, 0, 0, 0, 1), True),
    "Hz": (1.0, (0, 0, -1, 0, 0, 0, 0), True),
    "N": (1.0, (1, 1, -2, 0, 0, 0, 0), True),
    "Pa": (1.0, (-1, 1, -2, 0, 0, 0, 0), True),
    "J": (1.0, (2, 1, -2, 0, 0, 0, 0), True),
    "W": (1.0, (2, 1, -3, 0, 0, 0, 0), True),
    "C": (1.0, (0, 0, 1, 1, 0, 0, 0), True),
    "V": (1.0, (2, 1, -3, -1, 0, 0, 0), True),
    "F": (1.0, (-2, -1, 4, 2, 0, 0, 0), True),
    "ohm": (1.0, (2, 1, -3, -2, 0, 0, 0), True),
    "T": (1.0, (0, 1, -2, -1, 0, 0, 0), True),
    "Wb": (1.0, (2, 1, -2, -1, 0, 0, 0), True),
    "H": (1.0, (2, 1, -2, -2, 0, 0, 0), True),
    "eV": (1.602176634e-19, (2, 1, -2, 0, 0, 0, 0), True),
    "L": (1e-3, (3, 0, 0, 0, 0, 0, 0), True),
    "atm": (101325.0, (-1, 1, -2, 0, 0, 0, 0), False),
    "bar": (1e5, (-1, 1, -2, 0, 0, 0, 0), True),
    "cal": (4.184, (2, 1, -2, 0, 0, 0, 0), True),
    "min": (60.0, (0, 0, 1, 0, 0, 0, 0), False),
    "h": (3600.0, (0, 0, 1, 0, 0, 0, 0), False),
    "hr": (3600.0, (0, 0, 1, 0, 0, 0, 0), False),
    "day": (86400.0, (0, 0, 1, 0, 0, 0, 0), False),
    "Angstrom": (1e-10, (1, 0, 0, 0, 0, 0, 0), False),
    "Da": (1.66053906892e-27, (0, 1, 0, 0, 0, 0, 0), True),
    "amu": (1.66053906892e-27, (0, 1, 0, 0, 0, 0, 0), False),
}
# Counting words. The SI gives a number of entities the unit one.
for _word in (
    "count counts particle particles atom atoms nucleus nuclei molecule molecules ion ions "
    "electron electrons photon photons event events decay decays"
).split():
    _UNIT_ATOMS[_word] = (1.0, ZERO_DIMS, False)
for _word, _name in {
    "minute": "min", "minutes": "min", "hour": "h", "hours": "h", "d": "day", "days": "day"
}.items():
    _UNIT_ATOMS[_word] = _UNIT_ATOMS[_name]

_SI_PREFIXES: dict[str, float] = {
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "µ": 1e-6,
    "m": 1e-3,
    "c": 1e-2,
    "d": 1e-1,
    "k": 1e3,
    "M": 1e6,
    "G": 1e9,
    "T": 1e12,
}

# A dot or a space between units is a product, as in SI.
_UNIT_SIGNS = str.maketrans({"·": " ", "⋅": " ", "×": " ", "μ": "µ", "Ω": "ohm", "\u2126": "ohm"})
_SUPERSCRIPTS = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")
_SUPERSCRIPT_RX = re.compile("⁻?[⁰¹²³⁴⁵⁶⁷⁸⁹]+")

_UNIT_TOK_RX = re.compile(r"\s*(\*\*|[*/^()]|-?\d+|[A-Za-zµ][A-Za-zµ_]*)\s*")


def _lookup_unit_atom(sym: str) -> tuple[float, Dims]:
    if sym in _UNIT_ATOMS:
        scale, dims, _ = _UNIT_ATOMS[sym]
        return scale, dims
    if len(sym) >= 2 and sym[0] in _SI_PREFIXES:
        base = sym[1:]
        if base in _UNIT_ATOMS and _UNIT_ATOMS[base][2]:
            scale, dims, _ = _UNIT_ATOMS[base]
            return _SI_PREFIXES[sym[0]] * scale, dims
    raise DimensionError(f"Unknown SI unit symbol '{sym}'.")


def _power(scale: float, exp: int) -> float:
    try:
        return scale ** max(-_MAX_EXPONENT, min(_MAX_EXPONENT, exp))
    except OverflowError:
        return math.inf


def parse_unit(unit_str: str) -> UnitSpec:
    """Parse an SI unit expression (e.g. 'm/s^2', 'J/(mol*K)', 'km', 'degC', 'eV') into UnitSpec.

    'degC' and 'K' alone are absolute temperatures; 'delta_degC' and 'delta_K' are differences.
    """
    s = unit_str.strip()
    if not s or s in ("1", "dimensionless"):
        return UnitSpec(scale=1.0, dims=ZERO_DIMS)
    if s in ("degC", "°C"):
        return UnitSpec(scale=1.0, dims=(0, 0, 0, 0, 1, 0, 0), offset=273.15, is_temperature_abs=True)
    if s == "K":
        return UnitSpec(scale=1.0, dims=(0, 0, 0, 0, 1, 0, 0), offset=0.0, is_temperature_abs=True)

    s = _SUPERSCRIPT_RX.sub(lambda m: "^" + m.group().translate(_SUPERSCRIPTS), s.translate(_UNIT_SIGNS)).strip()
    tokens: list[str] = []
    pos = 0
    while pos < len(s):
        m = _UNIT_TOK_RX.match(s, pos)
        if not m:
            raise DimensionError(f"Invalid character in unit string near '{s[pos:pos + 12]}'.")
        tokens.append(m.group(1))
        pos = m.end()

    idx = 0

    def parse_expr() -> tuple[float, Dims]:
        nonlocal idx
        scale, dims = parse_factor()
        divided = False
        while idx < len(tokens):
            op = tokens[idx]
            if op in ("*", "/"):
                divided = divided or op == "/"
                idx += 1
            elif op == "(" or op[0].isalpha():
                if divided:
                    raise DimensionError(
                        f"'{unit_str}' can be read in two ways; put the units after '/' in parentheses, as in 'J/(kg*K)'."
                    )
                op = "*"
            else:
                break
            rs, rd = parse_factor()
            if op == "*":
                scale *= rs
                dims = dims_add(dims, rd)
            else:
                scale = scale / rs if rs else math.inf
                dims = dims_sub(dims, rd)
        return scale, dims

    def parse_factor() -> tuple[float, Dims]:
        nonlocal idx
        scale, dims = parse_atom()
        if idx < len(tokens) and tokens[idx] in ("^", "**"):
            idx += 1
            if idx >= len(tokens):
                raise DimensionError(f"Missing exponent in unit '{unit_str}'.")
            try:
                exp = int(tokens[idx])
            except ValueError as exc:
                raise DimensionError(f"Unit exponent must be an integer, got '{tokens[idx]}'.") from exc
            idx += 1
            dims = _checked(*(e * exp for e in dims))
            scale = _power(scale, exp)
        return scale, dims

    def parse_atom() -> tuple[float, Dims]:
        nonlocal idx
        if idx >= len(tokens):
            raise DimensionError(f"Unexpected end of unit string '{unit_str}'.")
        tok = tokens[idx]
        if tok == "(":
            idx += 1
            res = parse_expr()
            if idx >= len(tokens) or tokens[idx] != ")":
                raise DimensionError(f"Unclosed '(' in unit '{unit_str}'.")
            idx += 1
            return res
        if tok == "1":
            idx += 1
            return 1.0, ZERO_DIMS
        idx += 1
        return _lookup_unit_atom(tok)

    scale, dims = parse_expr()
    if idx != len(tokens):
        raise DimensionError(f"Unexpected token '{tokens[idx]}' in unit '{unit_str}'.")
    if not (math.isfinite(scale) and scale > 0.0):
        raise DimensionError(f"The unit '{unit_str}' is too large or too small for float64.")
    return UnitSpec(scale=scale, dims=dims)


# =====================================================================
# CODATA 2022 FUNDAMENTAL CONSTANTS (SI, immutable, exact uncertainties)
# Source: https://physics.nist.gov/cuu/Constants/Table/allascii.txt
# =====================================================================


@dataclass(frozen=True)
class PhysicalConstant:
    value: float
    err: float
    dims: Dims
    description: str


CODATA_CONSTANTS: dict[str, PhysicalConstant] = {
    "pi": PhysicalConstant(math.pi, 0.0, ZERO_DIMS, "Archimedes constant"),
    "euler_e": PhysicalConstant(math.e, 0.0, ZERO_DIMS, "Euler's number"),
    "c_0": PhysicalConstant(299792458.0, 0.0, (1, 0, -1, 0, 0, 0, 0), "Speed of light in vacuum (exact)"),
    "h_planck": PhysicalConstant(6.62607015e-34, 0.0, (2, 1, -1, 0, 0, 0, 0), "Planck constant (exact)"),
    "hbar": PhysicalConstant(6.62607015e-34 / (2.0 * math.pi), 0.0, (2, 1, -1, 0, 0, 0, 0), "Reduced Planck constant"),
    "k_B": PhysicalConstant(1.380649e-23, 0.0, (2, 1, -2, 0, -1, 0, 0), "Boltzmann constant (exact)"),
    "N_A": PhysicalConstant(6.02214076e23, 0.0, (0, 0, 0, 0, 0, -1, 0), "Avogadro constant (exact)"),
    "R_gas": PhysicalConstant(8.31446261815324, 0.0, (2, 1, -2, 0, -1, -1, 0), "Molar gas constant (exact)"),
    "e_charge": PhysicalConstant(1.602176634e-19, 0.0, (0, 0, 1, 1, 0, 0, 0), "Elementary charge (exact)"),
    "G_grav": PhysicalConstant(6.67430e-11, 1.5e-15, (3, -1, -2, 0, 0, 0, 0), "Newtonian constant of gravitation"),
    "g_0": PhysicalConstant(9.80665, 0.0, (1, 0, -2, 0, 0, 0, 0), "Standard gravity (exact)"),
    "m_e": PhysicalConstant(9.1093837139e-31, 2.8e-40, (0, 1, 0, 0, 0, 0, 0), "Electron mass"),
    "m_p": PhysicalConstant(1.67262192595e-27, 5.2e-37, (0, 1, 0, 0, 0, 0, 0), "Proton mass"),
    "eps_0": PhysicalConstant(8.8541878188e-12, 1.4e-21, (-3, -1, 4, 2, 0, 0, 0), "Vacuum electric permittivity"),
    "mu_0": PhysicalConstant(1.25663706127e-6, 2.0e-16, (1, 1, -2, -2, 0, 0, 0), "Vacuum magnetic permeability"),
    "sigma_sb": PhysicalConstant(5.6703744191844294e-8, 0.0, (0, 1, -3, 0, -4, 0, 0), "Stefan-Boltzmann constant"),
    "F_faraday": PhysicalConstant(96485.33212331001, 0.0, (0, 0, 1, 1, 0, -1, 0), "Faraday constant (exact)"),
}


# =====================================================================
# IUPAC PERIODIC TABLE (118 ELEMENTS, STANDARD ATOMIC WEIGHTS g/mol)
# =====================================================================

PERIODIC_TABLE: dict[str, tuple[int, str, float]] = {
    "H": (1, "Hydrogen", 1.008),
    "He": (2, "Helium", 4.002602),
    "Li": (3, "Lithium", 6.94),
    "Be": (4, "Beryllium", 9.0121831),
    "B": (5, "Boron", 10.81),
    "C": (6, "Carbon", 12.011),
    "N": (7, "Nitrogen", 14.007),
    "O": (8, "Oxygen", 15.999),
    "F": (9, "Fluorine", 18.998403162),
    "Ne": (10, "Neon", 20.1797),
    "Na": (11, "Sodium", 22.98976928),
    "Mg": (12, "Magnesium", 24.305),
    "Al": (13, "Aluminium", 26.9815384),
    "Si": (14, "Silicon", 28.085),
    "P": (15, "Phosphorus", 30.973761998),
    "S": (16, "Sulfur", 32.06),
    "Cl": (17, "Chlorine", 35.45),
    "Ar": (18, "Argon", 39.95),
    "K": (19, "Potassium", 39.0983),
    "Ca": (20, "Calcium", 40.078),
    "Sc": (21, "Scandium", 44.955907),
    "Ti": (22, "Titanium", 47.867),
    "V": (23, "Vanadium", 50.9415),
    "Cr": (24, "Chromium", 51.9961),
    "Mn": (25, "Manganese", 54.938043),
    "Fe": (26, "Iron", 55.845),
    "Co": (27, "Cobalt", 58.933194),
    "Ni": (28, "Nickel", 58.6934),
    "Cu": (29, "Copper", 63.546),
    "Zn": (30, "Zinc", 65.38),
    "Ga": (31, "Gallium", 69.723),
    "Ge": (32, "Germanium", 72.630),
    "As": (33, "Arsenic", 74.921595),
    "Se": (34, "Selenium", 78.971),
    "Br": (35, "Bromine", 79.904),
    "Kr": (36, "Krypton", 83.798),
    "Rb": (37, "Rubidium", 85.4678),
    "Sr": (38, "Strontium", 87.62),
    "Y": (39, "Yttrium", 88.905838),
    "Zr": (40, "Zirconium", 91.222),
    "Nb": (41, "Niobium", 92.90637),
    "Mo": (42, "Molybdenum", 95.95),
    "Tc": (43, "Technetium", 98.0),
    "Ru": (44, "Ruthenium", 101.07),
    "Rh": (45, "Rhodium", 102.90549),
    "Pd": (46, "Palladium", 106.42),
    "Ag": (47, "Silver", 107.8682),
    "Cd": (48, "Cadmium", 112.414),
    "In": (49, "Indium", 114.818),
    "Sn": (50, "Tin", 118.710),
    "Sb": (51, "Antimony", 121.760),
    "Te": (52, "Tellurium", 127.60),
    "I": (53, "Iodine", 126.90447),
    "Xe": (54, "Xenon", 131.293),
    "Cs": (55, "Cesium", 132.90545196),
    "Ba": (56, "Barium", 137.327),
    "La": (57, "Lanthanum", 138.90547),
    "Ce": (58, "Cerium", 140.116),
    "Pr": (59, "Praseodymium", 140.90766),
    "Nd": (60, "Neodymium", 144.242),
    "Pm": (61, "Promethium", 145.0),
    "Sm": (62, "Samarium", 150.36),
    "Eu": (63, "Europium", 151.964),
    "Gd": (64, "Gadolinium", 157.249),
    "Tb": (65, "Terbium", 158.925354),
    "Dy": (66, "Dysprosium", 162.500),
    "Ho": (67, "Holmium", 164.930329),
    "Er": (68, "Erbium", 167.259),
    "Tm": (69, "Thulium", 168.934219),
    "Yb": (70, "Ytterbium", 173.045),
    "Lu": (71, "Lutetium", 174.96669),
    "Hf": (72, "Hafnium", 178.486),
    "Ta": (73, "Tantalum", 180.94788),
    "W": (74, "Tungsten", 183.84),
    "Re": (75, "Rhenium", 186.207),
    "Os": (76, "Osmium", 190.23),
    "Ir": (77, "Iridium", 192.217),
    "Pt": (78, "Platinum", 195.084),
    "Au": (79, "Gold", 196.966570),
    "Hg": (80, "Mercury", 200.592),
    "Tl": (81, "Thallium", 204.38),
    "Pb": (82, "Lead", 207.2),
    "Bi": (83, "Bismuth", 208.98040),
    "Po": (84, "Polonium", 209.0),
    "At": (85, "Astatine", 210.0),
    "Rn": (86, "Radon", 222.0),
    "Fr": (87, "Francium", 223.0),
    "Ra": (88, "Radium", 226.0),
    "Ac": (89, "Actinium", 227.0),
    "Th": (90, "Thorium", 232.0377),
    "Pa": (91, "Protactinium", 231.03588),
    "U": (92, "Uranium", 238.02891),
    "Np": (93, "Neptunium", 237.0),
    "Pu": (94, "Plutonium", 244.0),
    "Am": (95, "Americium", 243.0),
    "Cm": (96, "Curium", 247.0),
    "Bk": (97, "Berkelium", 247.0),
    "Cf": (98, "Californium", 251.0),
    "Es": (99, "Einsteinium", 252.0),
    "Fm": (100, "Fermium", 257.0),
    "Md": (101, "Mendelevium", 258.0),
    "No": (102, "Nobelium", 259.0),
    "Lr": (103, "Lawrencium", 266.0),
    "Rf": (104, "Rutherfordium", 267.0),
    "Db": (105, "Dubnium", 268.0),
    "Sg": (106, "Seaborgium", 269.0),
    "Bh": (107, "Bohrium", 270.0),
    "Hs": (108, "Hassium", 277.0),
    "Mt": (109, "Meitnerium", 278.0),
    "Ds": (110, "Darmstadtium", 281.0),
    "Rg": (111, "Roentgenium", 282.0),
    "Cn": (112, "Copernicium", 285.0),
    "Nh": (113, "Nihonium", 286.0),
    "Fl": (114, "Flerovium", 289.0),
    "Mc": (115, "Moscovium", 290.0),
    "Lv": (116, "Livermorium", 293.0),
    "Ts": (117, "Tennessine", 294.0),
    "Og": (118, "Oganesson", 294.0),
}


# Elements without a standard atomic weight: the table has the mass number of one isotope.
_NO_STANDARD_WEIGHT = frozenset(
    "Tc Pm Po At Rn Fr Ra Ac Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og".split()
)


def molar_mass_note(formula: str) -> str | None:
    """Say when a molar mass counts an element that has no standard atomic weight."""
    symbols = dict.fromkeys(re.findall(r"[A-Z][a-z]*", formula))
    if not (missing := [s for s in symbols if s in _NO_STANDARD_WEIGHT]):
        return None
    used = ", ".join(f"{s} = {PERIODIC_TABLE[s][2]:g}" for s in missing)
    return f"No standard atomic weight exists for {', '.join(missing)}; the mass number of one isotope was used ({used})"


def compute_molar_mass_kg_per_mol(formula: str) -> float:
    """Parse a chemical formula (e.g., 'H2O', 'Ca(OH)2', 'C6H12O6') and return SI molar mass in kg/mol."""
    s = formula.strip()
    if not s:
        raise ValueError("Empty chemical formula.")
    pos = 0
    n = len(s)

    def parse_group() -> float:
        nonlocal pos
        mass = 0.0
        while pos < n and s[pos] != ")":
            if s[pos] == "(":
                pos += 1
                sub = parse_group()
                if pos >= n or s[pos] != ")":
                    raise ValueError(f"Unclosed '(' in chemical formula '{formula}'.")
                if sub == 0.0:
                    raise ValueError(f"Empty '()' in chemical formula '{formula}'.")
                pos += 1
                mult = parse_count()
                mass += sub * mult
            elif s[pos].isupper():
                start = pos
                pos += 1
                while pos < n and s[pos].islower():
                    pos += 1
                sym = s[start:pos]
                if sym not in PERIODIC_TABLE:
                    raise ValueError(f"Unknown chemical element '{sym}' in '{formula}'.")
                mult = parse_count()
                mass += PERIODIC_TABLE[sym][2] * mult
            else:
                raise ValueError(f"Invalid character '{s[pos]}' in chemical formula '{formula}'.")
        return mass

    def parse_count() -> int:
        nonlocal pos
        start = pos
        while pos < n and s[pos] in "0123456789":
            pos += 1
        if start == pos:
            return 1
        if pos - start > 6:
            raise ValueError(f"The count '{s[start:pos]}' is too large.")
        val = int(s[start:pos])
        if val <= 0:
            raise ValueError(f"Stoichiometric count must be positive in '{formula}'.")
        return val

    total_g_per_mol = parse_group()
    if pos != n:
        raise ValueError(f"Unexpected ')' in chemical formula '{formula}'.")
    return total_g_per_mol * 1e-3  # SI: kg/mol


# 16-point Gauss-Legendre quadrature nodes and weights on [-1, 1]
GAUSS_LEGENDRE_16: tuple[tuple[float, float], ...] = (
    (-0.9894009349916499, 0.027152459411754095),
    (-0.9445750230732326, 0.06225352393864789),
    (-0.8656312023878318, 0.09515851168249278),
    (-0.7554044083550030, 0.12462897125553387),
    (-0.6178762444026438, 0.14959598881657673),
    (-0.45801677765722737, 0.16915651939500254),
    (-0.2816035507792589, 0.18260341504492358),
    (-0.09501250983763744, 0.1894506104550685),
    (0.09501250983763744, 0.1894506104550685),
    (0.2816035507792589, 0.18260341504492358),
    (0.45801677765722737, 0.16915651939500254),
    (0.6178762444026438, 0.14959598881657673),
    (0.7554044083550030, 0.12462897125553387),
    (0.8656312023878318, 0.09515851168249278),
    (0.9445750230732326, 0.06225352393864789),
    (0.9894009349916499, 0.027152459411754095),
)
