"""Space-group data and symmetry generation, backed by spglib's database.

The 230 groups, their standard (International Tables) settings and their
operations are read from spglib at runtime; nothing is hardcoded.  When
spglib is not installed the module degrades to P 1 only.
"""

from __future__ import annotations

from fractions import Fraction
from typing import NamedTuple, Optional

import numpy as np

try:
    import spglib as _spglib
except ImportError:  # pragma: no cover - depends on the environment
    _spglib = None

SPGLIB_AVAILABLE = _spglib is not None

_SYSTEM_RANGES = (
    (1, 2, "Triclinic"),
    (3, 15, "Monoclinic"),
    (16, 74, "Orthorhombic"),
    (75, 142, "Tetragonal"),
    (143, 167, "Rhombohedral"),
    (168, 194, "Hexagonal"),
    (195, 230, "Cubic"),
)


class SpaceGroupInfo(NamedTuple):
    number: int
    symbol: str
    full_symbol: str
    hall_number: int
    crystal_system: str


class GeneratedCell(NamedTuple):
    frac: np.ndarray
    elements: list
    source: np.ndarray
    op_index: np.ndarray


def crystal_system(number: int) -> str:
    for low, high, name in _SYSTEM_RANGES:
        if low <= int(number) <= high:
            return name
    raise ValueError(f"Space group number out of range: {number}")


def _require_spglib() -> None:
    if _spglib is None:
        raise RuntimeError("spglib is required for space groups beyond P 1.")


_hall_cache: dict[int, int] = {}


def _hall_for(number: int) -> int:
    """Hall number of the standard setting for a space-group number.

    spglib's database lists several settings per group; the standard one is
    picked by its setting choice: the plain setting first, then the
    monoclinic b-unique cell choice 1, the rhombohedral hexagonal axes, and
    origin choice 2, falling back to the lowest Hall number.
    """
    number = int(number)
    if number in _hall_cache:
        return _hall_cache[number]
    _require_spglib()
    entries = []
    for hall in range(1, 531):
        group_type = _spglib.get_spacegroup_type(hall)
        if group_type.number == number:
            entries.append((hall, group_type.choice))
    if not entries:
        raise ValueError(f"Unknown space group number: {number}")
    chosen = entries[0][0]
    for wanted in ("", "b", "b1", "H", "2"):
        match = [hall for hall, choice in entries if choice == wanted]
        if match:
            chosen = match[0]
            break
    _hall_cache[number] = chosen
    return chosen


def info_for(number: int) -> SpaceGroupInfo:
    number = int(number)
    system = crystal_system(number)
    if _spglib is None:
        if number != 1:
            raise RuntimeError("spglib is required for space groups beyond P 1.")
        return SpaceGroupInfo(1, "P1", "P 1", 1, system)
    hall = _hall_for(number)
    group_type = _spglib.get_spacegroup_type(hall)
    # spglib writes screw axes with subscripts ("P2_1/c"); plain H-M
    # notation, as used in CIF files, drops the underscores ("P21/c").
    return SpaceGroupInfo(
        number=number,
        symbol=group_type.international_short.replace("_", ""),
        full_symbol=group_type.international_full.replace("_", ""),
        hall_number=hall,
        crystal_system=system,
    )


def space_groups() -> list[SpaceGroupInfo]:
    if _spglib is None:
        return [info_for(1)]
    return [info_for(number) for number in range(1, 231)]


def number_for_symbol(symbol: str) -> Optional[int]:
    """Space-group number for a Hermann-Mauguin symbol, or None."""
    if _spglib is None:
        return 1 if str(symbol).strip().replace(" ", "") in {"P1", "P-1"} else None
    wanted = str(symbol).strip().replace(" ", "").replace("_", "")
    for info in space_groups():
        for candidate in (info.symbol, info.full_symbol):
            if candidate.replace(" ", "").replace("_", "") == wanted:
                return info.number
    return None


def operations_for(number: int) -> tuple[np.ndarray, np.ndarray]:
    """(rotations (n,3,3) int, translations (n,3) float) in fractional terms."""
    number = int(number)
    if number == 1:
        return np.eye(3, dtype=int)[None, :, :], np.zeros((1, 3))
    hall = _hall_for(number)
    data = _spglib.get_symmetry_from_database(hall)
    return np.asarray(data["rotations"], dtype=int), np.asarray(data["translations"], dtype=float)


def _format_fraction(value: float) -> str:
    frac = Fraction(float(value)).limit_denominator(12)
    if frac.denominator == 1:
        return str(frac.numerator)
    return f"{frac.numerator}/{frac.denominator}"


def format_operation(rotation, translation) -> str:
    """One operation in xyz notation, e.g. ``-x, y+1/2, -z+1/2``."""
    rotation = np.asarray(rotation, dtype=float)
    translation = np.asarray(translation, dtype=float)
    variables = "xyz"
    components = []
    for row in range(3):
        terms = ""
        for col in range(3):
            coeff = int(round(rotation[row, col]))
            if coeff == 0:
                continue
            sign = "-" if coeff < 0 else "+"
            term = variables[col] if abs(coeff) == 1 else f"{abs(coeff)}{variables[col]}"
            terms += sign + term
        shift = float(translation[row]) % 1.0
        if shift > 1e-9:
            frac = Fraction(shift).limit_denominator(12)
            if frac != 0:
                terms += "+" + _format_fraction(shift)
        elif shift < -1e-9:  # pragma: no cover - translations are wrapped first
            terms += "-" + _format_fraction(-shift)
        if not terms:
            terms = "0"
        if terms.startswith("+"):
            terms = terms[1:]
        components.append(terms)
    return ", ".join(components)


def operations_as_xyz(number: int) -> list[str]:
    rotations, translations = operations_for(number)
    return [format_operation(r, t) for r, t in zip(rotations, translations)]


def parse_symmetry_operation(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse an ``x, -y, z+1/2`` style string into (rotation, translation)."""
    parts = [part for part in str(text).strip().strip("'\"").split(",")]
    if len(parts) != 3:
        raise ValueError(f"Symmetry operation needs three components: {text!r}")
    rotation = np.zeros((3, 3))
    translation = np.zeros(3)
    for row, component in enumerate(parts):
        component = component.strip().lower().replace(" ", "")
        if not component:
            raise ValueError(f"Empty component in symmetry operation {text!r}")
        sign = 1.0
        token = ""
        tokens: list[tuple[float, str]] = []
        for char in component + "+":
            if char in "+-":
                if token:
                    tokens.append((sign, token))
                    token = ""
                sign = 1.0 if char == "+" else -1.0
                continue
            token += char
        for term_sign, body in tokens:
            variable = None
            for index, name in enumerate("xyz"):
                if name in body:
                    variable = index
                    body = body.replace(name, "")
                    break
            body = body.replace("*", "").strip()
            if body in ("",):
                magnitude = 1.0
            elif "/" in body:
                numerator, _, denominator = body.partition("/")
                magnitude = float(numerator) / float(denominator)
            else:
                magnitude = float(body)
            if variable is None:
                translation[row] += term_sign * magnitude
            else:
                rotation[row, variable] += term_sign * magnitude
    return rotation, translation


def constraints(number: int) -> dict:
    """Cell-parameter constraints imposed by the group's crystal system.

    ``length_groups`` / ``angle_groups`` give equality classes (equal indices
    must stay equal); ``angle_fixed`` holds a fixed value or None per angle.
    """
    system = crystal_system(number)
    free_lengths = (0, 1, 2)
    free_angles = (0, 1, 2)
    if system == "Triclinic":
        return {"length_groups": free_lengths, "angle_groups": free_angles, "angle_fixed": (None, None, None)}
    if system == "Monoclinic":
        return {"length_groups": free_lengths, "angle_groups": free_angles, "angle_fixed": (90.0, None, 90.0)}
    if system == "Orthorhombic":
        return {"length_groups": free_lengths, "angle_groups": free_angles, "angle_fixed": (90.0, 90.0, 90.0)}
    if system == "Tetragonal":
        return {"length_groups": (0, 0, 1), "angle_groups": free_angles, "angle_fixed": (90.0, 90.0, 90.0)}
    if system in ("Rhombohedral", "Hexagonal"):
        # _hall_for selects hexagonal axes ("H") for R-centered trigonal groups
        # (146, 148, 155, 160, 161, 166, 167), and primitive trigonal groups
        # always use hexagonal axes; all 25 groups 143-167 therefore require
        # hexagonal cell constraints (a = b, alpha = beta = 90, gamma = 120).
        return {"length_groups": (0, 0, 1), "angle_groups": free_angles, "angle_fixed": (90.0, 90.0, 120.0)}
    return {"length_groups": (0, 0, 0), "angle_groups": free_angles, "angle_fixed": (90.0, 90.0, 90.0)}


def apply_constraints(number: int, lengths, angles) -> tuple[tuple[float, ...], tuple[float, ...]]:
    rules = constraints(number)
    lengths = [float(v) for v in lengths]
    angles = [float(v) for v in angles]

    def _equalise(values, groups):
        for group in set(groups):
            members = [i for i, g in enumerate(groups) if g == group]
            if len(members) > 1:
                mean = sum(values[i] for i in members) / len(members)
                for i in members:
                    values[i] = mean

    _equalise(lengths, rules["length_groups"])
    _equalise(angles, rules["angle_groups"])
    for i, fixed in enumerate(rules["angle_fixed"]):
        if fixed is not None:
            angles[i] = float(fixed)
    return tuple(lengths), tuple(angles)


def generate(au_frac, elements, number: int, tol: float = 1e-5) -> GeneratedCell:
    """Expand an asymmetric unit to the full cell.

    Duplicates are removed per source atom, so an atom on a special position
    keeps exactly its reduced multiplicity.  ``source`` and ``op_index`` give,
    for every generated atom, the asymmetric-unit atom and the operation
    (0-based, matching :func:`operations_for`) that produced it.
    """
    au_frac = np.asarray(au_frac, dtype=float).reshape(-1, 3)
    rotations, translations = operations_for(number)
    out_frac: list[np.ndarray] = []
    out_elements: list[str] = []
    out_source: list[int] = []
    out_op: list[int] = []
    for source_index, (fract, element) in enumerate(zip(au_frac, elements)):
        seen: list[np.ndarray] = []
        for op_index, (rotation, translation) in enumerate(zip(rotations, translations)):
            image = (rotation @ fract + translation) % 1.0
            duplicate = False
            for previous in seen:
                delta = (image - previous + 0.5) % 1.0 - 0.5
                if float(np.max(np.abs(delta))) < tol:
                    duplicate = True
                    break
            if duplicate:
                continue
            seen.append(image)
            out_frac.append(image)
            out_elements.append(element)
            out_source.append(source_index)
            out_op.append(op_index)
    return GeneratedCell(
        frac=np.array(out_frac, dtype=float).reshape(-1, 3),
        elements=out_elements,
        source=np.array(out_source, dtype=int),
        op_index=np.array(out_op, dtype=int),
    )
