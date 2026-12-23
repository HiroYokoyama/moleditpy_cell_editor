"""Space-group data and symmetry generation, backed by spglib's database.

The 230 groups, their standard (International Tables) settings and their
operations are read from spglib at runtime; nothing is hardcoded.  When
spglib is not installed the module degrades to P 1 only.
"""

from __future__ import annotations

import re
from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple, Optional, Sequence

import numpy as np

try:
    import spglib as _spglib
except ImportError:  # pragma: no cover - depends on the environment
    _spglib = None

SPGLIB_AVAILABLE = _spglib is not None

#: Two symmetry images of one atom closer than this (Angstrom) are the same site.
MERGE_TOLERANCE = 0.05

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


@lru_cache(maxsize=None)
def _setting(hall: int):
    """spglib's record of one of its 530 settings."""
    return _spglib.get_spacegroup_type(int(hall))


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
        group_type = _setting(hall)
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


def hall_setting(number: int, hall: Optional[int]) -> Optional[int]:
    """*hall* when it is a setting of group *number* other than the standard one, else None."""
    if hall is None or _spglib is None or not 1 <= int(hall) <= 530:
        return None
    if _setting(hall).number != int(number) or int(hall) == _hall_for(number):
        return None
    return int(hall)


def info_for(number: int, hall: Optional[int] = None) -> SpaceGroupInfo:
    """Symbols and system of a group, in its standard setting unless *hall* names another."""
    number = int(number)
    system = crystal_system(number)
    if _spglib is None:
        if number != 1:
            raise RuntimeError("spglib is required for space groups beyond P 1.")
        return SpaceGroupInfo(1, "P1", "P 1", 1, system)
    hall = hall_setting(number, hall)
    # spglib writes screw axes with subscripts ("P2_1/c"); plain H-M
    # notation, as used in CIF files, drops the underscores ("P21/c").
    if hall is not None:
        group_type = _setting(hall)
        # The symbol alone does not tell origin choices and axes apart.
        full = group_type.international_full.replace("_", "")
        mark = {"1": ":1", "R": ":R"}.get(group_type.choice[:1], "")
        return SpaceGroupInfo(number, _short_symbol(hall) + mark, full + mark, hall, system)
    hall = _hall_for(number)
    group_type = _setting(hall)
    return SpaceGroupInfo(
        number=number,
        symbol=group_type.international_short.replace("_", ""),
        full_symbol=group_type.international_full.replace("_", ""),
        hall_number=hall,
        crystal_system=system,
    )


def number_of_setting(hall: int) -> int:
    return int(_setting(hall).number)


def _short_symbol(hall: int) -> str:
    """The short H-M symbol of one setting, e.g. ``P21/n`` for ``P 1 21/n 1``."""
    text = _setting(hall).international.split("=")[-1].replace("_", "")
    parts = text.split()
    if 3 <= _setting(hall).number <= 15:
        parts = [part for part in parts if part != "1"]
    return "".join(parts)


def space_groups() -> list[SpaceGroupInfo]:
    if _spglib is None:
        return [info_for(1)]
    return [info_for(number) for number in range(1, 231)]


def number_for_symbol(symbol: str) -> Optional[int]:
    """Space-group number for a Hermann-Mauguin symbol, or None."""
    if _plain(symbol) == "p1":
        return 1
    halls = settings_for_symbol(symbol)
    return number_of_setting(halls[0]) if halls else None


def _plain(symbol: str) -> str:
    return re.sub(r"[\s_]", "", str(symbol)).lower()


def _standard_first(halls) -> list[int]:
    return sorted(halls, key=lambda hall: (hall != _hall_for(_setting(hall).number), hall))


def settings_for_number(number: int) -> list[int]:
    """Hall numbers of every setting of a group, the standard one first."""
    if _spglib is None:
        return []
    return _standard_first(h for h in range(1, 531) if _setting(h).number == int(number))


def settings_for_hall_symbol(symbol: str) -> list[int]:
    if _spglib is None:
        return []
    wanted = _plain(symbol)
    return [h for h in range(1, 531) if _plain(_setting(h).hall_symbol) == wanted]


def settings_for_symbol(symbol: str) -> list[int]:
    """Hall numbers of the settings a Hermann-Mauguin symbol can mean, the standard one first.

    ``:1``, ``:2``, ``:H`` and ``:R`` (or a last `` S``, `` Z``, `` H``, `` R``) pick the
    origin choice or the axes, as databases write them.
    """
    if _spglib is None:
        return []
    text = str(symbol).strip()
    choice = ""
    marked = re.search(r"(?::\s*([12HRSZ])|\s([HRSZ]))$", text, re.IGNORECASE)
    if marked:
        choice = (marked.group(1) or marked.group(2)).upper()
        choice = {"S": "1", "Z": "2"}.get(choice, choice)
        text = text[: marked.start()]
    wanted = _plain(text)
    halls = []
    for hall in range(1, 531):
        group_type = _setting(hall)
        names = {_plain(group_type.international_full), _plain(_short_symbol(hall))}
        if hall == _hall_for(group_type.number):
            names.add(_plain(group_type.international_short))
        if wanted in names and (not choice or group_type.choice.startswith(choice)):
            halls.append(hall)
    return _standard_first(halls)


def fits_cell(hall: int, lengths, angles, tol: float = 0.01) -> bool:
    """True when the setting's rotations leave a cell of this shape as it is."""
    cosines = np.cos(np.radians(np.asarray(angles, dtype=float)))
    a, b, c = (float(v) for v in lengths)
    metric = np.array(
        [
            [a * a, a * b * cosines[2], a * c * cosines[1]],
            [a * b * cosines[2], b * b, b * c * cosines[0]],
            [a * c * cosines[1], b * c * cosines[0], c * c],
        ]
    )
    rotations, _translations = _database_operations(hall)
    turned = np.einsum("oji,jk,okl->oil", rotations, metric, rotations)
    scale = np.array([a, b, c])
    return bool((np.abs(turned - metric) <= tol * np.outer(scale, scale)).all())


@lru_cache(maxsize=None)
def _database_operations(hall: int) -> tuple[np.ndarray, np.ndarray]:
    data = _spglib.get_symmetry_from_database(int(hall))
    return np.asarray(data["rotations"], dtype=int), np.asarray(data["translations"], dtype=float)


def setting_for_operations(rotations, translations, tol: float = 5e-3) -> Optional[int]:
    """The Hall number whose operations are exactly these, in any order, or None.

    *tol* takes up translations a file rounds (0.333 for 1/3); the fractions of
    different settings are at least 1/24 apart.
    """
    if _spglib is None:
        return None
    rotations = np.rint(np.asarray(rotations, dtype=float)).astype(int).reshape(-1, 3, 3)
    translations = np.asarray(translations, dtype=float).reshape(-1, 3)

    def _same(r1, t1, r2, t2):
        delta = t1[:, None, :] - t2[None, :, :]
        delta -= np.round(delta)
        return (r1[:, None] == r2[None, :]).all(axis=(2, 3)) & (np.abs(delta) < tol).all(axis=2)

    # An operation listed twice counts once.
    first = _same(rotations, translations, rotations, translations).argmax(axis=1)
    keep = first == np.arange(len(first))
    rotations, translations = rotations[keep], translations[keep]
    for hall in _standard_first(range(1, 531)):
        known_r, known_t = _database_operations(hall)
        if len(known_r) == len(rotations) and _same(
            rotations, translations, known_r, known_t
        ).any(axis=1).all():
            return hall
    return None


def operations_for(number: int, hall: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
    """(rotations (n,3,3) int, translations (n,3) float) in fractional terms.

    The identity comes first.  *hall* picks a setting other than the standard one.
    """
    number = int(number)
    if number == 1:
        return np.eye(3, dtype=int)[None, :, :], np.zeros((1, 3))
    rotations, translations = _database_operations(hall_setting(number, hall) or _hall_for(number))
    return rotations.copy(), translations.copy()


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


def operations_as_xyz(number: int, hall: Optional[int] = None) -> list[str]:
    rotations, translations = operations_for(number, hall)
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


def constraints(number: int, hall: Optional[int] = None) -> dict:
    """Cell-parameter constraints imposed by the group's crystal system.

    *hall* names a setting other than the standard one; it moves the unique
    axis of a monoclinic cell and allows rhombohedral axes.

    ``length_groups`` / ``angle_groups`` give equality classes (equal indices
    must stay equal); ``angle_fixed`` holds a fixed value or None per angle.
    """
    system = crystal_system(number)
    hall = hall_setting(number, hall)
    choice = _setting(hall).choice.lstrip("-") if hall is not None else ""
    free_lengths = (0, 1, 2)
    free_angles = (0, 1, 2)
    if system == "Triclinic":
        return {"length_groups": free_lengths, "angle_groups": free_angles, "angle_fixed": (None, None, None)}
    if system == "Monoclinic":
        unique = "abc".index(choice[0]) if choice else 1
        fixed = tuple(None if axis == unique else 90.0 for axis in range(3))
        return {"length_groups": free_lengths, "angle_groups": free_angles, "angle_fixed": fixed}
    if system == "Orthorhombic":
        return {"length_groups": free_lengths, "angle_groups": free_angles, "angle_fixed": (90.0, 90.0, 90.0)}
    if system == "Tetragonal":
        return {"length_groups": (0, 0, 1), "angle_groups": free_angles, "angle_fixed": (90.0, 90.0, 90.0)}
    if choice == "R":
        return {"length_groups": (0, 0, 0), "angle_groups": (0, 0, 0), "angle_fixed": (None, None, None)}
    if system in ("Rhombohedral", "Hexagonal"):
        # _hall_for selects hexagonal axes ("H") for R-centered trigonal groups
        # (146, 148, 155, 160, 161, 166, 167), and primitive trigonal groups
        # always use hexagonal axes; all 25 groups 143-167 therefore require
        # hexagonal cell constraints (a = b, alpha = beta = 90, gamma = 120).
        return {"length_groups": (0, 0, 1), "angle_groups": free_angles, "angle_fixed": (90.0, 90.0, 120.0)}
    return {"length_groups": (0, 0, 0), "angle_groups": free_angles, "angle_fixed": (90.0, 90.0, 90.0)}


def apply_constraints(
    number: int, lengths, angles, hall: Optional[int] = None
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    rules = constraints(number, hall)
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


def _site(fract, rotations, translations, cell, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """(position, mask of the operations that leave it in place).

    A coordinate that a file rounds (0.3333 for 1/3) misses its special position
    by a little, and the operations that should leave it in place return images
    next to it.  Their mean is the special position itself.
    """
    site = np.asarray(fract, dtype=float)
    fixing = np.zeros(len(rotations), dtype=bool)
    for _round in range(5):
        shift = rotations @ site + translations - site
        shift -= np.round(shift)
        near = np.linalg.norm(shift @ cell, axis=1) < tol
        near[0] = True  # the identity
        if np.array_equal(near, fixing):
            break
        fixing = near
        site = site + shift[near].mean(axis=0)
    return site, fixing


def generate(
    au_frac,
    elements,
    number: int,
    tol: Optional[float] = None,
    cell=None,
    hall: Optional[int] = None,
    molecules: Optional[Sequence[Sequence[int]]] = None,
) -> GeneratedCell:
    """Expand an asymmetric unit to the full cell.

    Duplicates are removed per source atom, so an atom on a special position
    keeps exactly its reduced multiplicity and two atoms that a disordered
    site puts next to each other stay two.  With *cell* the images are
    compared in Angstrom (*tol* defaults to MERGE_TOLERANCE); without it, in
    fractions.  ``source`` and ``op_index`` give, for every generated atom, the
    asymmetric-unit atom and the operation (0-based, matching
    :func:`operations_for`) that produced it.

    The atoms of the asymmetric unit stay where they are, also outside the
    cell.  The copies are moved by whole cells so that the centre of each
    molecule of *molecules* (index lists; default: every atom for itself) lies
    in the cell, which keeps the copies of a whole molecule whole.
    """
    return expand(au_frac, elements, operations_for(number, hall), tol, cell, molecules)


def expand(
    au_frac, elements, operations, tol: Optional[float] = None, cell=None, molecules=None
) -> GeneratedCell:
    """:func:`generate` with a (rotations, translations) list, the identity first."""
    au_frac = np.asarray(au_frac, dtype=float).reshape(-1, 3)
    elements = list(elements)
    rotations, translations = operations
    count = len(au_frac)
    if len(rotations) == 1:
        return GeneratedCell(au_frac.copy(), elements, np.arange(count), np.zeros(count, dtype=int))
    if tol is None:
        tol = 1e-5 if cell is None else MERGE_TOLERANCE
    cell = np.eye(3) if cell is None else np.asarray(cell, dtype=float)

    sites = [_site(fract, rotations, translations, cell, tol) for fract in au_frac]
    placed = np.array([rotations @ site + translations for site, _ in sites]).reshape(count, -1, 3)
    for members in [[i] for i in range(count)] if molecules is None else molecules:
        centres = placed[list(members), 1:].mean(axis=0)
        placed[list(members), 1:] -= np.floor(centres + 1e-6)

    out_frac: list[np.ndarray] = []
    out_elements: list[str] = []
    out_source: list[int] = []
    out_op: list[int] = []
    for source_index, (images, (_site_frac, fixing)) in enumerate(zip(placed, sites)):
        kept = range(len(images))
        if fixing.sum() > 1:
            delta = images[:, None, :] - images[None, :, :]
            delta -= np.round(delta)
            same = np.linalg.norm(delta @ cell, axis=2) < tol
            kept, covered = [], np.zeros(len(images), dtype=bool)
            for op_index in range(len(images)):
                if covered[op_index]:
                    continue
                kept.append(op_index)
                # Copies of a molecule can put one site on opposite faces of
                # the cell: show the one inside.
                group = np.nonzero(same[op_index] & ~covered)[0]
                inside = ((images[group] > -1e-6) & (images[group] < 1.0 - 1e-6)).all(axis=1)
                if op_index and inside.any():
                    images[op_index] = images[group[inside.argmax()]]
                covered[group] = True
        for op_index in kept:
            out_frac.append(images[op_index])
            out_elements.append(elements[source_index])
            out_source.append(source_index)
            out_op.append(op_index)
    return GeneratedCell(
        frac=np.array(out_frac, dtype=float).reshape(-1, 3),
        elements=out_elements,
        source=np.array(out_source, dtype=int),
        op_index=np.array(out_op, dtype=int),
    )
