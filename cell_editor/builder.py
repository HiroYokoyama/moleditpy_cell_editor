"""Qt-free tools for building cells: prototypes, symmetry, slabs, supercells, formats.

Every builder returns a :class:`Structure` -- elements, fractional positions
of the asymmetric unit, the cell (rows, Angstrom) and a space-group number --
which :meth:`cell_editor.model.EditorModel.replace` loads as one undoable step.
Space groups use the same standard settings as :mod:`cell_editor.symmetry`
(origin choice 2, hexagonal axes), so a prototype's Wyckoff positions are
those of the International Tables in that setting.
"""

from __future__ import annotations

from math import gcd
from typing import NamedTuple, Optional, Sequence

import numpy as np

from . import geometry, symmetry

try:  # spglib is optional; symmetry finding needs it
    import spglib as _spglib
except ImportError:  # pragma: no cover - exercised only without spglib
    _spglib = None


class Structure(NamedTuple):
    elements: list
    frac: np.ndarray  # asymmetric unit, fractional
    cell: np.ndarray  # rows, Angstrom
    space_group: int
    note: str = ""
    #: For every atom the atom of the full cell it was made from, where known.
    source: Optional[Sequence[int]] = None


# ---------------------------------------------------------------------------
# Prototypes


class Prototype(NamedTuple):
    name: str
    space_group: int
    #: (slot, fractional position); "u" in a position is the free parameter.
    sites: tuple
    elements: tuple  # default element of each slot A, B, C
    a: float
    c_over_a: Optional[float] = None  # hexagonal / tetragonal; None = cubic
    u: Optional[float] = None
    layer: bool = False  # a 2D layer: c is the layer spacing (vacuum)
    atoms: int = 0  # atoms in the full cell, checked by the tests


PROTOTYPES = (
    Prototype(
        "Simple cubic (alpha-Po)", 221, (("A", (0, 0, 0)),), ("Po",), 3.359, atoms=1
    ),
    Prototype("fcc (Cu)", 225, (("A", (0, 0, 0)),), ("Cu",), 3.615, atoms=4),
    Prototype("bcc (Fe)", 229, (("A", (0, 0, 0)),), ("Fe",), 2.866, atoms=2),
    Prototype(
        "hcp (Mg)", 194, (("A", (1 / 3, 2 / 3, 1 / 4)),), ("Mg",), 3.209, 1.624, atoms=2
    ),
    Prototype(
        "Diamond (Si)", 227, (("A", (1 / 8, 1 / 8, 1 / 8)),), ("Si",), 5.431, atoms=8
    ),
    Prototype(
        "Rocksalt (NaCl)",
        225,
        (("A", (0, 0, 0)), ("B", (0.5, 0.5, 0.5))),
        ("Na", "Cl"),
        5.640,
        atoms=8,
    ),
    Prototype(
        "Zincblende (ZnS)",
        216,
        (("A", (0, 0, 0)), ("B", (0.25, 0.25, 0.25))),
        ("Zn", "S"),
        5.409,
        atoms=8,
    ),
    Prototype(
        "Cesium chloride (CsCl)",
        221,
        (("A", (0, 0, 0)), ("B", (0.5, 0.5, 0.5))),
        ("Cs", "Cl"),
        4.123,
        atoms=2,
    ),
    Prototype(
        "Fluorite (CaF2)",
        225,
        (("A", (0, 0, 0)), ("B", (0.25, 0.25, 0.25))),
        ("Ca", "F"),
        5.463,
        atoms=12,
    ),
    Prototype(
        "Wurtzite (ZnO)",
        186,
        (("A", (1 / 3, 2 / 3, 0)), ("B", (1 / 3, 2 / 3, "u"))),
        ("Zn", "O"),
        3.250,
        1.602,
        0.382,
        atoms=4,
    ),
    Prototype(
        "Perovskite (SrTiO3)",
        221,
        (("A", (0, 0, 0)), ("B", (0.5, 0.5, 0.5)), ("C", (0.5, 0.5, 0))),
        ("Sr", "Ti", "O"),
        3.905,
        atoms=5,
    ),
    Prototype(
        "Rutile (TiO2)",
        136,
        (("A", (0, 0, 0)), ("B", ("u", "u", 0))),
        ("Ti", "O"),
        4.594,
        0.644,
        0.305,
        atoms=6,
    ),
    Prototype(
        "Graphene (hexagonal layer)",
        191,
        (("A", (1 / 3, 2 / 3, 0.5)),),
        ("C",),
        2.46,
        None,
        layer=True,
        atoms=2,
    ),
    Prototype(
        "h-BN (hexagonal layer)",
        187,
        (("A", (1 / 3, 2 / 3, 0.5)), ("B", (2 / 3, 1 / 3, 0.5))),
        ("B", "N"),
        2.504,
        None,
        layer=True,
        atoms=2,
    ),
)


def prototype(name: str) -> Prototype:
    for proto in PROTOTYPES:
        if proto.name == name:
            return proto
    raise ValueError(f"Unknown prototype: {name}")


def _is_hexagonal(number: int) -> bool:
    return 143 <= number <= 194


def build_prototype(
    name: str,
    elements: Sequence[str],
    a: float,
    c: Optional[float] = None,
    u: Optional[float] = None,
) -> Structure:
    """The asymmetric unit of a prototype with the given elements and lattice.

    *c* is the c axis of hexagonal and tetragonal prototypes (default a times
    the prototype's c/a) or the layer spacing of a 2D layer (default 15 A);
    *u* the free coordinate where there is one.
    """
    proto = prototype(name)
    if a <= 0:
        raise ValueError("The lattice parameter a must be positive.")
    slots = {}
    for slot, default in zip("ABC", proto.elements):
        slots[slot] = default
    for slot, element in zip("ABC", elements):
        if element and str(element).strip():
            symbol = geometry.normalize_symbol(str(element).strip())
            if not geometry.is_valid_element(symbol):
                raise ValueError(f"Unknown element: {element}")
            slots[slot] = symbol
    if proto.layer:
        c = 15.0 if c is None else c
    elif proto.c_over_a is not None:
        c = a * proto.c_over_a if c is None else c
    else:
        c = a
    if c <= 0:
        raise ValueError("The lattice parameter c must be positive.")
    u = proto.u if u is None else u
    gamma = 120.0 if _is_hexagonal(proto.space_group) else 90.0
    cell = geometry.cellpar_to_cell((a, a, c), (90.0, 90.0, gamma))
    out_elements, frac = [], []
    for slot, position in proto.sites:
        out_elements.append(slots[slot])
        frac.append([float(u) if v == "u" else float(v) for v in position])
    return Structure(
        out_elements, np.array(frac, dtype=float), cell, proto.space_group, proto.name
    )


# ---------------------------------------------------------------------------
# Symmetry


def _require_spglib() -> None:
    if _spglib is None:
        raise RuntimeError("Finding symmetry needs spglib (pip install spglib).")


def _spg_cell(cell, frac, elements):
    numbers = [geometry.atomic_number(e) for e in elements]
    return (np.asarray(cell, dtype=float), np.asarray(frac, dtype=float), numbers)


def _attr(dataset, key):
    value = getattr(dataset, key, None)
    if value is None and isinstance(dataset, dict):
        value = dataset.get(key)
    return value


def _symbol(number: int) -> str:
    return geometry.atomic_symbol(number)


def find_symmetry(cell, frac, elements, symprec: float = 1e-3) -> Structure:
    """The space group of a full cell and its asymmetric unit in the standard cell.

    The structure is standardized (conventional cell, idealized to the group)
    and reduced to one atom per orbit, in the setting the editor uses, so the
    editor regenerates the same full cell.
    """
    _require_spglib()
    if len(elements) == 0:
        raise ValueError("No atoms to find the symmetry of.")
    dataset = _spglib.get_symmetry_dataset(
        _spg_cell(cell, frac, elements), symprec=symprec
    )
    if dataset is None:
        raise ValueError(
            "spglib could not determine the symmetry (try a larger tolerance)."
        )
    number = int(_attr(dataset, "number"))
    hall = symmetry.info_for(number).hall_number
    dataset = _spglib.get_symmetry_dataset(
        _spg_cell(cell, frac, elements), symprec=symprec, hall_number=hall
    )
    std_lattice = np.asarray(_attr(dataset, "std_lattice"), dtype=float)
    std_positions = np.asarray(_attr(dataset, "std_positions"), dtype=float) % 1.0
    std_types = [int(t) for t in _attr(dataset, "std_types")]
    std = _spglib.get_symmetry_dataset(
        (std_lattice, std_positions, std_types), symprec=symprec, hall_number=hall
    )
    equivalent = [int(v) for v in _attr(std, "equivalent_atoms")]
    reps = sorted(set(equivalent))
    au_frac = std_positions[reps]
    au_elements = [_symbol(std_types[i]) for i in reps]
    lengths, angles = geometry.cell_to_cellpar(std_lattice)
    lengths, angles = symmetry.apply_constraints(number, lengths, angles)
    new_cell = geometry.cellpar_to_cell(lengths, angles)
    generated = symmetry.generate(
        au_frac, au_elements, number, tol=max(symprec, symmetry.MERGE_TOLERANCE), cell=new_cell
    )
    if len(generated.elements) != len(std_types):
        raise ValueError(
            f"Space group {number} found, but its asymmetric unit regenerates "
            f"{len(generated.elements)} atoms instead of {len(std_types)}."
        )
    info = symmetry.info_for(number)
    return Structure(
        au_elements, au_frac, new_cell, number, f"{info.symbol} (No. {number})"
    )


def primitive_cell(cell, frac, elements, symprec: float = 1e-3) -> Structure:
    """The primitive cell of a full cell, in P 1."""
    _require_spglib()
    found = _spglib.standardize_cell(
        _spg_cell(cell, frac, elements),
        to_primitive=True,
        no_idealize=False,
        symprec=symprec,
    )
    if found is None:
        raise ValueError("spglib could not find the primitive cell.")
    lattice, positions, numbers = found
    return _p1(lattice, positions, [_symbol(int(n)) for n in numbers], "primitive cell")


def niggli_cell(cell, frac, elements) -> Structure:
    """The Niggli-reduced cell of a full cell, in P 1, with the same atoms."""
    _require_spglib()
    reduced = _spglib.niggli_reduce(np.asarray(cell, dtype=float))
    if reduced is None:
        raise ValueError("spglib could not reduce this cell.")
    cart = geometry.fractional_to_cartesian(frac, cell)
    new_frac = geometry.wrap_fractional(geometry.cartesian_to_fractional(cart, reduced))
    return _p1(reduced, new_frac, list(elements), "Niggli-reduced cell", range(len(elements)))


def _p1(lattice, frac, elements, note, source=None) -> Structure:
    """A P 1 structure in the editor's orientation (a along x, b in the xy plane).

    That orientation is right-handed.  The vectors of a left-handed cell are
    reversed with the coordinates; keeping the coordinates would give the
    mirror image of the structure.
    """
    lengths, angles = geometry.cell_to_cellpar(lattice)
    cell = geometry.cellpar_to_cell(lengths, angles)
    frac = np.asarray(frac, dtype=float).reshape(-1, 3)
    if np.linalg.det(np.asarray(lattice, dtype=float)) < 0:
        frac = 1.0 - frac
        note += ", cell vectors reversed (they were left-handed)"
    return Structure(list(elements), frac, cell, 1, note, source)


# ---------------------------------------------------------------------------
# Supercells, slabs, vacuum


def matrix_supercell(cell, frac, elements, matrix) -> Structure:
    """The supercell whose vectors are the rows of *matrix* (integers) times the cell.

    Holds |det| copies of the atoms, in P 1.
    """
    p = np.asarray(matrix, dtype=float).reshape(3, 3)
    if not np.allclose(p, np.round(p)):
        raise ValueError("The supercell matrix must hold integers.")
    p = np.round(p)
    tol = 1e-6
    det = int(round(np.linalg.det(p)))
    if det == 0:
        raise ValueError("The supercell matrix is singular (determinant 0).")
    frac = np.asarray(frac, dtype=float).reshape(-1, 3)
    frac = frac - np.floor(frac + tol)
    inverse = np.linalg.inv(p)
    corners = (
        np.array(
            [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=float
        )
        @ p
    )
    low = np.floor(corners.min(axis=0)).astype(int)
    high = np.ceil(corners.max(axis=0)).astype(int)
    out_elements, out_frac, source = [], [], []
    for i in range(low[0], high[0] + 1):
        for j in range(low[1], high[1] + 1):
            for k in range(low[2], high[2] + 1):
                shifted = (frac + np.array([i, j, k], dtype=float)) @ inverse
                # Each periodic image belongs to exactly one cell: the one its
                # position, nudged by the tolerance, floors to.
                inside = np.all(np.floor(shifted + tol) == 0, axis=1)
                for index in np.nonzero(inside)[0]:
                    out_elements.append(elements[index])
                    source.append(int(index))
                    out_frac.append(np.clip(shifted[index], 0.0, None))
    expected = len(elements) * abs(det)
    if len(out_elements) != expected:
        raise ValueError(
            f"Supercell holds {len(out_elements)} atoms, expected {expected}; "
            "atoms may sit on the cell boundary."
        )
    return _p1(
        p @ np.asarray(cell, dtype=float),
        out_frac,
        out_elements,
        f"supercell (det {det})",
        source,
    )


def _ext_gcd(a: int, b: int) -> tuple[int, int]:
    if b == 0:
        return 1, 0
    if a % b == 0:
        return 0, 1
    x, y = _ext_gcd(b, a % b)
    return y, x - y * (a // b)


def surface_basis(cell, hkl) -> np.ndarray:
    """Integer rows (c1, c2, c3): c1, c2 span the (hkl) plane, det = +-1.

    The construction of Sun and Ceder, Surf. Sci. 617, 53 (2013), as in ASE's
    general surface builder: the in-plane vectors are as short and as close to
    orthogonal as the lattice allows.
    """
    h, k, l = (int(v) for v in hkl)
    if (h, k, l) == (0, 0, 0):
        raise ValueError("Miller indices cannot all be zero.")
    zeros = [v == 0 for v in (h, k, l)]
    if sum(zeros) == 2:
        if not zeros[0]:
            return np.array([(0, 1, 0), (0, 0, 1), (1, 0, 0)])
        if not zeros[1]:
            return np.array([(0, 0, 1), (1, 0, 0), (0, 1, 0)])
        return np.array([(1, 0, 0), (0, 1, 0), (0, 0, 1)])
    a1, a2, a3 = np.asarray(cell, dtype=float)
    p, q = _ext_gcd(k, l)
    k1 = np.dot(p * (k * a1 - h * a2) + q * (l * a1 - h * a3), l * a2 - k * a3)
    k2 = np.dot(l * (k * a1 - h * a2) - k * (l * a1 - h * a3), l * a2 - k * a3)
    if abs(k2) > 1e-10:
        i = -int(round(k1 / k2))
        p, q = p + i * l, q - i * k
    a, b = _ext_gcd(p * k + q * l, h)
    c1 = (p * k + q * l, -p * h, -q * h)
    c2 = tuple(np.array((0, l, -k)) // abs(gcd(l, k)))
    c3 = (b, a * p, a * q)
    return np.array([c1, c2, c3], dtype=int)


def slab(cell, frac, elements, hkl, layers: int, vacuum: float) -> Structure:
    """A (hkl) slab of *layers* repeats of the plane's cell, with *vacuum* A between images.

    c is made perpendicular to the surface; the slab is centred in it. The
    surface is the one through the atoms as they sit, so shift them first
    (Structure Control) to choose a termination.
    """
    if layers < 1:
        raise ValueError("A slab needs at least one layer.")
    if vacuum < 0:
        raise ValueError("Vacuum cannot be negative.")
    cell = np.asarray(cell, dtype=float)
    frac = np.asarray(frac, dtype=float).reshape(-1, 3)
    label = tuple(int(v) for v in hkl)
    count = len(elements)
    cell, frac, elements, hkl = _primitive_for_slab(cell, frac, list(elements), label)
    # The primitive cell comes back from spglib with its own atoms.
    source = np.tile(np.arange(count), int(layers)) if len(elements) == count else None
    basis = surface_basis(cell, hkl)
    scaled = np.linalg.solve(basis.T.astype(float), frac.T).T
    scaled -= np.floor(scaled + 1e-10)
    new_cell = basis @ cell
    cart = scaled @ new_cell
    out_cart, out_elements = [], []
    for n in range(int(layers)):
        out_cart.append(cart + n * new_cell[2])
        out_elements.extend(elements)
    cart = np.vstack(out_cart)
    a1, a2, a3 = new_cell
    normal = np.cross(a1, a2)
    normal /= np.linalg.norm(normal)
    a3 = normal * np.dot(a3, normal) * layers
    if np.dot(a3, normal) < 0:
        a3 = -a3
    heights = cart @ normal
    thickness = float(heights.max() - heights.min()) if len(heights) else 0.0
    length = thickness + float(vacuum)
    if length < 1e-6:
        length = float(np.linalg.norm(a3))
    a3 = normal * length
    shift = normal * (length / 2.0 - (heights.max() + heights.min()) / 2.0)
    slab_cell = np.array([a1, a2, a3])
    slab_frac = geometry.cartesian_to_fractional(cart + shift, slab_cell)
    slab_frac[:, :2] %= 1.0
    h, k, l = label
    return _p1(slab_cell, slab_frac, out_elements, f"({h}{k}{l}) slab, {layers} layers", source)


def _primitive_for_slab(cell, frac, elements, hkl):
    """The primitive cell and the Miller indices in its basis.

    A centred cell's (hkl) plane cell is larger than the surface needs; the
    primitive cell gives the smallest one. Indices transform with the basis:
    h'_j = sum_k M_jk h_k where the primitive vectors are a'_j = sum_k M_jk a_k.
    """
    if _spglib is None:
        return cell, frac, elements, hkl
    found = _spglib.standardize_cell(
        _spg_cell(cell, frac, elements),
        to_primitive=True,
        no_idealize=True,
        symprec=1e-3,
    )
    if found is None or len(found[2]) >= len(elements):
        return cell, frac, elements, hkl
    lattice = np.asarray(found[0], dtype=float)
    transform = lattice @ np.linalg.inv(cell)
    raw = transform @ np.asarray(hkl, dtype=float)
    for scale in range(1, 13):
        scaled = raw * scale
        if np.allclose(scaled, np.round(scaled), atol=1e-6):
            ints = [int(round(v)) for v in scaled]
            break
    else:
        return cell, frac, elements, hkl
    divisor = 0
    for value in ints:
        divisor = gcd(divisor, abs(value))
    ints = [v // divisor for v in ints]
    return (
        lattice,
        np.asarray(found[1], dtype=float),
        [_symbol(int(n)) for n in found[2]],
        tuple(ints),
    )


def add_vacuum(
    cell, frac, elements, axis: int, vacuum: float, centre: bool = True
) -> Structure:
    """Lengthen cell vector *axis* so *vacuum* A separate the atoms from their images.

    The gap is measured perpendicular to the other two vectors; Cartesian
    positions are kept, or centred along the axis when *centre*.  A layer that
    crosses the cell boundary is put together first.
    """
    cell = np.asarray(cell, dtype=float).copy()
    frac = _cut_at_largest_gap(np.asarray(frac, dtype=float).reshape(-1, 3), axis)
    cart = geometry.fractional_to_cartesian(frac, cell)
    j, k = [i for i in range(3) if i != axis]
    normal = np.cross(cell[j], cell[k])
    normal /= np.linalg.norm(normal)
    if np.dot(normal, cell[axis]) < 0:
        normal = -normal
    heights = cart @ normal
    extent = float(heights.max() - heights.min()) if len(heights) else 0.0
    height = extent + float(vacuum)
    if height <= 0:
        raise ValueError("The cell would have no height along that axis.")
    direction = cell[axis] / np.linalg.norm(cell[axis])
    cell[axis] = direction * (height / float(np.dot(direction, normal)))
    if centre and len(heights):
        mid = (heights.max() + heights.min()) / 2.0
        cart = cart + direction * (
            (height / 2.0 - mid) / float(np.dot(direction, normal))
        )
    out = geometry.cartesian_to_fractional(cart, cell)
    return _p1(cell, out, list(elements), f"{vacuum:g} A vacuum along {'abc'[axis]}", range(len(elements)))


def _cut_at_largest_gap(frac, axis: int) -> np.ndarray:
    """*frac* with whole cells added along *axis* so that the largest empty gap is outside.

    Atoms that already span less, or more than one cell (a long molecule), stay.
    """
    if len(frac) < 2:
        return frac
    along = frac[:, axis]
    span = float(along.max() - along.min())
    wrapped = along % 1.0
    levels = np.sort(wrapped)
    gaps = np.append(levels[1:], levels[0] + 1.0) - levels
    widest = int(np.argmax(gaps))
    if span >= 1.0 or 1.0 - gaps[widest] > span - 1e-6:
        return frac
    first = levels[(widest + 1) % len(levels)]
    moved = frac.copy()
    moved[:, axis] = wrapped + (wrapped < first - 1e-12)
    return moved


# ---------------------------------------------------------------------------
# Cell information


_PAULING = dict(
    zip(
        "H Li Be B C N O F Na Mg Al Si P S Cl K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se "
        "Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm "
        "Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac "
        "Th Pa U Np Pu".split(),
        (
            2.20,
            0.98,
            1.57,
            2.04,
            2.55,
            3.04,
            3.44,
            3.98,
            0.93,
            1.31,
            1.61,
            1.90,
            2.19,
            2.58,
            3.16,
            0.82,
            1.00,
            1.36,
            1.54,
            1.63,
            1.66,
            1.55,
            1.83,
            1.88,
            1.91,
            1.90,
            1.65,
            1.81,
            2.01,
            2.18,
            2.55,
            2.96,
            3.00,
            0.82,
            0.95,
            1.22,
            1.33,
            1.60,
            2.16,
            1.90,
            2.20,
            2.28,
            2.20,
            1.93,
            1.69,
            1.78,
            1.96,
            2.05,
            2.10,
            2.66,
            2.60,
            0.79,
            0.89,
            1.10,
            1.12,
            1.13,
            1.14,
            1.13,
            1.17,
            1.20,
            1.20,
            1.10,
            1.22,
            1.23,
            1.24,
            1.25,
            1.10,
            1.27,
            1.30,
            1.50,
            2.36,
            1.90,
            2.20,
            2.20,
            2.28,
            2.54,
            2.00,
            1.62,
            2.33,
            2.02,
            2.00,
            2.20,
            2.20,
            0.70,
            0.90,
            1.10,
            1.30,
            1.50,
            1.38,
            1.36,
            1.28,
        ),
    )
)  # Pauling electronegativities; elements without one sort last


def formula(elements: Sequence[str]) -> tuple[str, int]:
    """(reduced formula, Z = formula units in the cell).

    Carbon compounds use Hill order; others put the most electropositive
    element first (NaCl, TiO2, SrTiO3).
    """
    counts: dict[str, int] = {}
    for element in elements:
        counts[element] = counts.get(element, 0) + 1
    if not counts:
        return "", 0
    z = 0
    for value in counts.values():
        z = gcd(z, value)
    if "C" in counts:  # Hill order for carbon compounds
        order = (
            ["C"]
            + (["H"] if "H" in counts else [])
            + sorted(e for e in counts if e not in ("C", "H"))
        )
    else:  # inorganic convention: most electropositive first
        order = sorted(counts, key=lambda e: (_PAULING.get(e, 5.0), e))
    text = "".join(f"{e}{counts[e] // z if counts[e] // z > 1 else ''}" for e in order)
    return text, z


def cell_info(cell, elements: Sequence[str]) -> dict:
    """Formula, Z, volume (A^3) and density (g/cm^3) of a full cell."""
    volume = abs(float(np.linalg.det(np.asarray(cell, dtype=float))))
    mass = sum(geometry.atomic_mass(e) for e in elements)
    text, z = formula(elements)
    density = mass / volume * 1.66053906660 if volume > 0 else 0.0
    return {
        "formula": text,
        "z": z,
        "volume": volume,
        "density": density,
        "atoms": len(elements),
    }


# ---------------------------------------------------------------------------
# File formats (full cell, P 1)


def _species_order(elements):
    order = []
    for element in elements:
        if element not in order:
            order.append(element)
    return order


def write_poscar(cell, frac, elements, comment: str = "structure") -> str:
    """VASP 5 POSCAR, direct coordinates, atoms grouped by element."""
    frac = np.asarray(frac, dtype=float).reshape(-1, 3)
    order = _species_order(elements)
    lines = [comment.replace("\n", " ") or "structure", "1.0"]
    lines += [
        "  " + "  ".join(f"{v:16.10f}" for v in row)
        for row in np.asarray(cell, dtype=float)
    ]
    lines.append("  " + "  ".join(order))
    lines.append("  " + "  ".join(str(elements.count(e)) for e in order))
    lines.append("Direct")
    for element in order:
        for f, el in zip(frac, elements):
            if el == element:
                lines.append("  " + "  ".join(f"{v:14.10f}" for v in f) + f"  {el}")
    return "\n".join(lines) + "\n"


def _poscar_scale(line: str) -> np.ndarray:
    """The one or three numbers line 2 starts with; the rest is a comment."""
    values = []
    for word in line.split()[:3]:
        try:
            values.append(float(word))
        except ValueError:
            break
    if not values:
        raise ValueError("No scale factor on line 2.")
    if len(values) < 3:
        values = values[:1]
    elif min(values) <= 0:
        raise ValueError("Three scale factors on line 2 must all be positive.")
    if values[0] == 0:
        raise ValueError("The scale factor on line 2 is zero.")
    return np.array(values)


def read_poscar(text: str) -> Structure:
    """A VASP 5 POSCAR / CONTCAR (element names on line 6) as a P 1 structure.

    Line 2 holds one scale factor, minus the cell volume, or three factors
    for x, y and z.  It applies to the vectors and to Cartesian positions.
    """
    lines = [line.strip() for line in text.splitlines()]
    if len(lines) < 8:
        raise ValueError("Too short for a POSCAR file.")
    scale = _poscar_scale(lines[1])
    cell = np.array([[float(v) for v in lines[i].split()[:3]] for i in (2, 3, 4)])
    if len(scale) == 1 and scale[0] < 0:  # a negative scale is the volume
        scale = (abs(scale) / abs(np.linalg.det(cell))) ** (1.0 / 3.0)
    cell = cell * scale
    names = lines[5].split()
    if not names or any(
        not n.replace("/", "").replace("_", "").isalpha() for n in names
    ):
        raise ValueError(
            "No element names on line 6 (VASP 4 format); add them to read the file."
        )
    names = [geometry.normalize_symbol(n.split("/")[0].split("_")[0]) for n in names]
    counts = [int(v) for v in lines[6].split()]
    index = 7
    if lines[index][:1].lower() == "s":  # Selective dynamics
        index += 1
    cartesian = lines[index][:1].lower() in ("c", "k")
    index += 1
    elements = [n for n, c in zip(names, counts) for _ in range(c)]
    rows = []
    for line in lines[index : index + len(elements)]:
        rows.append([float(v) for v in line.split()[:3]])
    if len(rows) != len(elements):
        raise ValueError("Fewer positions than the element counts say.")
    positions = np.array(rows, dtype=float)
    if cartesian:
        frac = geometry.cartesian_to_fractional(positions * scale, cell)
    else:
        frac = positions
    return _p1(cell, frac, elements, lines[0] or "POSCAR")


def write_qe(cell, frac, elements) -> str:
    """Quantum ESPRESSO pw.x cards: CELL_PARAMETERS, ATOMIC_SPECIES, ATOMIC_POSITIONS crystal.

    ibrav = 0; the pseudopotential names are placeholders to edit.
    """
    frac = np.asarray(frac, dtype=float).reshape(-1, 3)
    order = _species_order(elements)
    lines = [
        f"! nat = {len(elements)}, ntyp = {len(order)}, ibrav = 0",
        "CELL_PARAMETERS angstrom",
    ]
    lines += [
        "  " + "  ".join(f"{v:16.10f}" for v in row)
        for row in np.asarray(cell, dtype=float)
    ]
    lines += ["", "ATOMIC_SPECIES"]
    lines += [f"  {e:3s} {geometry.atomic_mass(e):10.4f}  {e}.UPF" for e in order]
    lines += ["", "ATOMIC_POSITIONS crystal"]
    lines += [
        f"  {e:3s}" + "".join(f"{v:16.10f}" for v in f) for e, f in zip(elements, frac)
    ]
    return "\n".join(lines) + "\n"


def write_extxyz(cell, frac, elements, comment: str = "", pbc=(True, True, True)) -> str:
    """Extended XYZ with the lattice, as ASE and OVITO read it."""
    frac = np.asarray(frac, dtype=float).reshape(-1, 3)
    cell = np.asarray(cell, dtype=float)
    cart = geometry.fractional_to_cartesian(frac, cell)
    lattice = " ".join(f"{v:.10f}" for v in cell.reshape(-1))
    periodic = " ".join("T" if axis else "F" for axis in pbc)
    head = f'Lattice="{lattice}" Properties=species:S:1:pos:R:3 pbc="{periodic}"'
    if comment:
        head += f' comment="{comment}"'
    lines = [str(len(elements)), head]
    lines += [
        f"{e:3s}" + "".join(f"{v:16.10f}" for v in p) for e, p in zip(elements, cart)
    ]
    return "\n".join(lines) + "\n"


def _xyz_columns(header: str) -> dict:
    """First column of each property in an extended XYZ header, by lower-case name."""
    import re

    match = re.search(r'Properties\s*=\s*"?([^\s"]+)', header, re.IGNORECASE)
    if not match:
        return {"species": 0, "pos": 1}
    fields = match.group(1).split(":")
    columns, start = {}, 0
    for name, _kind, width in zip(fields[::3], fields[1::3], fields[2::3]):
        columns[name.lower()] = start
        start += int(width)
    return columns


def read_extxyz(text: str) -> Structure:
    """An extended XYZ file with a Lattice="..." header (the first frame)."""
    import re

    lines = text.splitlines()
    count = int(lines[0].split()[0])
    match = re.search(r'Lattice\s*=\s*"([^"]+)"', lines[1])
    if not match:
        raise ValueError(
            'No Lattice="..." in the XYZ header: not a periodic structure.'
        )
    cell = np.array([float(v) for v in match.group(1).split()]).reshape(3, 3)
    columns = _xyz_columns(lines[1])
    species = columns.get("species", columns.get("element"))
    numbers, position = columns.get("z"), columns.get("pos")
    if position is None or (species is None and numbers is None):
        raise ValueError("The Properties of the XYZ header name no species or no pos column.")
    elements, cart = [], []
    for line in lines[2 : 2 + count]:
        parts = line.split()
        if species is None:
            elements.append(_symbol(int(parts[numbers])))
        else:
            elements.append(geometry.normalize_symbol(parts[species]))
        cart.append([float(v) for v in parts[position : position + 3]])
    if len(elements) != count:
        raise ValueError("Fewer atoms than the XYZ header says.")
    frac = geometry.cartesian_to_fractional(np.array(cart, dtype=float), cell)
    return _p1(cell, frac, elements, "XYZ")
