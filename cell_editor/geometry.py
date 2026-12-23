"""Pure-numpy crystallographic geometry helpers.

No Qt and no viewer imports: everything here works on plain arrays so the
whole module is unit-testable headless.
"""

from __future__ import annotations

import math

import numpy as np
from rdkit import Chem

_PT = Chem.GetPeriodicTable()


def normalize_symbol(symbol: str) -> str:
    text = str(symbol).strip()
    if not text:
        return "X"
    return text[0].upper() + text[1:2].lower()


def atomic_number(symbol: str) -> int:
    try:
        return int(_PT.GetAtomicNumber(normalize_symbol(symbol)))
    except Exception:
        return 0


def atomic_symbol(number: int) -> str:
    try:
        return str(_PT.GetElementSymbol(int(number)))
    except Exception:
        return "X"


def is_valid_element(symbol: str) -> bool:
    return atomic_number(symbol) > 0


def vdw_radius(symbol: str) -> float:
    number = atomic_number(symbol)
    if number > 0:
        radius = float(_PT.GetRvdw(number))
        if radius > 0:
            return radius
    return 1.5


def covalent_radius(symbol: str) -> float:
    number = atomic_number(symbol)
    if number > 0:
        radius = float(_PT.GetRcovalent(number))
        if radius > 0:
            return radius
    return 0.77


def atomic_mass(symbol: str) -> float:
    number = atomic_number(symbol)
    if number > 0:
        return float(_PT.GetAtomicWeight(number))
    return 1.0


def cellpar_to_cell(lengths, angles_deg) -> np.ndarray:
    """Cell matrix (rows are the a, b, c vectors) in the standard setting."""
    a_len, b_len, c_len = (float(v) for v in lengths)
    alpha, beta, gamma = (math.radians(float(v)) for v in angles_deg)
    if min(a_len, b_len, c_len) <= 0.0:
        raise ValueError("Cell lengths must be positive.")
    if not all(0.0 < angle < math.pi for angle in (alpha, beta, gamma)):
        raise ValueError("Cell angles must lie between 0 and 180 degrees.")
    sin_gamma = math.sin(gamma)
    if abs(sin_gamma) < 1e-12:
        raise ValueError("Cell angle gamma makes the cell singular.")
    a_vec = np.array([a_len, 0.0, 0.0])
    b_vec = np.array([b_len * math.cos(gamma), b_len * sin_gamma, 0.0])
    c_x = c_len * math.cos(beta)
    c_y = c_len * (math.cos(alpha) - math.cos(beta) * math.cos(gamma)) / sin_gamma
    c_z_sq = c_len * c_len - c_x * c_x - c_y * c_y
    if c_z_sq < -1e-6:
        raise ValueError("Cell lengths and angles are inconsistent.")
    c_vec = np.array([c_x, c_y, math.sqrt(max(c_z_sq, 0.0))])
    return np.vstack([a_vec, b_vec, c_vec])


def cell_to_cellpar(cell) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    rows = np.asarray(cell, dtype=float)
    lengths = tuple(float(np.linalg.norm(row)) for row in rows)
    if min(lengths) <= 0.0:
        raise ValueError("Cell vector with zero length.")

    def _angle(i: int, j: int) -> float:
        cosine = float(rows[i] @ rows[j] / (lengths[i] * lengths[j]))
        return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))

    return lengths, (_angle(1, 2), _angle(0, 2), _angle(0, 1))


def fractional_to_cartesian(frac, cell) -> np.ndarray:
    return np.asarray(frac, dtype=float) @ np.asarray(cell, dtype=float)


def cartesian_to_fractional(cart, cell) -> np.ndarray:
    return np.asarray(cart, dtype=float) @ np.linalg.inv(np.asarray(cell, dtype=float))


def wrap_fractional(frac) -> np.ndarray:
    values = np.asarray(frac, dtype=float) % 1.0
    values[np.abs(values - 1.0) < 1e-9] = 0.0
    return values


def min_image_cart_offset(cell, p1, p2) -> np.ndarray:
    """Minimum-image Cartesian offset from p1 to p2."""
    cell = np.asarray(cell, dtype=float)
    delta = cartesian_to_fractional(np.asarray(p2, dtype=float) - np.asarray(p1, dtype=float), cell)
    delta -= np.round(delta)
    return fractional_to_cartesian(delta, cell)


def rotation_matrix(axis, angle_rad: float) -> np.ndarray:
    """Rodrigues rotation matrix for a (not necessarily unit) axis."""
    axis = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if norm < 1e-14:
        raise ValueError("Rotation axis has zero length.")
    x, y, z = axis / norm
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    one_c = 1.0 - c
    return np.array(
        [
            [c + x * x * one_c, x * y * one_c - z * s, x * z * one_c + y * s],
            [y * x * one_c + z * s, c + y * y * one_c, y * z * one_c - x * s],
            [z * x * one_c - y * s, z * y * one_c + x * s, c + z * z * one_c],
        ]
    )


def euler_xyz_matrix(angles_deg) -> np.ndarray:
    """Combined intrinsic X-Y-Z rotation (applied to points as Rx @ Ry @ Rz)."""
    ax, ay, az = (math.radians(float(a)) for a in angles_deg)
    rx = rotation_matrix((1.0, 0.0, 0.0), ax)
    ry = rotation_matrix((0.0, 1.0, 0.0), ay)
    rz = rotation_matrix((0.0, 0.0, 1.0), az)
    return rx @ ry @ rz


def rotate_points(points, matrix, center) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    center = np.asarray(center, dtype=float)
    return (points - center) @ np.asarray(matrix, dtype=float).T + center


def principal_axis(positions) -> np.ndarray:
    """Unit vector along the largest-variance direction of the positions."""
    positions = np.asarray(positions, dtype=float)
    centered = positions - positions.mean(axis=0)
    cov = np.cov(centered.T)
    values, vectors = np.linalg.eigh(cov)
    axis = vectors[:, int(np.argmax(values))]
    return axis / np.linalg.norm(axis)


def rotation_angle_search(positions, axis, center, cell, check_axes, step_deg: int = 5) -> float:
    """Angle (radians) in [0, 2pi) minimising overflow outside the cell.

    Overflow is measured along the given cell axes: how far the rotated
    positions project below 0 or beyond the axis length.
    """
    positions = np.asarray(positions, dtype=float)
    cell = np.asarray(cell, dtype=float)
    axis = np.asarray(axis, dtype=float)
    center = np.asarray(center, dtype=float)
    best_angle = 0.0
    best_overflow = math.inf
    for deg in range(0, 360, step_deg):
        angle = math.radians(deg)
        rotated = rotate_points(positions, rotation_matrix(axis, angle), center)
        overflow = 0.0
        for idx in check_axes:
            vec = cell[idx]
            size = float(np.linalg.norm(vec))
            if size < 1e-10:
                continue
            coords = rotated @ (vec / size)
            overflow += max(0.0, -float(coords.min())) + max(0.0, float(coords.max()) - size)
        if overflow < best_overflow:
            best_overflow = overflow
            best_angle = angle
    return best_angle


def autofit_cell_params(positions, radii, cell) -> dict:
    """Smallest cell lengths containing the atoms, angles preserved.

    The size along each cell direction is the positional span plus the van
    der Waals radii of the two extreme atoms, mirroring the behaviour of
    measuring a molecule's extent with its radii included.
    """
    positions = np.asarray(positions, dtype=float)
    radii = np.asarray(radii, dtype=float)
    if cell is None:
        directions = [np.eye(3)[i] for i in range(3)]
        angles = (90.0, 90.0, 90.0)
    else:
        cell = np.asarray(cell, dtype=float)
        directions = [cell[i] / np.linalg.norm(cell[i]) for i in range(3)]
        _, angles = cell_to_cellpar(cell)
    sizes = []
    for direction in directions:
        coords = positions @ direction
        size = float(coords.max() - coords.min() + radii[int(np.argmin(coords))] + radii[int(np.argmax(coords))])
        if not math.isfinite(size):
            raise ValueError("Non-finite cell size computed during auto-fit.")
        sizes.append(float(min(1000.0, max(1.0, size))))
    return {
        "a": sizes[0],
        "b": sizes[1],
        "c": sizes[2],
        "alpha": float(angles[0]),
        "beta": float(angles[1]),
        "gamma": float(angles[2]),
    }


def bonded_to(index: int, positions, radii, mult: float = 1.15, cell=None) -> np.ndarray:
    """Mask of the atoms within bonding distance of atom *index*.

    With *cell*, the nearest periodic image of each atom counts.
    """
    offsets = positions - positions[index]
    if cell is not None:
        frac = cartesian_to_fractional(offsets, cell)
        offsets = fractional_to_cartesian(frac - np.round(frac), cell)
    distance = np.linalg.norm(offsets, axis=1)
    return (distance > 1e-6) & (distance < mult * (radii + radii[index]))


def bonded_pairs(positions, symbols, mult: float = 1.15) -> np.ndarray:
    """Index pairs (i < j, sorted) closer than mult * (covalent radii sum).

    Atoms are binned into boxes as wide as the longest bond, so that only
    neighbouring boxes are compared.
    """
    positions = np.asarray(positions, dtype=float).reshape(-1, 3)
    radii = np.array([covalent_radius(symbol) for symbol in symbols])
    rows = np.nonzero(np.isfinite(positions).all(axis=1))[0]
    if len(rows) < 2:
        return np.zeros((0, 2), dtype=int)
    points = positions[rows]
    width = max(mult * 2.0 * float(radii.max()), 1e-3)
    boxes = np.floor((points - points.min(axis=0)) / width).astype(np.int64) + 1
    # Only the order of the occupied boxes matters, which keeps the keys small.
    size = boxes.max(axis=0) + 2
    strides = np.array([size[1] * size[2], size[2], 1], dtype=np.int64)
    keys = boxes @ strides
    order = np.argsort(keys, kind="stable")
    ordered = keys[order]
    found = []
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                wanted = keys + np.array([a, b, c], dtype=np.int64) @ strides
                low = np.searchsorted(ordered, wanted, "left")
                count = np.searchsorted(ordered, wanted, "right") - low
                first = np.repeat(np.arange(len(points)), count)
                step = np.arange(len(first)) - np.repeat(np.cumsum(count) - count, count)
                second = order[np.repeat(low, count) + step]
                keep = first < second
                first, second = first[keep], second[keep]
                distance = np.linalg.norm(points[first] - points[second], axis=1)
                limit = mult * (radii[rows[first]] + radii[rows[second]])
                near = (distance > 1e-6) & (distance < limit)
                found.append(np.column_stack([rows[first[near]], rows[second[near]]]))
    pairs = np.concatenate(found)
    return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]


def molecules(positions, symbols, mult: float = 1.15) -> list[list[int]]:
    """Index lists of the atoms connected by bonding distances, as the atoms stand."""
    symbols = list(symbols)
    graph: list[list[int]] = [[] for _ in symbols]
    for i, j in bonded_pairs(positions, symbols, mult).tolist():
        graph[i].append(j)
        graph[j].append(i)
    free = [True] * len(symbols)
    found: list[list[int]] = []
    for start in range(len(symbols)):
        if not free[start]:
            continue
        free[start] = False
        members = [start]
        for index in members:  # grows while it is walked
            for other in graph[index]:
                if free[other]:
                    free[other] = False
                    members.append(other)
        found.append(members)
    return found


def detect_bonds(positions, symbols, mult: float = 1.15) -> list[tuple[int, int, int]]:
    """Distance-based bonds: pairs closer than mult * (covalent radii sum)."""
    return [(i, j, 1) for i, j in bonded_pairs(positions, symbols, mult).tolist()]
