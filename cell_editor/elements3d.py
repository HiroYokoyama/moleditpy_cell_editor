"""Geometry of symmetry elements (axes, planes, centres) from operations.

Everything is computed in fractional coordinates: an operation (W, w) acts
as x -> W x + w.  Eigen-decomposition of the integer matrix W gives axis
directions and plane normals without any metric; the component of w along
the element gives screw pitches, glide vectors and offsets.  Elements are
deduplicated geometrically, so the many operations of a centred group do
not draw the same plane or axis repeatedly.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import gcd
from typing import Optional, Union

import numpy as np

_TOL = 1e-6


@dataclass(frozen=True)
class AxisElement:
    order: int
    screw: bool
    pitch: float
    point: np.ndarray
    direction: np.ndarray


@dataclass(frozen=True)
class PlaneElement:
    glide: bool
    glide_vector: np.ndarray
    normal: np.ndarray
    offset: float


@dataclass(frozen=True)
class CentreElement:
    point: np.ndarray


@dataclass(frozen=True)
class RotoInversionElement:
    order: int
    point: np.ndarray
    direction: np.ndarray


Element = Union[AxisElement, PlaneElement, CentreElement, RotoInversionElement]


def _rational_vector(vec) -> Optional[np.ndarray]:
    """Primitive integer vector parallel to vec, first nonzero entry positive."""
    vec = np.asarray(vec, dtype=float)
    peak = float(np.max(np.abs(vec)))
    if peak < 1e-12:
        return None
    cleaned = np.where(np.abs(vec) < 1e-6 * peak, 0.0, vec)
    scale = np.min(np.abs(cleaned[np.abs(cleaned) > 0.0]))
    fracs = [Fraction(float(v / scale)).limit_denominator(6) for v in cleaned]
    common = 1
    for frac in fracs:
        common = common * frac.denominator // gcd(common, frac.denominator)
    ints = [int(frac * common) for frac in fracs]
    divisor = 0
    for value in ints:
        divisor = gcd(divisor, abs(value))
    if divisor > 1:
        ints = [value // divisor for value in ints]
    for value in ints:
        if value != 0:
            if value < 0:
                ints = [-v for v in ints]
            break
    return np.array(ints, dtype=int)


def _eigvec(matrix, eigenvalue: float) -> np.ndarray:
    values, vectors = np.linalg.eig(np.asarray(matrix, dtype=float))
    index = int(np.argmin(np.abs(values - eigenvalue)))
    vec = np.real(vectors[:, index])
    return vec / np.linalg.norm(vec)


def classify(rotation, translation) -> tuple[str, Optional[int]]:
    """(kind, order) for an operation: identity/translation are not elements."""
    matrix = np.asarray(rotation, dtype=float)
    det = int(round(float(np.linalg.det(matrix))))
    trace = int(round(float(np.trace(matrix))))
    shift = float(np.max(np.abs(np.asarray(translation, dtype=float) % 1.0)))
    if det == 1:
        if trace == 3:
            return ("identity", None) if shift < _TOL else ("translation", None)
        return ("axis", {2: 6, 1: 4, 0: 3, -1: 2}[trace])
    if trace == -3:
        return ("centre", None)
    if trace == 1:
        return ("plane", None)
    return ("rotoinversion", {0: 3, -1: 4, -2: 6}[trace])


def _axis_element(rotation, translation, order: int) -> AxisElement:
    matrix = np.asarray(rotation, dtype=float)
    shift = np.asarray(translation, dtype=float)
    direction = _rational_vector(_eigvec(matrix, 1.0))
    basis = np.column_stack([direction.astype(float), matrix - np.eye(3)])
    solution, *_ = np.linalg.lstsq(basis, shift, rcond=None)
    pitch = float(Fraction(float(solution[0]) % 1.0).limit_denominator(12))
    point = (-solution[1:]) % 1.0
    return AxisElement(
        order=order,
        screw=pitch > _TOL,
        pitch=pitch,
        point=point,
        direction=direction,
    )


def _plane_element(rotation, translation) -> PlaneElement:
    matrix = np.asarray(rotation, dtype=float)
    shift = np.asarray(translation, dtype=float)
    normal = _rational_vector(_eigvec(matrix.T, -1.0))
    eigvec = _eigvec(matrix, -1.0)
    unit_normal = eigvec / float(normal @ eigvec)
    beta = float(normal @ shift)
    glide = (shift - beta * unit_normal) % 1.0
    glide = np.where(glide > 0.5, glide - 1.0, glide)
    glide[np.abs(glide) < _TOL] = 0.0
    return PlaneElement(
        glide=bool(np.max(np.abs(glide)) > _TOL),
        glide_vector=glide,
        normal=normal,
        offset=(beta / 2.0) % 1.0,
    )


def _centre_point(rotation, translation) -> np.ndarray:
    matrix = np.asarray(rotation, dtype=float)
    shift = np.asarray(translation, dtype=float)
    return (-np.linalg.solve(matrix - np.eye(3), shift)) % 1.0


def _line_key(axis: AxisElement) -> tuple:
    moment = np.cross(axis.point, axis.direction.astype(float)) % 1.0
    return (tuple(int(v) for v in axis.direction), tuple(np.round(moment, 3)))


def elements_from_operations(rotations, translations) -> list[Element]:
    axes: dict[tuple, AxisElement] = {}
    planes: dict[tuple, PlaneElement] = {}
    centres: dict[tuple, CentreElement] = {}
    rotos: dict[tuple, RotoInversionElement] = {}
    for rotation, translation in zip(rotations, translations):
        kind, order = classify(rotation, translation)
        if kind == "axis":
            element = _axis_element(rotation, translation, order)
            key = _line_key(element)
            current = axes.get(key)
            if current is None or element.order > current.order or (
                element.order == current.order and element.pitch < current.pitch
            ):
                axes[key] = element
        elif kind == "plane":
            element = _plane_element(rotation, translation)
            key = (tuple(int(v) for v in element.normal), round(float(element.offset), 3))
            planes.setdefault(key, element)
        elif kind == "centre":
            point = _centre_point(rotation, translation)
            key = tuple(np.round(point, 3))
            centres.setdefault(key, CentreElement(point=point))
        elif kind == "rotoinversion":
            direction = _rational_vector(_eigvec(np.asarray(rotation, dtype=float), -1.0))
            point = _centre_point(rotation, translation)
            key = (order, tuple(int(v) for v in direction), tuple(np.round(point, 3)))
            rotos.setdefault(key, RotoInversionElement(order=order, point=point, direction=direction))
    return [*axes.values(), *planes.values(), *centres.values(), *rotos.values()]


def elements_for_group(number: int, hall: Optional[int] = None) -> list[Element]:
    from . import symmetry

    rotations, translations = symmetry.operations_for(number, hall)
    return elements_from_operations(rotations, translations)


@lru_cache(maxsize=8)
def elements_in_cell(number: int, hall: Optional[int] = None) -> tuple:
    """Every symmetry element that passes through the closed unit cell.

    The operations of a group are listed up to lattice translations, and each
    translation puts the element elsewhere: P -1 has inversion centres at 0 and
    1/2 along every axis, not only at the origin.
    """
    from . import symmetry

    steps = np.arange(-3, 4)
    lattice = np.array(np.meshgrid(steps, steps, steps)).reshape(3, -1).T.astype(float)
    axes: dict[tuple, AxisElement] = {}
    planes: dict[tuple, PlaneElement] = {}
    centres: dict[tuple, CentreElement] = {}
    rotos: dict[tuple, RotoInversionElement] = {}
    for rotation, translation in zip(*symmetry.operations_for(number, hall)):
        kind, order = classify(rotation, translation)
        if kind in ("identity", "translation"):
            continue
        matrix = np.asarray(rotation, dtype=float)
        shifts = np.asarray(translation, dtype=float) + lattice
        # W^k = 1: the mean of the powers projects a shift onto the part along
        # the element (screw or glide); the rest places the element.
        power, mean, count = matrix, np.eye(3), 1
        while not np.allclose(power, np.eye(3)):
            mean, count, power = mean + power, count + 1, power @ matrix
        along = shifts @ (mean / count).T
        points = (shifts - along) @ np.linalg.pinv(np.eye(3) - matrix).T
        if kind == "axis":
            direction = _rational_vector(_eigvec(matrix, 1.0))
            pitches = np.round(along @ direction / float(direction @ direction), 6) % 1.0
            for row in _first_of_each(np.round(points, 6), pitches):
                segment = clip_axis_to_cell(points[row], direction)
                if segment is None or np.abs(segment[1] - segment[0]).max() < 1e-6:
                    continue
                key = tuple(np.round(np.concatenate(segment), 4) + 0.0)
                pitch, current = float(pitches[row]), axes.get(key)
                if current is None or (order, -pitch) > (current.order, -current.pitch):
                    axes[key] = AxisElement(order, pitch > _TOL, pitch, points[row], direction)
        elif kind == "plane":
            normal = _rational_vector(_eigvec(matrix.T, -1.0))
            offsets = points @ normal
            for row in _first_of_each(np.round(offsets, 6)[:, None], np.linalg.norm(along, axis=1)):
                if len(plane_polygon(normal, offsets[row])) < 3:
                    continue
                key = (*normal.tolist(), round(float(offsets[row]), 4) + 0.0)
                size = float(np.linalg.norm(along[row]))
                if key not in planes or size < np.linalg.norm(planes[key].glide_vector) - _TOL:
                    planes[key] = PlaneElement(size > _TOL, along[row], normal, float(offsets[row]))
        else:
            inside = ((points > -_TOL) & (points < 1.0 + _TOL)).all(axis=1)
            for point in np.unique(np.round(points[inside], 6), axis=0) + 0.0:
                if kind == "centre":
                    centres[tuple(point)] = CentreElement(point=point)
                else:
                    direction = _rational_vector(_eigvec(matrix, -1.0))
                    rotos[(order, *direction.tolist(), *point)] = RotoInversionElement(order, point, direction)
    return (*axes.values(), *planes.values(), *centres.values(), *rotos.values())


def _first_of_each(rows, rank) -> list[int]:
    """Indices of the distinct *rows*, of equal ones that with the lowest *rank*."""
    order = np.argsort(rank, kind="stable")
    _values, first = np.unique(rows[order], axis=0, return_index=True)
    return order[first].tolist()


def clip_axis_to_cell(point, direction) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Segment of the fractional line point + t*direction inside [0, 1]^3."""
    point = np.asarray(point, dtype=float)
    direction = np.asarray(direction, dtype=float)
    t_low, t_high = -np.inf, np.inf
    for axis in range(3):
        start, step = point[axis], direction[axis]
        if abs(step) < 1e-12:
            if start < -1e-9 or start > 1.0 + 1e-9:
                return None
            continue
        t1 = (0.0 - start) / step
        t2 = (1.0 - start) / step
        t_low = max(t_low, min(t1, t2))
        t_high = min(t_high, max(t1, t2))
    if t_high < t_low:
        return None
    return point + t_low * direction, point + t_high * direction


_CUBE_CORNERS = np.array(
    [[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)]
)
_CUBE_EDGES = tuple(
    (i, j)
    for i in range(8)
    for j in range(i + 1, 8)
    if int(np.sum(np.abs(_CUBE_CORNERS[i] - _CUBE_CORNERS[j]))) == 1
)


def plane_polygon(normal, offset: float) -> list[np.ndarray]:
    """Fractional vertices of the plane u.x = offset clipped to the unit cube."""
    normal = np.asarray(normal, dtype=float)
    points: list[np.ndarray] = []
    for i, j in _CUBE_EDGES:
        a, b = _CUBE_CORNERS[i], _CUBE_CORNERS[j]
        da = float(normal @ a) - offset
        db = float(normal @ b) - offset
        if abs(da) < 1e-9:
            points.append(a)
        if abs(db) < 1e-9:
            points.append(b)
        if abs(da) >= 1e-9 and abs(db) >= 1e-9 and da * db < 0.0:
            points.append(a + (b - a) * (da / (da - db)))
    unique: list[np.ndarray] = []
    for point in points:
        if not any(float(np.max(np.abs(point - kept))) < 1e-7 for kept in unique):
            unique.append(point)
    if len(unique) < 3:
        return []
    centroid = np.mean(unique, axis=0)
    first = np.cross(normal, np.array([1.0, 0.0, 0.0]))
    if np.linalg.norm(first) < 1e-9:
        first = np.cross(normal, np.array([0.0, 1.0, 0.0]))
    first /= np.linalg.norm(first)
    second = np.cross(normal, first)

    def _angle(point):
        rel = point - centroid
        return float(np.arctan2(rel @ second, rel @ first))

    return sorted(unique, key=_angle)
