"""Qt-free editor state: an asymmetric unit, a cell and a space group.

The model stores the asymmetric unit (elements, Cartesian positions, bonds)
plus the unit cell.  The full structure is derived through
:mod:`cell_editor.symmetry`, so every editing operation works on the
asymmetric unit and symmetry equivalents follow automatically.

Mutating methods never touch the undo stacks themselves; callers snapshot
first with :meth:`EditorModel.push_undo`, mirroring the standalone editor
this is ported from.  The one exception is :class:`DragSession`, which
carries its own pre-drag snapshot.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from typing import NamedTuple, Optional, Sequence

import numpy as np

from . import geometry, symmetry

MAX_UNDO = 50
AROMATIC = 4  # bond order of an aromatic bond


class DisplayCell(NamedTuple):
    frac: np.ndarray
    cart: np.ndarray
    elements: list
    source: np.ndarray
    op_index: np.ndarray


class EditorModel:
    def __init__(
        self,
        elements: Sequence[str] = (),
        positions=None,
        bonds: Sequence[tuple[int, int, int]] = (),
        cell=None,
        space_group: int = 1,
        name: str = "structure",
        hall_number: Optional[int] = None,
        atom_data: Optional[Sequence[dict]] = None,
        pbc: Sequence[bool] = (True, True, True),
    ):
        self.elements: list[str] = [geometry.normalize_symbol(e) for e in elements]
        count = len(self.elements)
        self.positions = (
            np.zeros((0, 3)) if positions is None else np.asarray(positions, dtype=float).reshape(count, 3)
        )
        self.bonds: list[tuple[int, int, int]] = [
            (min(i, j), max(i, j), int(order)) for i, j, order in bonds if i != j
        ]
        self.cell = (
            np.eye(3) * 10.0 if cell is None else np.asarray(cell, dtype=float).reshape(3, 3)
        )
        self.space_group = int(space_group)
        #: spglib's Hall number when the group is not in its standard setting
        #: (P 21/n, origin choice 1, rhombohedral axes), else None.
        self.hall_number = symmetry.hall_setting(self.space_group, hall_number)
        self.name = str(name)
        #: What else is known of each atom, only where it is not the default:
        #: charge, isotope, radical (electrons), occupancy, disorder_group,
        #: disorder_assembly.
        self.atom_data: list[dict] = [dict(d) for d in atom_data] if atom_data else [{} for _ in self.elements]
        #: The periodic directions, kept for the cell record of a slab.
        self.pbc = tuple(bool(axis) for axis in pbc)
        #: True while the bonds come from the distances alone, all as single.
        self.orders_unknown = False
        self._undo: list[dict] = []
        self._redo: list[dict] = []

    def __len__(self) -> int:
        return len(self.elements)

    # -- snapshots ---------------------------------------------------------

    def snapshot(self) -> dict:
        return {
            "elements": list(self.elements),
            "positions": self.positions.copy(),
            "bonds": list(self.bonds),
            "cell": self.cell.copy(),
            "space_group": self.space_group,
            "hall_number": self.hall_number,
            "name": self.name,
            "atom_data": [dict(d) for d in self.atom_data],
            "pbc": self.pbc,
            "orders_unknown": self.orders_unknown,
        }

    def restore(self, snap: dict) -> None:
        self.elements = list(snap["elements"])
        self.positions = np.array(snap["positions"], dtype=float)
        self.bonds = list(snap["bonds"])
        self.cell = np.array(snap["cell"], dtype=float)
        self.space_group = int(snap["space_group"])
        self.hall_number = snap["hall_number"]
        self.name = str(snap["name"])
        self.atom_data = [dict(d) for d in snap["atom_data"]]
        self.pbc = snap["pbc"]
        self.orders_unknown = bool(snap.get("orders_unknown", False))

    @contextmanager
    def edit(self):
        """One undo step for a change; a change that fails leaves nothing behind."""
        before = self.snapshot()
        try:
            yield
        except Exception:
            self.restore(before)
            raise
        self.push_undo(before)

    def push_undo(self, snap: Optional[dict] = None) -> None:
        self._undo.append(self.snapshot() if snap is None else snap)
        if len(self._undo) > MAX_UNDO:
            self._undo.pop(0)
        self._redo.clear()

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(self.snapshot())
        self.restore(self._undo.pop())
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(self.snapshot())
        self.restore(self._redo.pop())
        return True

    def snapshots(self) -> list[dict]:
        """The states Undo and Redo can reach, the nearest ones first."""
        return [*reversed(self._undo), *reversed(self._redo)]

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    # -- derived structure ---------------------------------------------------

    @property
    def frac_positions(self) -> np.ndarray:
        if len(self) == 0:
            return np.zeros((0, 3))
        return geometry.cartesian_to_fractional(self.positions, self.cell)

    def cell_parameters(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        return geometry.cell_to_cellpar(self.cell)

    def generated(self, tol: float = symmetry.MERGE_TOLERANCE) -> DisplayCell:
        """The full cell; images of one atom closer than *tol* (Angstrom) are one site.

        The asymmetric unit is not wrapped into the cell, and the copies of a
        molecule are not cut at its boundary.
        """
        molecules = None
        if self.space_group != 1:
            molecules = geometry.molecules(self.positions, self.elements)
        gen = symmetry.generate(
            self.frac_positions, self.elements, self.space_group,
            tol=tol, cell=self.cell, hall=self.hall_number, molecules=molecules,
        )
        cart = geometry.fractional_to_cartesian(gen.frac, self.cell) if len(gen.elements) else np.zeros((0, 3))
        return DisplayCell(
            frac=gen.frac,
            cart=cart,
            elements=gen.elements,
            source=gen.source,
            op_index=gen.op_index,
        )

    def display_bonds(self, display: Optional[DisplayCell] = None) -> list[tuple[int, int, int]]:
        """Bonds for the generated cell.

        For P 1 the generated cell is the asymmetric unit itself, so the
        model's bonds apply directly.  For any other group the display bonds
        are detected by distance on the generated positions, with the orders
        of the asymmetric unit; bonds crossing the cell boundary are not drawn.
        """
        if self.space_group == 1:
            return list(self.bonds)
        display = self.generated() if display is None else display
        return self._with_orders(geometry.detect_bonds(display.cart, display.elements), display.source)

    def _with_orders(self, bonds, source) -> list[tuple[int, int, int]]:
        """Detected *bonds* with the orders of this model; *source* maps their atoms to it."""
        orders = {(i, j): order for i, j, order in self.bonds if order != 1}
        if not orders:
            return bonds
        return [
            (i, j, orders.get(tuple(sorted((int(source[i]), int(source[j])))), order))
            for i, j, order in bonds
        ]

    def data_of(self, source) -> list[dict]:
        """The atom data of generated atoms, given the atoms they come from."""
        return [dict(self.atom_data[int(index)]) for index in source]

    def supercell(self, repeats: Sequence[int]) -> tuple[list, np.ndarray, list]:
        """(elements, Cartesian positions, bonds) of a repeated display cell."""
        display = self.generated()
        counts = [int(v) for v in repeats]
        elements: list[str] = []
        positions: list[np.ndarray] = []
        for ia in range(counts[0]):
            for ib in range(counts[1]):
                for ic in range(counts[2]):
                    offset = np.array([ia, ib, ic], dtype=float) @ self.cell
                    elements.extend(display.elements)
                    positions.extend(display.cart + offset)
        cart = np.array(positions, dtype=float).reshape(-1, 3)
        source = np.tile(display.source, counts[0] * counts[1] * counts[2])
        return elements, cart, self._with_orders(geometry.detect_bonds(cart, elements), source)

    def supercell_lattice(self, repeats: Sequence[int]) -> np.ndarray:
        return self.cell * np.array([float(v) for v in repeats])[:, None]

    def apply_supercell(self, repeats: Sequence[int]) -> None:
        """Replace the model with its tiled supercell as a new P 1 cell.

        The generated atoms become the asymmetric unit of the supercell
        lattice, with the distance-detected bonds of the tiled structure.
        """
        elements, cart, bonds = self.supercell(repeats)
        lattice = self.supercell_lattice(repeats)
        source = self.generated().source
        self.atom_data = self.data_of(np.tile(source, len(elements) // max(1, len(source))))
        self.elements = list(elements)
        self.positions = np.asarray(cart, dtype=float).reshape(-1, 3)
        self.bonds = [
            (min(i, j), max(i, j), int(order)) for i, j, order in bonds if i != j
        ]
        self.cell = lattice
        self.space_group = 1
        self.hall_number = None

    def full_cell(self) -> tuple[np.ndarray, list]:
        """(fractional positions, elements) of the full cell as displayed, not wrapped."""
        display = self.generated()
        return display.frac, list(display.elements)

    def replace(self, structure) -> bool:
        """Load a :class:`cell_editor.builder.Structure` (asymmetric unit) in place.

        Bonds are detected by distance; callers snapshot first for undo.  Where
        the structure names the atoms of the full cell it was made from, their
        charges, isotopes and bond orders are kept.  Returns False when some
        had to be dropped.
        """
        source = None
        if structure.source is not None:
            source = self.generated().source[np.asarray(structure.source, dtype=int)]
        kept = source is not None or not any(self.atom_data)
        data = [{} for _ in structure.elements] if source is None else self.data_of(source)
        cell = np.asarray(structure.cell, dtype=float).reshape(3, 3)
        frac = np.asarray(structure.frac, dtype=float).reshape(-1, 3)
        self.elements = [geometry.normalize_symbol(e) for e in structure.elements]
        self.positions = (
            geometry.fractional_to_cartesian(frac, cell) if len(frac) else np.zeros((0, 3))
        )
        self.cell = cell
        self.space_group = int(structure.space_group)
        self.hall_number = None
        self.atom_data = data
        self.pbc = (True, True, True)
        detected = geometry.detect_bonds(self.positions, self.elements)
        self.bonds = detected if source is None else self._with_orders(detected, source)
        self.orders_unknown = self.orders_unknown or source is None
        return kept

    # -- cell and group -------------------------------------------------------

    def set_cell_parameters(self, lengths, angles, keep_fractional: bool = False) -> None:
        """Replace the cell, keeping Cartesian positions where they stand.

        With *keep_fractional* the atoms move with the cell instead, which
        keeps them on special positions.  The group's crystal-system
        constraints are applied to the requested parameters first.  A cell in
        another orientation than a along x, b in the xy plane keeps it.
        """
        lengths, angles = symmetry.apply_constraints(
            self.space_group, lengths, angles, self.hall_number
        )
        cell = geometry.cellpar_to_cell(lengths, angles)
        turn = np.linalg.solve(geometry.cellpar_to_cell(*self.cell_parameters()), self.cell)
        if not np.allclose(turn, np.eye(3), atol=1e-6):
            cell = cell @ turn
        frac = self.frac_positions
        self.cell = cell
        if keep_fractional and len(self):
            self.positions = geometry.fractional_to_cartesian(frac, cell)

    def set_space_group(self, number: int, keep_fractional: bool = False) -> None:
        self.space_group = int(number)
        self.hall_number = None
        lengths, angles = self.cell_parameters()
        self.set_cell_parameters(lengths, angles, keep_fractional)

    def autofit(self) -> dict:
        """Shrink/grow the cell to the smallest size containing the atoms."""
        if len(self) == 0:
            raise ValueError("No atoms to fit a cell around.")
        radii = np.array([geometry.vdw_radius(e) for e in self.elements])
        params = geometry.autofit_cell_params(self.positions, radii, self.cell)
        self.set_cell_parameters(
            (params["a"], params["b"], params["c"]),
            (params["alpha"], params["beta"], params["gamma"]),
        )
        return params

    # -- atom and bond editing --------------------------------------------------

    def set_atom(self, index: int, element: str, position) -> None:
        element = geometry.normalize_symbol(element)
        if element != self.elements[index]:
            self.atom_data[index] = {}
        self.elements[index] = element
        self.positions[index] = np.asarray(position, dtype=float)

    def replace_element(self, old: str, new: str) -> int:
        """Replace every *old* atom of the asymmetric unit by *new*; returns the count.

        Positions and bonds are kept, so this substitutes one element for
        another (an isovalent analogue, or a fully substituted alloy end member).
        """
        old, new = geometry.normalize_symbol(old), geometry.normalize_symbol(new)
        if not geometry.is_valid_element(new):
            raise ValueError(f"Unknown element: {new}")
        count = 0
        for index, element in enumerate(self.elements):
            if element == old:
                self.elements[index] = new
                self.atom_data[index].pop("isotope", None)
                count += 1
        return count

    def add_atom(self, element: str, position) -> int:
        self.elements.append(geometry.normalize_symbol(element))
        self.atom_data.append({})
        self.positions = np.vstack([self.positions, np.asarray(position, dtype=float).reshape(1, 3)])
        return len(self.elements) - 1

    def remove_atoms(self, indices: Sequence[int]) -> None:
        removed = sorted(set(int(i) for i in indices))
        if not removed:
            return
        keep = [i for i in range(len(self)) if i not in removed]
        remap = {old: new for new, old in enumerate(keep)}
        self.elements = [self.elements[i] for i in keep]
        self.atom_data = [self.atom_data[i] for i in keep]
        self.positions = self.positions[keep] if keep else np.zeros((0, 3))
        self.bonds = [
            (remap[i], remap[j], order)
            for i, j, order in self.bonds
            if i in remap and j in remap
        ]

    def set_bond(self, i: int, j: int, order: int) -> None:
        if i == j:
            raise ValueError("Atom 1 and Atom 2 must be different.")
        count = len(self)
        if not (0 <= i < count and 0 <= j < count):
            raise ValueError(f"Atom indices must be 0-{count - 1}.")
        key = (min(i, j), max(i, j))
        self.bonds = [bond for bond in self.bonds if (bond[0], bond[1]) != key]
        if order > 0:
            self.bonds.append((key[0], key[1], int(order)))
        if order > 1:  # the orders are being set by hand
            self.orders_unknown = False

    def detect_bonds(self, mult: float = 1.15) -> None:
        self.bonds = geometry.detect_bonds(self.positions, self.elements, mult=mult)
        self.orders_unknown = True

    def adjacency(self, mult: float = 1.2) -> dict[int, list[int]]:
        bonds = self.bonds if self.bonds else geometry.detect_bonds(self.positions, self.elements, mult=mult)
        graph: dict[int, list[int]] = {i: [] for i in range(len(self))}
        for i, j, _ in bonds:
            graph[i].append(j)
            graph[j].append(i)
        return graph

    def connected_component(self, index: int) -> set[int]:
        graph = self.adjacency()
        seen = {int(index)}
        queue = deque([int(index)])
        while queue:
            node = queue.popleft()
            for neighbour in graph[node]:
                if neighbour not in seen:
                    seen.add(neighbour)
                    queue.append(neighbour)
        return seen

    # -- transforms --------------------------------------------------------------

    def translate(self, indices: Optional[Sequence[int]], shift) -> None:
        shift = np.asarray(shift, dtype=float)
        if indices is None:
            self.positions = self.positions + shift
        elif len(indices):
            self.positions[np.array(sorted(indices), dtype=int)] += shift

    def rotate(self, indices: Optional[Sequence[int]], matrix, center) -> None:
        if indices is None:
            self.positions = geometry.rotate_points(self.positions, matrix, center)
        elif len(indices):
            rows = np.array(sorted(indices), dtype=int)
            self.positions[rows] = geometry.rotate_points(self.positions[rows], matrix, center)

    def shift_into_cell(self) -> None:
        """Move the centre of mass to the cell centre."""
        if len(self) == 0:
            return
        masses = np.array([geometry.atomic_mass(e) for e in self.elements])
        centre_of_mass = (self.positions * masses[:, None]).sum(axis=0) / masses.sum()
        cell_centre = self.cell.sum(axis=0) / 2.0
        self.translate(None, cell_centre - centre_of_mass)

    def wrap(self) -> None:
        if len(self) == 0:
            return
        wrapped = geometry.wrap_fractional(self.frac_positions)
        self.positions = geometry.fractional_to_cartesian(wrapped, self.cell)

    def complete_molecule(self) -> None:
        """Reassemble molecules split by the cell boundary.

        Each bonded neighbour is placed at its minimum-image position
        relative to an already-placed partner, walking every connected
        component breadth-first.  Atoms are partners when they are bonded, or
        within bonding distance across the boundary: a file gives the pieces
        of a molecule without the bonds between them.
        """
        if len(self) == 0:
            return
        graph = self.adjacency(mult=1.15)
        radii = np.array([geometry.covalent_radius(e) for e in self.elements])
        start_positions = self.positions
        positions = self.positions.copy()
        visited = np.zeros(len(self), dtype=bool)
        for start in range(len(self)):
            if visited[start]:
                continue
            visited[start] = True
            queue = deque([start])
            while queue:
                node = queue.popleft()
                across = geometry.bonded_to(node, self.positions, radii, cell=self.cell)
                for neighbour in [*graph[node], *np.nonzero(across & ~visited)[0].tolist()]:
                    if visited[neighbour]:
                        continue
                    offset = geometry.min_image_cart_offset(
                        self.cell, positions[node], positions[neighbour]
                    )
                    positions[neighbour] = positions[node] + offset
                    visited[neighbour] = True
                    queue.append(neighbour)
        self.positions = positions
        if self.bonds:
            # The bonds that ran across the boundary can be drawn now.
            known = {(i, j) for i, j, _ in self.bonds}
            for node in range(len(self)):
                near = geometry.bonded_to(node, positions, radii)
                near &= ~geometry.bonded_to(node, start_positions, radii)
                self.bonds += [
                    (node, int(other), 1)
                    for other in np.nonzero(near)[0]
                    if other > node and (node, int(other)) not in known
                ]

    # -- rotate into cell ---------------------------------------------------------

    def find_rotation_candidates(self) -> list[dict]:
        """Axes/planes through the origin holding enough atoms to fix a rotation."""
        tolerance = 0.001
        positions = self.positions
        candidates: list[dict] = []
        for axis_idx in range(3):
            vec = self.cell[axis_idx]
            length = float(np.linalg.norm(vec))
            if length < 1e-6:
                continue
            direction = vec / length
            on_axis = [
                i
                for i, pos in enumerate(positions)
                if float(np.linalg.norm(pos - float(pos @ direction) * direction)) < tolerance
            ]
            if len(on_axis) >= 2:
                candidates.append(
                    {
                        "type": "axis",
                        "index_1": axis_idx,
                        "index_2": None,
                        "name": f"{'abc'[axis_idx]}-axis",
                        "atoms": on_axis,
                        "count": len(on_axis),
                        "vector": direction,
                    }
                )
        for i1, i2, plane_name in ((0, 1, "ab-plane"), (1, 2, "bc-plane"), (0, 2, "ac-plane")):
            normal = np.cross(self.cell[i1], self.cell[i2])
            norm = float(np.linalg.norm(normal))
            if norm < 1e-6:
                continue
            normal /= norm
            on_plane = [
                i for i, pos in enumerate(positions) if abs(float(pos @ normal)) < tolerance
            ]
            if len(on_plane) >= 3:
                candidates.append(
                    {
                        "type": "plane",
                        "index_1": i1,
                        "index_2": i2,
                        "name": plane_name,
                        "atoms": on_plane,
                        "count": len(on_plane),
                        "vector": normal,
                    }
                )
        return candidates

    def manual_axis_candidate(self, i1: int, i2: int) -> dict:
        vec = self.positions[i2] - self.positions[i1]
        length = float(np.linalg.norm(vec))
        if length < 1e-6:
            raise ValueError("Atoms are at the same position.")
        return {
            "type": "manual_axis",
            "index_1": None,
            "index_2": None,
            "name": "Custom Vector",
            "atoms": [int(i1), int(i2)],
            "count": 2,
            "vector": vec / length,
        }

    def apply_rotation_candidate(self, candidate: dict) -> float:
        """Rotate the whole unit about the candidate's axis to best fit the cell."""
        axis = np.asarray(candidate["vector"], dtype=float)
        fixed = self.positions[np.array(candidate["atoms"], dtype=int)]
        if candidate["type"] == "axis":
            check_axes = [i for i in range(3) if i != candidate["index_1"]]
            centroid = fixed.mean(axis=0)
            centre = float(centroid @ axis) * axis
        elif candidate["type"] == "plane":
            check_axes = [candidate["index_1"], candidate["index_2"]]
            centre = fixed.mean(axis=0)
        else:
            check_axes = [0, 1, 2]
            centre = fixed.mean(axis=0)
        angle = geometry.rotation_angle_search(self.positions, axis, centre, self.cell, check_axes)
        self.rotate(None, geometry.rotation_matrix(axis, angle), centre)
        return angle

    # -- fit to axis --------------------------------------------------------------

    def fit_to_axis(
        self,
        dir_indices: Sequence[int],
        term_indices: Sequence[int],
        axis_name: str,
        target_pos: float,
        vdw_margin: bool,
    ) -> dict:
        """Align the atoms' principal axis with a cell or Cartesian axis.

        Returns a dict that carries ``cell_params`` when the van der Waals
        margin step changed the cell, so the caller can refresh its widgets.
        """
        if len(dir_indices) < 2:
            raise ValueError("At least 2 direction atoms are required.")
        if not 0.0 <= float(target_pos) <= 1.0:
            raise ValueError("Position must be between 0.0 and 1.0")
        positions = self.positions
        dir_pos = positions[np.array(dir_indices, dtype=int)]
        axis = geometry.principal_axis(dir_pos)
        centroid = dir_pos.mean(axis=0)
        if len(term_indices):
            to_end = positions[np.array(term_indices, dtype=int)].mean(axis=0) - centroid
        else:
            dists = np.linalg.norm(dir_pos - centroid, axis=1)
            to_end = dir_pos[int(np.argmax(dists))] - centroid
        if float(axis @ to_end) < 0:
            axis = -axis

        cartesian = axis_name.endswith(("X-axis", "Y-axis", "Z-axis"))
        if cartesian:
            ax_idx = {"X-axis": 0, "Y-axis": 1, "Z-axis": 2}[axis_name]
            target_dir = np.eye(3)[ax_idx]
        else:
            ax_idx = {"a-axis": 0, "b-axis": 1, "c-axis": 2}[axis_name]
            vec = self.cell[ax_idx]
            if float(np.linalg.norm(vec)) < 1e-9:
                raise ValueError(f"Cell vector for {axis_name} has zero length.")
            target_dir = vec / np.linalg.norm(vec)

        self.translate(None, -centroid)
        cross = np.cross(axis, target_dir)
        if float(np.linalg.norm(cross)) > 1e-6:
            angle = float(np.arccos(np.clip(float(axis @ target_dir), -1.0, 1.0)))
            self.rotate(None, geometry.rotation_matrix(cross, angle), np.zeros(3))
        elif float(axis @ target_dir) < 0:  # it points exactly the other way
            across = np.cross(target_dir, np.eye(3)[int(np.argmin(np.abs(target_dir)))])
            self.rotate(None, geometry.rotation_matrix(across, np.pi), np.zeros(3))

        if cartesian:
            other = [i for i in range(3) if i != ax_idx]
            mean_perp = self.positions[np.array(dir_indices, dtype=int)].mean(axis=0).copy()
            mean_perp[ax_idx] = 0.0
            if float(np.linalg.norm(mean_perp)) > 1e-10:
                angle = float(np.arctan2(mean_perp[other[1]], mean_perp[other[0]]))
                self.rotate(None, geometry.rotation_matrix(target_dir, -angle), np.zeros(3))
            mean_coords = self.positions[np.array(dir_indices, dtype=int)].mean(axis=0)
            shift = np.zeros(3)
            for o in other:
                shift[o] = -mean_coords[o]
            self.translate(None, shift)

        result: dict = {}
        if vdw_margin:
            chosen = term_indices if len(term_indices) else dir_indices
            max_vdw = max(geometry.vdw_radius(self.elements[i]) for i in chosen)
            coords = self.positions @ target_dir
            required = float(coords.max() - coords.min()) + 2.0 * max_vdw
            lengths, angles = self.cell_parameters()
            # Lengths the group keeps equal change together.
            groups = symmetry.constraints(self.space_group, self.hall_number)["length_groups"]
            new_lengths = [
                required if group == groups[ax_idx] else length
                for length, group in zip(lengths, groups)
            ]
            self.set_cell_parameters(new_lengths, angles)
            new_lengths, new_angles = self.cell_parameters()
            result["cell_params"] = {
                "a": new_lengths[0],
                "b": new_lengths[1],
                "c": new_lengths[2],
                "alpha": new_angles[0],
                "beta": new_angles[1],
                "gamma": new_angles[2],
            }

        if cartesian:
            check_axes = [i for i in range(3) if i != ax_idx]
            dir_now = self.positions[np.array(dir_indices, dtype=int)]
            centre = np.zeros(3)
            centre[ax_idx] = float(dir_now[:, ax_idx].mean())
            angle = geometry.rotation_angle_search(self.positions, target_dir, centre, self.cell, check_axes)
            self.rotate(None, geometry.rotation_matrix(target_dir, angle), centre)
            current = float(self.positions[np.array(dir_indices, dtype=int)][:, ax_idx].mean())
            cell_size = float(np.linalg.norm(self.cell[ax_idx]))
            shift = np.zeros(3)
            shift[ax_idx] = float(target_pos) * cell_size - current
            self.translate(None, shift)
            coords = self.positions[:, ax_idx]
            if float(coords.min()) < 0.0 or float(coords.max()) > cell_size:
                centre_pos = (cell_size - float(coords.max() - coords.min())) / 2.0
                shift = np.zeros(3)
                shift[ax_idx] = centre_pos - float(coords.min())
                self.translate(None, shift)
        else:
            cell_vec = self.cell[ax_idx]
            cell_dir = cell_vec / np.linalg.norm(cell_vec)
            check_axes = [i for i in range(3) if i != ax_idx]
            dir_now = self.positions[np.array(dir_indices, dtype=int)]
            centroid_now = dir_now.mean(axis=0)
            centre = float(centroid_now @ cell_dir) * cell_dir
            angle = geometry.rotation_angle_search(self.positions, cell_dir, centre, self.cell, check_axes)
            self.rotate(None, geometry.rotation_matrix(cell_dir, angle), centre)
            current = float(self.positions[np.array(dir_indices, dtype=int)].mean(axis=0) @ cell_dir)
            target = float(target_pos) * float(np.linalg.norm(cell_vec))
            self.translate(None, (target - current) * cell_dir)
            coords = self.positions @ cell_dir
            size = float(np.linalg.norm(cell_vec))
            if float(coords.min()) < 0.0 or float(coords.max()) > size:
                centre_pos = (size - float(coords.max() - coords.min())) / 2.0
                self.translate(None, (centre_pos - float(coords.min())) * cell_dir)
        return result


class DragSession:
    """One in-progress drag of a set of asymmetric-unit atoms.

    Deltas are applied absolutely from the positions captured at the start,
    so repeated pointer updates cannot accumulate error.  ``commit`` turns
    the pre-drag snapshot into a single undo entry; ``cancel`` restores it
    without touching the undo stacks.
    """

    def __init__(self, model: EditorModel, indices: Sequence[int], op_index: int = 0):
        self._model = model
        # The grabbed atom may be a symmetry copy; its operation turns the
        # movement of the asymmetric unit into that of the pointer.
        self._turn = np.eye(3)
        if op_index:
            rotations, _shifts = symmetry.operations_for(model.space_group, model.hall_number)
            image = np.linalg.inv(model.cell) @ rotations[op_index].T @ model.cell
            self._turn = np.linalg.inv(image)
        self.indices = sorted({int(i) for i in indices})
        self._before = model.snapshot()
        self._start = model.positions.copy()
        self._active = True

    @property
    def active(self) -> bool:
        return self._active

    def apply_delta(self, delta) -> None:
        if not self._active or not self.indices:
            return
        rows = np.array(self.indices, dtype=int)
        self._model.positions[rows] = self._start[rows] + np.asarray(delta, dtype=float) @ self._turn

    def commit(self) -> None:
        if not self._active:
            return
        self._model.push_undo(self._before)
        self._active = False

    def cancel(self) -> None:
        if not self._active:
            return
        self._model.restore(self._before)
        self._active = False
