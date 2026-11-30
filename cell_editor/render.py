"""PyVista scene construction for the editor view.

:class:`SceneView` owns every actor.  A full :meth:`SceneView.build` is
used after structural changes; during a drag only
:meth:`SceneView.update_positions` runs, which re-glyphs the atom spheres
in place and rebuilds just the bond tubes touching the moved atoms, so the
camera and the rest of the scene are never disturbed.
"""

from __future__ import annotations

import numpy as np
import pyvista as pv

from . import elements3d, geometry

MESH_PROPS = dict(smooth_shading=True, specular=0.2, specular_power=20, lighting=True)
BOND_RADIUS = 0.10
_DOUBLE_OFFSET = 0.14
_TRIPLE_OFFSET = 0.16

_CPK_HEX = {
    "H": "#FFFFFF", "He": "#D9FFFF", "Li": "#CC80FF", "Be": "#C2FF00",
    "B": "#FA8072", "C": "#222222", "N": "#3377FF", "O": "#FF3333",
    "F": "#99E6E6", "Na": "#AB5CF2", "Mg": "#8AFF00", "Al": "#B3A68F",
    "Si": "#DAA520", "P": "#FF8000", "S": "#FFC000", "Cl": "#33FF33",
    "K": "#8F44D7", "Ca": "#3DFF00", "Mn": "#9C7AC7", "Fe": "#E06633",
    "Co": "#F090A0", "Ni": "#50D050", "Cu": "#C88033", "Zn": "#7D80B0",
    "Br": "#A52A2A", "Ag": "#C0C0C0", "Sn": "#668080", "I": "#9400D3",
    "Au": "#FFD123", "Pt": "#D0D0E0", "Pb": "#575961", "Hg": "#B8B8D0",
    "Ti": "#BFC2C7", "V": "#A6A6AB", "Cr": "#8A99C7", "Mo": "#52B7B7",
    "W": "#2194D6", "U": "#008FFF",
}
_DEFAULT_HEX = "#FF1493"

_AXIS_COLORS = {2: "#E69F00", 3: "#009E73", 4: "#0072B2", 6: "#CC79A7"}
_ROTO_COLOR = "#7570B3"
_MIRROR_COLOR = "#4682B4"
_GLIDE_COLOR = "#008080"
_CENTRE_COLOR = "#FF00FF"


def cpk_rgb(symbol: str) -> tuple[float, float, float]:
    hex_value = _CPK_HEX.get(symbol, _DEFAULT_HEX).lstrip("#")
    return tuple(int(hex_value[k : k + 2], 16) / 255.0 for k in (0, 2, 4))


def _tube(p1, p2, radius: float) -> pv.PolyData:
    line = pv.PolyData(np.array([p1, p2], dtype=float))
    line.lines = np.array([2, 0, 1])
    return line.tube(radius=radius, n_sides=12)


def _perpendicular(direction: np.ndarray) -> np.ndarray:
    perp = np.cross(direction, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(perp) < 1e-6:
        perp = np.cross(direction, np.array([0.0, 1.0, 0.0]))
    return perp / np.linalg.norm(perp)


def bond_mesh(positions, i: int, j: int, order: int):
    """Merged tube mesh for one bond, or None for a degenerate bond."""
    p1 = np.asarray(positions[i], dtype=float)
    p2 = np.asarray(positions[j], dtype=float)
    direction = p2 - p1
    length = float(np.linalg.norm(direction))
    if length < 1e-6:
        return None
    direction /= length
    if order == 2:
        offset = _perpendicular(direction) * _DOUBLE_OFFSET
        meshes = [_tube(p1 + offset, p2 + offset, BOND_RADIUS), _tube(p1 - offset, p2 - offset, BOND_RADIUS)]
    elif order == 3:
        offset = _perpendicular(direction) * _TRIPLE_OFFSET
        meshes = [
            _tube(p1, p2, BOND_RADIUS),
            _tube(p1 + offset, p2 + offset, BOND_RADIUS * 0.8),
            _tube(p1 - offset, p2 - offset, BOND_RADIUS * 0.8),
        ]
    else:
        meshes = [_tube(p1, p2, BOND_RADIUS)]
    if len(meshes) == 1:
        return meshes[0]
    return pv.merge(meshes)


def _glyph_mesh(positions, radii, colors=None) -> pv.PolyData:
    source = pv.PolyData(np.asarray(positions, dtype=float))
    source["radii"] = np.asarray(radii, dtype=float)
    if colors is not None:
        source["colors"] = np.asarray(colors, dtype=float)
    sphere = pv.Sphere(radius=1.0, theta_resolution=16, phi_resolution=16)
    return source.glyph(scale="radii", geom=sphere, orient=False)


class SceneView:
    def __init__(self, plotter):
        self.plotter = plotter
        self._elements: list[str] = []
        self._positions = np.zeros((0, 3))
        self._bonds: list[tuple[int, int, int]] = []
        self._atom_src: pv.PolyData | None = None
        self._atom_actor = None
        self._bond_actors: dict[int, object] = {}
        self._label_actors: list = []
        self._selection_actor = None
        self._static_actors: list = []
        self._element_actors: list = []
        self._symmetry_elements: list = []
        self._cell = np.eye(3)

    # -- full build ---------------------------------------------------------

    def build(self, elements, positions, bonds, cell, show_labels: bool = False, selection=()) -> None:
        self._elements = list(elements)
        self._positions = np.asarray(positions, dtype=float).reshape(-1, 3)
        self._bonds = list(bonds)
        self._cell = np.asarray(cell, dtype=float)
        self._bond_actors = {}
        self._label_actors = []
        self._selection_actor = None
        self._static_actors = []
        self._element_actors = []
        self.plotter.clear()
        self.plotter.set_background("#919191")
        self.plotter.add_light(pv.Light(position=(5, 5, 15), light_type="cameralight", intensity=1.0))
        self._draw_cell()
        self._draw_atoms()
        for key in range(len(self._bonds)):
            self._draw_bond(key)
        if show_labels:
            self._draw_labels()
        self.set_selection(selection)
        self._draw_elements()

    def _draw_atoms(self) -> None:
        if len(self._positions) == 0:
            self._atom_src = None
            self._atom_actor = None
            return
        radii = [geometry.vdw_radius(e) * 0.3 for e in self._elements]
        colors = [cpk_rgb(e) for e in self._elements]
        self._atom_src = pv.PolyData(self._positions.copy())
        self._atom_src["radii"] = np.array(radii)
        self._atom_src["colors"] = np.array(colors)
        sphere = pv.Sphere(radius=1.0, theta_resolution=16, phi_resolution=16)
        glyphs = self._atom_src.glyph(scale="radii", geom=sphere, orient=False)
        self._atom_actor = self.plotter.add_mesh(
            glyphs, scalars="colors", rgb=True, name="atoms", **MESH_PROPS
        )

    def _draw_bond(self, key: int) -> None:
        old = self._bond_actors.pop(key, None)
        if old is not None:
            self.plotter.remove_actor(old)
        i, j, order = self._bonds[key]
        mesh = bond_mesh(self._positions, i, j, order)
        if mesh is None:
            return
        self._bond_actors[key] = self.plotter.add_mesh(
            mesh, color="grey", name=f"bond_{key}", **MESH_PROPS
        )

    def _draw_labels(self) -> None:
        for actor in self._label_actors:
            self.plotter.remove_actor(actor)
        self._label_actors = []
        for index, point in enumerate(self._positions):
            actor = self.plotter.add_point_labels(
                [point], [str(index)], point_size=0, font_size=12,
                text_color="#0066CC", always_visible=True, shape=None,
            )
            self._label_actors.append(actor)

    def _draw_cell(self) -> None:
        cell = self._cell
        origin = np.zeros(3)
        corners = [
            origin, cell[0], cell[1], cell[2],
            cell[0] + cell[1], cell[0] + cell[2], cell[1] + cell[2],
            cell[0] + cell[1] + cell[2],
        ]
        self._static_actors.append(
            self.plotter.add_point_labels(
                [origin], ["O"], point_size=0, font_size=16, text_color="white",
                always_visible=True, shape=None, show_points=False,
            )
        )
        for end, color, label in ((1, "red", "a"), (2, "green", "b"), (3, "blue", "c")):
            self._static_actors.append(
                self.plotter.add_lines(np.array([corners[0], corners[end]]), color=color, width=5)
            )
            self._static_actors.append(
                self.plotter.add_point_labels(
                    [corners[end]], [label], point_size=0, font_size=20, text_color=color,
                    bold=True, always_visible=True, shape=None,
                )
            )
        for start, end in ((1, 4), (1, 5), (2, 4), (2, 6), (3, 5), (3, 6), (4, 7), (5, 7), (6, 7)):
            self._static_actors.append(
                self.plotter.add_lines(np.array([corners[start], corners[end]]), color="white", width=3)
            )

    # -- in-place updates ------------------------------------------------------

    def update_positions(self, positions, moved) -> None:
        """Move atoms live during a drag; only affected bond tubes are rebuilt."""
        self._positions = np.asarray(positions, dtype=float).reshape(-1, 3)
        if self._atom_src is not None and len(self._positions):
            self._atom_src.points = self._positions.copy()
            sphere = pv.Sphere(radius=1.0, theta_resolution=16, phi_resolution=16)
            glyphs = self._atom_src.glyph(scale="radii", geom=sphere, orient=False)
            try:
                self._atom_actor.mapper.SetInputData(glyphs)
            except Exception:
                self.plotter.remove_actor(self._atom_actor)
                self._atom_actor = self.plotter.add_mesh(
                    glyphs, scalars="colors", rgb=True, name="atoms", **MESH_PROPS
                )
        moved_set = {int(i) for i in moved}
        for key, (i, j, _order) in enumerate(self._bonds):
            if i in moved_set or j in moved_set:
                self._draw_bond(key)
        if self._selection_actor is not None:
            self._redraw_selection()

    # -- selection -------------------------------------------------------------

    _selection_indices: tuple = ()

    def set_selection(self, indices) -> None:
        self._selection_indices = tuple(int(i) for i in indices)
        self._redraw_selection()

    def _redraw_selection(self) -> None:
        if self._selection_actor is not None:
            self.plotter.remove_actor(self._selection_actor)
            self._selection_actor = None
        indices = [i for i in self._selection_indices if 0 <= i < len(self._positions)]
        if not indices:
            return
        radii = [geometry.vdw_radius(self._elements[i]) * 0.39 for i in indices]
        glyphs = _glyph_mesh(self._positions[indices], radii)
        self._selection_actor = self.plotter.add_mesh(
            glyphs, color="yellow", opacity=0.3, pickable=False, name="selection_markers"
        )

    # -- symmetry elements -------------------------------------------------------

    def set_symmetry_elements(self, elements, cell) -> None:
        self._symmetry_elements = list(elements)
        self._cell = np.asarray(cell, dtype=float)
        self._draw_elements()

    def clear_symmetry_elements(self) -> None:
        self._symmetry_elements = []
        self._draw_elements()

    def _draw_elements(self) -> None:
        for actor in self._element_actors:
            self.plotter.remove_actor(actor)
        self._element_actors = []
        cell = self._cell
        for element in self._symmetry_elements:
            if isinstance(element, elements3d.PlaneElement):
                polygon = elements3d.plane_polygon(element.normal, element.offset)
                if len(polygon) < 3:
                    continue
                points = np.array(polygon) @ cell
                faces = np.concatenate([[len(points)], np.arange(len(points))])
                mesh = pv.PolyData(points, faces=faces)
                color = _GLIDE_COLOR if element.glide else _MIRROR_COLOR
                self._element_actors.append(
                    self.plotter.add_mesh(mesh, color=color, opacity=0.35, pickable=False)
                )
            elif isinstance(element, (elements3d.AxisElement, elements3d.RotoInversionElement)):
                segment = elements3d.clip_axis_to_cell(element.point, element.direction)
                if segment is None:
                    continue
                start, end = (np.asarray(p) @ cell for p in segment)
                if isinstance(element, elements3d.RotoInversionElement):
                    color, dashed = _ROTO_COLOR, False
                else:
                    color, dashed = _AXIS_COLORS.get(element.order, _ROTO_COLOR), element.screw
                self._element_actors.append(
                    self.plotter.add_mesh(
                        _axis_mesh(start, end, dashed), color=color, line_width=3, pickable=False
                    )
                )
                if isinstance(element, elements3d.RotoInversionElement):
                    centre = np.asarray(element.point) @ cell
                    self._element_actors.append(
                        self.plotter.add_mesh(
                            pv.Icosahedron(radius=0.09, center=centre),
                            color=_CENTRE_COLOR, pickable=False,
                        )
                    )
            elif isinstance(element, elements3d.CentreElement):
                centre = np.asarray(element.point) @ cell
                self._element_actors.append(
                    self.plotter.add_mesh(
                        pv.Icosahedron(radius=0.09, center=centre),
                        color=_CENTRE_COLOR, pickable=False,
                    )
                )


def _axis_mesh(start, end, dashed: bool) -> pv.PolyData:
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    if not dashed:
        mesh = pv.PolyData(np.array([start, end]))
        mesh.lines = np.array([2, 0, 1])
        return mesh
    points = []
    lines = []
    cycles = 9
    for k in range(cycles):
        t0 = k / cycles
        t1 = t0 + 0.55 / cycles
        base = len(points)
        points.extend([start + (end - start) * t0, start + (end - start) * t1])
        lines.extend([2, base, base + 1])
    mesh = pv.PolyData(np.array(points))
    mesh.lines = np.array(lines)
    return mesh
