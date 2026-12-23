"""Overlay rendering on the host's main 3D view.

The host owns the molecule and its rendering: a structure is handed
over by assigning ``context.current_molecule``, and during a drag the
positions are written into that molecule's conformer in place (with the
host's picking array kept in step).  This module manages only the
plugin's own actors on the host plotter -- the cell box, symmetry
elements, atom-index labels and selection highlights -- under stable
names, so they can be removed again at any time.

The host clears the whole plotter on every redraw of its own, so the
overlay actors are rebuilt from the desired state recorded here after
every redraw the plugin triggers; an overlay wiped by a host-side
redraw reappears at the plugin's next refresh.
"""

from __future__ import annotations

import logging
import time

import numpy as np
import pyvista as pv

from . import elements3d, geometry

ACTOR_PREFIX = "cell_editor"
BOX_LINE_NAME = ACTOR_PREFIX + "_box_line_{}"
BOX_AXIS_LABEL_NAME = ACTOR_PREFIX + "_box_label_{}"
BOX_ORIGIN_NAME = ACTOR_PREFIX + "_box_origin"
LABELS_NAME = ACTOR_PREFIX + "_atom_labels"
SELECTION_NAME = ACTOR_PREFIX + "_selection"
PRIMARY_SELECTION_NAME = ACTOR_PREFIX + "_selection_primary"
ELEMENT_NAME = ACTOR_PREFIX + "_element_{}"

_AXIS_COLORS = {2: "#E69F00", 3: "#009E73", 4: "#0072B2", 6: "#CC79A7"}
_ROTO_COLOR = "#7570B3"
_MIRROR_COLOR = "#4682B4"
_GLIDE_COLOR = "#008080"
_CENTRE_COLOR = "#FF00FF"

_DRAG_REDRAW_INTERVAL = 0.033
_REALTIME_DRAG_MAX_ATOMS = 300


def _glyph_mesh(positions, radii) -> pv.PolyData:
    source = pv.PolyData(np.asarray(positions, dtype=float))
    source["radii"] = np.asarray(radii, dtype=float)
    sphere = pv.Sphere(radius=1.0, theta_resolution=16, phi_resolution=16)
    return source.glyph(scale="radii", geom=sphere, orient=False)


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


def _joined(parts) -> pv.PolyData:
    """One mesh of many polygons (point arrays) or line meshes."""
    points, cells, start = [], [], 0
    polygons = isinstance(parts[0], np.ndarray)
    for part in parts:
        corners = part if polygons else np.asarray(part.points)
        if polygons:
            cells.append(np.concatenate([[len(part)], start + np.arange(len(part))]))
        else:  # segments: 2, i, j
            segments = np.asarray(part.lines).reshape(-1, 3).copy()
            segments[:, 1:] += start
            cells.append(segments.ravel())
        points.append(corners)
        start += len(corners)
    if polygons:
        return pv.PolyData(np.vstack(points), faces=np.concatenate(cells))
    mesh = pv.PolyData(np.vstack(points))
    mesh.lines = np.concatenate(cells)
    return mesh


def _cell_corners(cell: np.ndarray) -> list[np.ndarray]:
    origin = np.zeros(3)
    return [
        origin, cell[0], cell[1], cell[2],
        cell[0] + cell[1], cell[0] + cell[2], cell[1] + cell[2],
        cell[0] + cell[1] + cell[2],
    ]


class HostScene:
    """Desired-state overlay manager bound to the host plotter."""

    def __init__(self, context=None):
        self.context = context
        self._enabled = False
        self._actor_names: list[str] = []
        self._display_elements: list[str] = []
        self._display_positions = np.zeros((0, 3))
        self._box_cell: np.ndarray | None = None
        self._labels_enabled = False
        self._selection_indices: tuple = ()
        self._primary_indices: tuple = ()
        self._symmetry_elements: list = []
        self._elements_cell: np.ndarray | None = None
        self._drag_last_redraw = 0.0
        self._drag_redraw_pending = False
        self._drag_generation = 0

    # -- host access ----------------------------------------------------

    def _main_window(self):
        context = self.context
        if context is None:
            return None
        getter = getattr(context, "get_main_window", None)
        if callable(getter):
            try:
                window = getter()
            except Exception:
                window = None
            if window is not None:
                return window
        return getattr(context, "main_window", None)

    @property
    def plotter(self):
        context = self.context
        if context is not None:
            plotter = getattr(context, "plotter", None)
            if plotter is not None:
                return plotter
        window = self._main_window()
        if window is not None:
            plotter = getattr(window, "plotter", None)
            if plotter is not None:
                return plotter
            manager = getattr(window, "view_3d_manager", None)
            if manager is not None:
                return getattr(manager, "plotter", None)
        return None

    def filter_target(self):
        plotter = self.plotter
        if plotter is None:
            return None
        return getattr(plotter, "interactor", None) or plotter

    # -- activation -------------------------------------------------------

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        if not self._enabled:
            self._remove_actors()

    # -- structure handoff --------------------------------------------------

    def set_display(self, elements, positions, cell) -> None:
        self._display_elements = list(elements)
        self._display_positions = np.asarray(positions, dtype=float).reshape(-1, 3)
        self._box_cell = np.asarray(cell, dtype=float)

    def push_structure(self, mol, elements, positions, cell) -> None:
        self.set_display(elements, positions, cell)
        context = self.context
        if context is not None:
            try:
                context.current_molecule = mol
            except Exception:
                pass
        self.refresh_overlays()

    def current_molecule(self):
        if self.context is None:
            return None
        return getattr(self.context, "current_molecule", None)

    def write_positions(self, cart) -> None:
        cart = np.asarray(cart, dtype=float)
        mol = self.current_molecule()
        if mol is not None:
            try:
                conformer = mol.GetConformer()
                if conformer.GetNumAtoms() == len(cart):
                    conformer.SetPositions(cart)
            except Exception:
                pass
        window = self._main_window()
        manager = getattr(window, "view_3d_manager", None) if window is not None else None
        if manager is not None:
            try:
                manager.atom_positions_3d = cart.copy()
            except Exception:
                pass

    def redraw_host(self) -> None:
        refreshed = False
        context = self.context
        if context is not None:
            refresh = getattr(context, "refresh_3d_view", None)
            if callable(refresh):
                try:
                    refresh()
                    refreshed = True
                except Exception:
                    refreshed = False
        if not refreshed:
            window = self._main_window()
            manager = getattr(window, "view_3d_manager", None) if window is not None else None
            mol = self.current_molecule()
            if manager is not None and mol is not None:
                try:
                    manager.draw_molecule_3d(mol)
                except Exception:
                    pass
        self.refresh_overlays()

    # -- drag updates ---------------------------------------------------------
    # Redraw throttling mirrors the host's own realtime drag: redraws are
    # throttled and deferred so frames cannot pile up, and large systems
    # redraw only when the drag ends.

    def update_positions(self, positions, moved) -> None:
        self._display_positions = np.asarray(positions, dtype=float).reshape(-1, 3)
        self.write_positions(self._display_positions)
        self._request_drag_redraw()

    def _request_drag_redraw(self) -> None:
        if len(self._display_positions) > _REALTIME_DRAG_MAX_ATOMS:
            return
        now = time.monotonic()
        if now - self._drag_last_redraw >= _DRAG_REDRAW_INTERVAL:
            self._drag_last_redraw = now
            self.redraw_host()
            return
        if self._drag_redraw_pending:
            return
        self._drag_redraw_pending = True
        generation = self._drag_generation
        try:
            from PySide6.QtCore import QTimer

            QTimer.singleShot(0, lambda: self._flush_drag_redraw(generation))
        except Exception:
            self._drag_redraw_pending = False

    def _flush_drag_redraw(self, generation: int) -> None:
        self._drag_redraw_pending = False
        if generation != self._drag_generation:
            return
        self._drag_last_redraw = time.monotonic()
        self.redraw_host()

    def finish_drag(self) -> None:
        self._drag_generation += 1
        self._drag_redraw_pending = False
        self._drag_last_redraw = time.monotonic()
        self.redraw_host()

    # -- desired overlay state --------------------------------------------------

    def set_labels_enabled(self, enabled: bool) -> None:
        self._labels_enabled = bool(enabled)

    def set_selection(self, indices, primary=()) -> None:
        """Highlight *indices*; *primary* ones (the atom being edited) stand out."""
        self._selection_indices = tuple(int(i) for i in indices)
        self._primary_indices = tuple(int(i) for i in primary)
        self.refresh_overlays()

    def set_symmetry_elements(self, elements, cell) -> None:
        self._symmetry_elements = list(elements)
        self._elements_cell = np.asarray(cell, dtype=float)
        self.refresh_overlays()

    def clear_symmetry_elements(self) -> None:
        self._symmetry_elements = []
        self._elements_cell = None
        self.refresh_overlays()

    def clear_overlays(self) -> None:
        self._selection_indices = ()
        self._primary_indices = ()
        self._symmetry_elements = []
        self._elements_cell = None
        self._labels_enabled = False
        self._remove_actors()

    # -- overlay actors -----------------------------------------------------------

    def refresh_overlays(self) -> None:
        self._remove_actors()
        if not self._enabled:
            return
        plotter = self.plotter
        if plotter is None:
            return
        if self._box_cell is not None:
            self._add_box(plotter, self._box_cell)
        if self._labels_enabled and len(self._display_positions):
            self._add_labels(plotter, self._display_positions)
        self._add_selection(plotter)
        if self._symmetry_elements and self._elements_cell is not None:
            self._add_elements(plotter, self._symmetry_elements, self._elements_cell)
        try:
            plotter.render()
        except Exception:
            pass

    def _remove_actors(self) -> None:
        plotter = self.plotter
        names, self._actor_names = self._actor_names, []
        if plotter is None:
            return
        for name in names:
            try:
                plotter.remove_actor(name, render=False)
            except TypeError:
                try:
                    plotter.remove_actor(name)
                except Exception:
                    pass
            except Exception:
                pass

    def _track(self, name) -> None:
        if name is not None:
            self._actor_names.append(name)

    def _add_box(self, plotter, cell: np.ndarray) -> None:
        corners = _cell_corners(cell)
        try:
            plotter.add_point_labels(
                [corners[0]], ["O"], point_size=0, font_size=16, text_color="white",
                always_visible=True, shape=None, show_points=False, name=BOX_ORIGIN_NAME,
            )
            self._track(BOX_ORIGIN_NAME)
        except Exception:
            pass
        index = 0
        for end, color, label in ((1, "red", "a"), (2, "green", "b"), (3, "blue", "c")):
            name = BOX_LINE_NAME.format(index)
            index += 1
            try:
                plotter.add_lines(np.array([corners[0], corners[end]]), color=color, width=5, name=name)
                self._track(name)
            except Exception:
                pass
            name = BOX_AXIS_LABEL_NAME.format(label)
            try:
                plotter.add_point_labels(
                    [corners[end]], [label], point_size=0, font_size=20, text_color=color,
                    bold=True, always_visible=True, shape=None, name=name,
                )
                self._track(name)
            except Exception:
                pass
        for start, end in ((1, 4), (1, 5), (2, 4), (2, 6), (3, 5), (3, 6), (4, 7), (5, 7), (6, 7)):
            name = BOX_LINE_NAME.format(index)
            index += 1
            try:
                plotter.add_lines(np.array([corners[start], corners[end]]), color="white", width=3, name=name)
                self._track(name)
            except Exception:
                pass

    def _add_labels(self, plotter, positions) -> None:
        labels = [str(i) for i in range(len(positions))]
        try:
            plotter.add_point_labels(
                positions, labels, point_size=0, font_size=12,
                text_color="#0066CC", always_visible=True, shape=None, name=LABELS_NAME,
            )
            self._track(LABELS_NAME)
        except Exception:
            pass

    def _add_selection(self, plotter) -> None:
        count = len(self._display_positions)
        primary = [i for i in self._primary_indices if 0 <= i < count]
        others = [
            i for i in self._selection_indices if 0 <= i < count and i not in primary
        ]
        # The host draws atoms at 0.3 x the vdW radius; the halo must clear that.
        for name, indices, scale, colour, opacity in (
            (SELECTION_NAME, others, 0.42, "yellow", 0.45),
            (PRIMARY_SELECTION_NAME, primary, 0.48, "orange", 0.6),
        ):
            if not indices:
                continue
            radii = [geometry.vdw_radius(self._display_elements[i]) * scale for i in indices]
            try:
                glyphs = _glyph_mesh(self._display_positions[indices], radii)
                plotter.add_mesh(
                    glyphs, color=colour, opacity=opacity, pickable=False, name=name,
                )
                self._track(name)
            except Exception:
                logging.debug("Selection highlight %s failed", name, exc_info=True)

    def _add_elements(self, plotter, elements, cell: np.ndarray) -> None:
        # One actor per kind and colour: a cubic cell holds hundreds of elements.
        planes: dict = {}
        axes: dict = {}
        centres: list = []
        for element in elements:
            if isinstance(element, elements3d.PlaneElement):
                polygon = elements3d.plane_polygon(element.normal, element.offset)
                if len(polygon) >= 3:
                    color = _GLIDE_COLOR if element.glide else _MIRROR_COLOR
                    planes.setdefault(color, []).append(np.array(polygon) @ cell)
            elif isinstance(element, elements3d.CentreElement):
                centres.append(np.asarray(element.point) @ cell)
            else:
                rotoinversion = isinstance(element, elements3d.RotoInversionElement)
                if rotoinversion:
                    centres.append(np.asarray(element.point) @ cell)
                segment = elements3d.clip_axis_to_cell(element.point, element.direction)
                if segment is None:
                    continue
                color = _ROTO_COLOR if rotoinversion else _AXIS_COLORS.get(element.order, _ROTO_COLOR)
                start, end = (np.asarray(p) @ cell for p in segment)
                axes.setdefault(color, []).append(
                    _axis_mesh(start, end, not rotoinversion and element.screw)
                )
        meshes = [
            (_joined(polygons), {"color": color, "opacity": 0.35}) for color, polygons in planes.items()
        ]
        meshes += [(_joined(lines), {"color": color, "line_width": 3}) for color, lines in axes.items()]
        if centres:
            meshes.append((_glyph_mesh(centres, [0.09] * len(centres)), {"color": _CENTRE_COLOR}))
        for index, (mesh, style) in enumerate(meshes):
            name = ELEMENT_NAME.format(index)
            try:
                plotter.add_mesh(mesh, pickable=False, name=name, **style)
                self._track(name)
            except Exception:
                logging.debug("Symmetry element %s failed", name, exc_info=True)
