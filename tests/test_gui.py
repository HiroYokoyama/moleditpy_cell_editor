import json

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyvistaqt")

from PySide6.QtCore import QPointF, QSignalBlocker, Qt
from PySide6.QtWidgets import QMainWindow, QSplitter, QWidget
from rdkit import Chem

from cell_editor import host
from cell_editor.model import DragSession, EditorModel
from cell_editor.render import (
    BOX_LINE_NAME,
    BOX_ORIGIN_NAME,
    LABELS_NAME,
    SELECTION_NAME,
)


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication

    application = QApplication.instance() or QApplication([])
    yield application


class FakeRenderer:
    """Orthographic stand-in for the VTK renderer projection calls."""

    WIDTH, HEIGHT, SCALE = 800, 600, 40.0

    def __init__(self):
        self.actors = {}
        self._world = (0.0, 0.0, 0.0, 1.0)
        self._display = (0.0, 0.0, 0.0)

    def SetWorldPoint(self, x, y, z, w):
        self._world = (x, y, z, w)

    def WorldToDisplay(self):
        x, y, z, _w = self._world
        self._display = (
            x * self.SCALE + self.WIDTH / 2,
            y * self.SCALE + self.HEIGHT / 2,
            z,
        )

    def GetDisplayPoint(self):
        return self._display

    def SetDisplayPoint(self, x, y, z):
        self._display = (x, y, z)

    def DisplayToWorld(self):
        x, y, z = self._display
        self._world = (
            (x - self.WIDTH / 2) / self.SCALE,
            (y - self.HEIGHT / 2) / self.SCALE,
            z,
            1.0,
        )

    def GetWorldPoint(self):
        return self._world


class FakeCamera:
    def __init__(self):
        self.position = (0.0, 0.0, 10.0)
        self.focal_point = (0.0, 0.0, 0.0)
        self.up = (0.0, 1.0, 0.0)


class FakePlotter(QWidget):
    """QWidget stand-in for the host plotter, recording overlay actors."""

    def __init__(self):
        super().__init__()
        self.renderer = FakeRenderer()
        self.camera = FakeCamera()
        self.interactor = self
        self.render_count = 0
        self.filter_log = []
        self.resize(FakeRenderer.WIDTH, FakeRenderer.HEIGHT)

    def add_lines(self, points, name=None, **kwargs):
        self.renderer.actors[name] = ("lines", np.asarray(points, dtype=float))
        return name

    def add_point_labels(self, points, labels, name=None, **kwargs):
        self.renderer.actors[name] = ("labels", list(labels))
        return name

    def add_mesh(self, mesh, name=None, **kwargs):
        self.renderer.actors[name] = ("mesh", mesh)
        return name

    def remove_actor(self, actor, **kwargs):
        if isinstance(actor, str) and actor in self.renderer.actors:
            del self.renderer.actors[actor]
            return True
        return False

    def render(self):
        self.render_count += 1

    def reset_camera(self):
        pass

    def installEventFilter(self, filter_obj):
        self.filter_log.append(("install", filter_obj))
        super().installEventFilter(filter_obj)

    def removeEventFilter(self, filter_obj):
        self.filter_log.append(("remove", filter_obj))
        super().removeEventFilter(filter_obj)


class FakeViewManager:
    def __init__(self, plotter):
        self.plotter = plotter
        self.atom_positions_3d = None
        self.draw_calls = 0

    def draw_molecule_3d(self, mol):
        self.draw_calls += 1


class FakeInitManager:
    def __init__(self, splitter):
        self.splitter = splitter


class FakeUIManager:
    """Mirrors the host's UIManager 2D-panel handling (ui/ui_manager.py)."""

    def __init__(self, host):
        self.host = host

    def minimize_2d_panel(self):
        sizes = self.host.init_manager.splitter.sizes()
        if sizes and sizes[0] > 0:
            self.host.init_manager.splitter.setSizes([0, sum(sizes)])


class FakeMainWindow(QMainWindow):
    def __init__(self, plotter, with_2d_editor=True):
        super().__init__()
        self.view_3d_manager = FakeViewManager(plotter)
        if with_2d_editor:
            splitter = QSplitter(Qt.Orientation.Horizontal)
            splitter.addWidget(QWidget())
            splitter.addWidget(QWidget())
            splitter.setSizes([600, 600])
            self.setCentralWidget(splitter)
            self.init_manager = FakeInitManager(splitter)
            self.ui_manager = FakeUIManager(self)


class FakeContext:
    def __init__(self, mol, main_window=None, plotter=None):
        self._mol = mol
        self._main_window = main_window
        self.plotter = plotter
        self.windows = {}
        self.checkpoints = 0
        self.modified = False
        self.messages = []
        self.menu_actions = []
        self.refresh_calls = 0
        self.camera_resets = 0

    @property
    def current_molecule(self):
        return self._mol

    @current_molecule.setter
    def current_molecule(self, mol):
        self._mol = mol

    def get_main_window(self):
        return self._main_window

    def get_window(self, window_id):
        return self.windows.get(window_id)

    def register_window(self, window_id, window):
        self.windows[window_id] = window

    def add_menu_action(self, path, fn):
        self.menu_actions.append((path, fn))

    def push_undo_checkpoint(self):
        self.checkpoints += 1

    def mark_project_modified(self):
        self.modified = True

    def show_status_message(self, message, timeout=0):
        self.messages.append(message)

    def refresh_3d_view(self):
        self.refresh_calls += 1

    def reset_3d_camera(self):
        self.camera_resets += 1

    def get_selected_atom_indices(self):
        return []


def make_water_mol(cell=None):
    mol = Chem.RWMol()
    oxygen = mol.AddAtom(Chem.Atom(8))
    h1 = mol.AddAtom(Chem.Atom(1))
    h2 = mol.AddAtom(Chem.Atom(1))
    mol.AddBond(oxygen, h1, Chem.BondType.SINGLE)
    mol.AddBond(oxygen, h2, Chem.BondType.SINGLE)
    conformer = Chem.Conformer(3)
    for index, point in enumerate([(5.0, 5.0, 5.0), (5.96, 5.0, 5.0), (4.72, 5.76, 5.0)]):
        conformer.SetAtomPosition(index, Chem.rdGeometry.Point3D(*point))
    mol.AddConformer(conformer, assignId=True)
    result = mol.GetMol()
    if cell is not None:
        result.SetProp(host.CELL_PROPERTY, host.cell_property_value(cell))
    return result


def make_rig(mol, with_2d_editor=True):
    plotter = FakePlotter()
    main_window = FakeMainWindow(plotter, with_2d_editor=with_2d_editor)
    context = FakeContext(mol, main_window=main_window, plotter=plotter)
    return context, main_window, plotter


def make_panel(context):
    from cell_editor.window import CellEditorPanel

    panel = CellEditorPanel(context=context)
    panel.set_active(True)
    return panel


class StubEvent:
    def __init__(self, x, y):
        self._position = QPointF(x, y)

    def position(self):
        return self._position

    def button(self):
        return Qt.MouseButton.LeftButton


def qt_coords_for(point):
    x = point[0] * FakeRenderer.SCALE + FakeRenderer.WIDTH / 2
    y = FakeRenderer.HEIGHT - (point[1] * FakeRenderer.SCALE + FakeRenderer.HEIGHT / 2)
    return x, y


def overlay_names(plotter):
    return {name for name in plotter.renderer.actors if name.startswith("cell_editor")}


def test_panel_loads_current_molecule(app):
    context, _mw, _plotter = make_rig(make_water_mol())
    panel = make_panel(context)
    try:
        assert panel.model is not None
        assert len(panel.model) == 3
        assert panel.model.space_group == 1
        assert "Asymmetric unit: 3 atoms" in panel.summary_label.text()
    finally:
        panel.set_active(False)
        panel.close()


def test_panel_initializes_cell_from_property(app):
    context, _mw, _plotter = make_rig(make_water_mol(cell=np.eye(3) * 12.0))
    panel = make_panel(context)
    try:
        lengths, angles = panel.model.cell_parameters()
        assert lengths == pytest.approx((12.0, 12.0, 12.0))
        assert angles == pytest.approx((90.0, 90.0, 90.0))
    finally:
        panel.set_active(False)
        panel.close()


def test_launch_docks_right_pushes_structure_and_overlays(app):
    import cell_editor

    context, main_window, plotter = make_rig(make_water_mol())
    main_window.show()
    splitter = main_window.init_manager.splitter
    assert splitter.sizes()[0] > 0
    cell_editor.initialize(context)
    launch = context.menu_actions[0][1]
    dock = launch()
    try:
        assert context.windows[cell_editor._WINDOW_ID] is dock
        assert main_window.dockWidgetArea(dock) == Qt.DockWidgetArea.RightDockWidgetArea
        assert splitter.sizes()[0] == 0
        panel = dock.widget()
        assert panel._active
        mol = context.current_molecule
        assert mol.HasProp(host.CELL_PROPERTY)
        assert mol.GetNumAtoms() == 3
        names = overlay_names(plotter)
        assert {BOX_LINE_NAME.format(i) for i in range(12)} <= names
        assert BOX_ORIGIN_NAME in names
        assert LABELS_NAME not in names  # atom numbers are off by default
        panel.toggle_indices_button.setChecked(True)
        assert LABELS_NAME in overlay_names(plotter)
        assert [entry for entry, _f in plotter.filter_log] == ["install"]
    finally:
        main_window.close()


def test_launch_toggle_hides_panel_and_removes_overlays(app):
    import cell_editor

    context, main_window, plotter = make_rig(make_water_mol())
    main_window.show()
    cell_editor.initialize(context)
    launch = context.menu_actions[0][1]
    dock = launch()
    try:
        splitter = main_window.init_manager.splitter
        sizes_open = splitter.sizes()
        assert sizes_open[0] == 0
        assert overlay_names(plotter)
        assert launch() is dock
        assert not dock.isVisible()
        assert splitter.sizes() == sizes_open
        assert overlay_names(plotter) == set()
        assert [entry for entry, _f in plotter.filter_log] == ["install", "remove"]
        assert launch() is dock
        assert dock.isVisible()
        assert splitter.sizes() == sizes_open
        assert overlay_names(plotter)
        assert [entry for entry, _f in plotter.filter_log] == ["install", "remove", "install"]
    finally:
        main_window.close()


def test_launch_without_2d_editor_still_works(app):
    import cell_editor

    context, main_window, plotter = make_rig(make_water_mol(), with_2d_editor=False)
    main_window.show()
    cell_editor.initialize(context)
    launch = context.menu_actions[0][1]
    dock = launch()
    try:
        assert main_window.dockWidgetArea(dock) == Qt.DockWidgetArea.RightDockWidgetArea
        panel = dock.widget()
        assert panel._active
        assert overlay_names(plotter)
        assert launch() is dock
        assert not dock.isVisible()
        assert overlay_names(plotter) == set()
        assert launch() is dock
        assert dock.isVisible()
        assert overlay_names(plotter)
    finally:
        main_window.close()


def test_drag_session_commit_and_apply_to_host(app):
    context, _mw, _plotter = make_rig(make_water_mol())
    panel = make_panel(context)
    try:
        start_x = float(panel.model.positions[0][0])
        session = DragSession(panel.model, [0])
        session.apply_delta(np.array([1.0, 0.0, 0.0]))
        display = panel.model.generated()
        panel.scene.update_positions(display.cart, [0, 1, 2])
        session.commit()
        assert panel.model.can_undo

        panel.apply_to_host()
        mol = context.current_molecule
        assert mol.HasProp(host.CELL_PROPERTY)
        payload = json.loads(mol.GetProp(host.CELL_PROPERTY))
        assert payload["pbc"] == [True, True, True]
        assert payload["origin"] == [0, 0, 0]
        assert np.array(payload["lattice"]).shape == (3, 3)
        assert context.checkpoints == 1
        assert context.modified
        position = mol.GetConformer().GetAtomPosition(0)
        assert position.x == pytest.approx(start_x + 1.0)
        assert mol.GetNumAtoms() == 3
    finally:
        panel.set_active(False)
        panel.close()


def test_space_group_switch_rebuilds_structure_and_overlays(app):
    pytest.importorskip("spglib")
    context, _mw, plotter = make_rig(make_water_mol())
    panel = make_panel(context)
    try:
        row = next(
            r for r in range(panel.group_combo.count())
            if panel.group_combo.itemData(r) == 14
        )
        panel._on_group_activated(row)
        assert panel.model.space_group == 14
        assert panel.ops_list.count() == 4
        assert "operations: 4" in panel.ops_header.text()
        assert context.current_molecule.GetNumAtoms() == 12
        panel.select_generated_atom(0)
        assert "operation 1" in panel.info_label.text()
        assert panel._op_highlight == 0
        panel._on_op_selected(1)
        assert panel._op_highlight == 1
        assert len(panel.scene._selection_indices) > 0
        assert SELECTION_NAME in plotter.renderer.actors
        panel.elements_master.setChecked(True)
        assert any(
            name.startswith("cell_editor_element_") for name in overlay_names(plotter)
        )
        panel.elements_master.setChecked(False)
        assert not any(
            name.startswith("cell_editor_element_") for name in overlay_names(plotter)
        )
    finally:
        panel.set_active(False)
        panel.close()


def test_drag_commit_writes_positions_once_with_one_checkpoint(app):
    context, _mw, _plotter = make_rig(make_water_mol())
    panel = make_panel(context)
    try:
        start_model_x = float(panel.model.positions[0][0])
        host_mol = context.current_molecule
        start_host_x = host_mol.GetConformer().GetAtomPosition(0).x
        point = panel._current_display.cart[0]
        x, y = qt_coords_for(point)
        assert panel._press_event(StubEvent(x, y))
        assert panel._move_event(StubEvent(x + FakeRenderer.SCALE, y))
        moved_x = context.current_molecule.GetConformer().GetAtomPosition(0).x
        assert moved_x == pytest.approx(start_host_x + 1.0)
        assert context.checkpoints == 0
        assert not context.modified
        assert panel._release_event(StubEvent(x + FakeRenderer.SCALE, y))
        assert context.checkpoints == 1
        assert context.modified
        assert float(panel.model.positions[0][0]) == pytest.approx(start_model_x + 1.0)
        assert panel.model.can_undo
        final_x = context.current_molecule.GetConformer().GetAtomPosition(0).x
        assert final_x == pytest.approx(start_host_x + 1.0)
    finally:
        panel.set_active(False)
        panel.close()


def test_drag_escape_restores_positions_without_checkpoint(app):
    context, _mw, _plotter = make_rig(make_water_mol())
    panel = make_panel(context)
    try:
        start_model_x = float(panel.model.positions[0][0])
        start_host_x = context.current_molecule.GetConformer().GetAtomPosition(0).x
        point = panel._current_display.cart[0]
        x, y = qt_coords_for(point)
        assert panel._press_event(StubEvent(x, y))
        assert panel._move_event(StubEvent(x + FakeRenderer.SCALE, y))
        moved_x = context.current_molecule.GetConformer().GetAtomPosition(0).x
        assert moved_x == pytest.approx(start_host_x + 1.0)
        assert panel._escape_event()
        restored_x = context.current_molecule.GetConformer().GetAtomPosition(0).x
        assert restored_x == pytest.approx(start_host_x)
        assert float(panel.model.positions[0][0]) == pytest.approx(start_model_x)
        assert context.checkpoints == 0
        assert not context.modified
        assert not panel.model.can_undo
    finally:
        panel.set_active(False)
        panel.close()


def test_hiding_with_supercell_restores_unit_cell(app):
    context, _mw, plotter = make_rig(make_water_mol())
    panel = make_panel(context)
    try:
        panel.supercell_checkbox.setChecked(True)
        panel.supercell_spinboxes["a"].setValue(2)
        assert context.current_molecule.GetNumAtoms() == 6
        panel.set_active(False)
        assert context.current_molecule.GetNumAtoms() == 3
        assert overlay_names(plotter) == set()
    finally:
        panel.close()


def test_apply_supercell_as_new_cell(app):
    context, _mw, _plotter = make_rig(make_water_mol(cell=np.eye(3) * 10.0))
    panel = make_panel(context)
    try:
        assert not panel.apply_supercell_button.isEnabled()
        panel.supercell_checkbox.setChecked(True)
        assert not panel.apply_supercell_button.isEnabled()
        panel.supercell_spinboxes["a"].setValue(2)
        assert panel.apply_supercell_button.isEnabled()
        assert context.current_molecule.GetNumAtoms() == 6
        assert context.checkpoints == 0
        panel.apply_supercell_button.click()
        assert len(panel.model) == 6
        assert panel.model.space_group == 1
        lengths, _angles = panel.model.cell_parameters()
        assert lengths == pytest.approx((20.0, 10.0, 10.0))
        assert panel.param_inputs["a"].value() == pytest.approx(20.0)
        mol = context.current_molecule
        assert mol.GetNumAtoms() == 6
        payload = json.loads(mol.GetProp(host.CELL_PROPERTY))
        assert np.array(payload["lattice"]) == pytest.approx(
            np.array([[20.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
        )
        assert context.checkpoints == 1
        assert context.modified
        assert panel.model.can_undo
        for sb in panel.supercell_spinboxes.values():
            assert sb.value() == 1
        assert not panel.supercell_checkbox.isChecked()
        assert not panel.apply_supercell_button.isEnabled()
        assert "Asymmetric unit: 6 atoms" in panel.summary_label.text()
    finally:
        panel.set_active(False)
        panel.close()


def test_apply_supercell_over_atom_limit_is_refused(app):
    context, _mw, _plotter = make_rig(make_water_mol())
    panel = make_panel(context)
    try:
        positions = np.array([[float(i), 0.0, 0.0] for i in range(11)])
        big = EditorModel(
            elements=["H"] * 11, positions=positions, cell=np.eye(3) * 20.0
        )
        panel.set_model(big)
        with QSignalBlocker(panel.supercell_checkbox):
            panel.supercell_checkbox.setChecked(True)
        for sb in panel.supercell_spinboxes.values():
            with QSignalBlocker(sb):
                sb.setValue(10)
        assert panel._supercell_active()
        panel.apply_supercell_as_cell()
        assert len(panel.model) == 11
        assert panel.model.cell == pytest.approx(np.eye(3) * 20.0)
        assert not panel.model.can_undo
        assert "10000" in panel.info_label.text()
        assert panel.supercell_spinboxes["a"].value() == 10
        assert panel.supercell_checkbox.isChecked()
    finally:
        panel.set_active(False)
        panel.close()


def test_initialize_registers_menu_action(app):
    import cell_editor

    context = FakeContext(make_water_mol())
    cell_editor.initialize(context)
    assert [path for path, _fn in context.menu_actions] == ["3D Edit/Cell Editor..."]
    assert cell_editor.PLUGIN_NAME == "Cell Editor"
    assert cell_editor.PLUGIN_VERSION == "0.5.1"


def test_build_tab_prototype_symmetry_and_undo(app):
    pytest.importorskip("spglib")
    context, _mw, _plotter = make_rig(make_water_mol())
    panel = make_panel(context)
    try:
        tab = panel.build_tab
        assert panel.control_tabs.tabText(1) == "Build"
        tab.proto_combo.setCurrentText("Rocksalt (NaCl)")
        tab.element_edits[0].setText("Mg")
        tab.element_edits[1].setText("O")
        tab.proto_a.setValue(4.212)
        before = context.checkpoints
        tab.build_proto_button.click()
        assert panel.model.space_group == 225
        assert sorted(panel.model.elements) == ["Mg", "O"]
        assert context.current_molecule.GetNumAtoms() == 8
        assert context.checkpoints == before + 1
        assert "MgO, Z = 4" in panel.summary_label.text()
        assert panel.param_inputs["a"].value() == pytest.approx(4.212)

        tab.primitive_button.click()
        assert len(panel.model) == 2 and panel.model.space_group == 1
        tab.find_symmetry_button.click()
        assert panel.model.space_group == 225
        assert context.current_molecule.GetNumAtoms() == 8

        tab.set_matrix([[2, 0, 0], [0, 1, 0], [0, 0, 1]])
        tab.apply_matrix_button.click()
        assert len(panel.model) == 16

        tab.miller[2].setValue(1)
        tab.slab_layers.setValue(2)
        tab.slab_vacuum.setValue(10.0)
        tab.slab_button.click()
        assert len(panel.model) == 4  # rocksalt (001): one Mg and one O per layer
        assert panel.model.space_group == 1

        panel.undo()
        assert len(panel.model) == 16
    finally:
        panel.set_active(False)
        panel.close()


def test_build_tab_singular_matrix_is_disabled(app):
    context, _mw, _plotter = make_rig(make_water_mol())
    panel = make_panel(context)
    try:
        tab = panel.build_tab
        tab.set_matrix([[1, 0, 0], [1, 0, 0], [0, 0, 1]])
        assert not tab.apply_matrix_button.isEnabled()
        assert "Determinant 0" in tab.det_label.text()
    finally:
        panel.set_active(False)
        panel.close()


def test_export_and_load_poscar(app, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    context, _mw, _plotter = make_rig(make_water_mol(cell=np.eye(3) * 10.0))
    panel = make_panel(context)
    try:
        target = tmp_path / "water.vasp"
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName",
            staticmethod(lambda *a, **k: (str(target), "VASP POSCAR (*.vasp)")),
        )
        panel.export_button.click()
        text = target.read_text(encoding="utf-8")
        assert "Direct" in text and "O  H" in text
        monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(target), "")))
        panel.load_button.click()
        assert sorted(panel.model.elements) == ["H", "H", "O"]
        assert panel.model.cell == pytest.approx(np.eye(3) * 10.0)
        assert panel.model.bonds  # bonds detected on load
    finally:
        panel.set_active(False)
        panel.close()


def test_hiding_bonds_is_display_only(app):
    context, _mw, _plotter = make_rig(make_water_mol(cell=np.eye(3) * 10.0))
    panel = make_panel(context)
    try:
        assert context.current_molecule.GetNumBonds() == 2
        panel.show_bonds_checkbox.setChecked(False)
        assert context.current_molecule.GetNumBonds() == 0
        assert len(panel.model.bonds) == 2  # the editor keeps them
        panel.build_tab.set_matrix([[2, 0, 0], [0, 1, 0], [0, 0, 1]])
        panel.build_tab.apply_matrix_button.click()
        assert context.current_molecule.GetNumBonds() == 0
        panel.apply_to_host()  # commits the bonded structure
        assert context.current_molecule.GetNumBonds() == 4
        assert panel.show_bonds_checkbox.isChecked()
        panel.show_bonds_checkbox.setChecked(False)
        panel.set_active(False)  # closing hands back the bonds
        assert context.current_molecule.GetNumBonds() == 4
    finally:
        panel.set_active(False)
        panel.close()


def test_view_toggles_are_checkboxes(app):
    context, _mw, _plotter = make_rig(make_water_mol())
    panel = make_panel(context)
    try:
        assert not panel.show_atom_indices and not panel.toggle_indices_button.isChecked()
        panel.toggle_atom_indices()
        assert panel.show_atom_indices and panel.toggle_indices_button.isChecked()
    finally:
        panel.set_active(False)
        panel.close()


def test_table_row_selection_highlights_the_atom(app):
    pytest.importorskip("spglib")
    from cell_editor.render import PRIMARY_SELECTION_NAME

    context, _mw, plotter = make_rig(make_water_mol())
    panel = make_panel(context)
    try:
        tab = panel.build_tab
        tab.proto_combo.setCurrentText("Rocksalt (NaCl)")
        tab.build_proto_button.click()
        panel.control_tabs.setCurrentIndex(panel._EDIT_TAB_INDEX)
        na = panel.model.elements.index("Na")
        panel._atom_table.selectRow(na)
        names = overlay_names(plotter)
        assert PRIMARY_SELECTION_NAME in names  # the atom being edited
        assert SELECTION_NAME in names  # its symmetry equivalents
        assert len(panel.scene._primary_indices) == 1
        assert len(panel.scene._selection_indices) == 4
        primary = panel.scene._primary_indices[0]
        assert panel._current_display.source[primary] == na
    finally:
        panel.set_active(False)
        panel.close()


def test_replace_element_in_a_symmetric_cell(app):
    pytest.importorskip("spglib")
    context, _mw, _plotter = make_rig(make_water_mol())
    panel = make_panel(context)
    try:
        tab = panel.build_tab
        tab.proto_combo.setCurrentText("Rocksalt (NaCl)")
        tab.build_proto_button.click()
        items = [panel.replace_from_combo.itemText(i) for i in range(panel.replace_from_combo.count())]
        assert items == ["Cl (1)", "Na (1)"]
        panel.replace_from_combo.setCurrentIndex(1)
        panel.replace_to_edit.setText("k")
        before = context.checkpoints
        panel.replace_button.click()
        symbols = sorted(atom.GetSymbol() for atom in context.current_molecule.GetAtoms())
        assert symbols == ["Cl"] * 4 + ["K"] * 4
        assert panel.model.space_group == 225
        assert context.checkpoints == before + 1
        assert "KCl, Z = 4" in panel.summary_label.text()
        assert [panel.replace_from_combo.itemText(i) for i in range(2)] == ["Cl (1)", "K (1)"]
        panel.undo()
        assert sorted(panel.model.elements) == ["Cl", "Na"]
    finally:
        panel.set_active(False)
        panel.close()


def test_replace_element_rejects_unknown_symbols(app, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: warnings.append(a[2])))
    context, _mw, _plotter = make_rig(make_water_mol())
    panel = make_panel(context)
    try:
        panel.replace_to_edit.setText("Qq")
        panel.replace_button.click()
        assert warnings and "Qq" in warnings[0]
        assert sorted(panel.model.elements) == ["H", "H", "O"]
        assert not panel.model.can_undo
    finally:
        panel.set_active(False)
        panel.close()


class SavingContext(FakeContext):
    """FakeContext with the project hooks MoleditPy offers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.save_handler = self.load_handler = self.reset_handler = None

    def register_save_handler(self, fn):
        self.save_handler = fn

    def register_load_handler(self, fn):
        self.load_handler = fn

    def register_document_reset_handler(self, fn):
        self.reset_handler = fn


def _project_rig():
    import cell_editor

    plotter = FakePlotter()
    main_window = FakeMainWindow(plotter)
    context = SavingContext(make_water_mol(cell=np.eye(3) * 10.0), main_window=main_window, plotter=plotter)
    cell_editor._pending_state = None
    cell_editor.initialize(context)
    return cell_editor, context, main_window


def _strip(mol):
    """The molecule as a project reload gives it back: no RDKit properties."""
    from rdkit import Chem

    return Chem.MolFromMolBlock(Chem.MolToMolBlock(mol), removeHs=False, sanitize=False)


def test_project_save_and_reload_restores_space_group(app):
    pytest.importorskip("spglib")
    import json as _json

    cell_editor, context, main_window = _project_rig()
    try:
        assert context.save_handler() == {}  # nothing opened yet
        dock = context.menu_actions[0][1]()
        panel = dock.widget()
        panel.set_active(True)  # the dock is not on screen in this rig
        panel.build_tab.proto_combo.setCurrentText("Rutile (TiO2)")
        panel.build_tab.build_proto_button.click()
        saved = _json.loads(_json.dumps(context.save_handler()))
        assert saved["space_group"] == 136

        # File > New, then the project is opened again.
        context.reset_handler()
        assert panel.model is None
        reloaded = _strip(context.current_molecule)
        assert not reloaded.HasProp(host.CELL_PROPERTY)
        context.load_handler(saved)
        context.current_molecule = reloaded  # MoleditPy restores the molecule after the hooks
        app.processEvents()
        assert context.current_molecule.HasProp(host.CELL_PROPERTY)
        assert panel.model.space_group == 136 and len(panel.model) == 2
    finally:
        main_window.close()
        cell_editor._pending_state = None


def test_reload_before_opening_the_panel(app):
    pytest.importorskip("spglib")
    from cell_editor import project_state

    cell_editor, context, main_window = _project_rig()
    try:
        model = EditorModel()
        from cell_editor import builder

        model.replace(builder.build_prototype("Diamond (Si)", [], 5.431))
        saved = project_state.state_from_model(model)
        context.load_handler(saved)
        context.current_molecule = _strip(host.mol_from_model(model))
        app.processEvents()
        assert context.current_molecule.HasProp(host.CELL_PROPERTY)  # other cell tools see it at once
        assert context.save_handler() == saved  # kept for the next save
        panel = context.menu_actions[0][1]().widget()
        assert panel.model.space_group == 227 and len(panel.model) == 1
        assert cell_editor._pending_state is None
    finally:
        main_window.close()
        cell_editor._pending_state = None


def test_reload_of_another_molecule_is_ignored(app):
    cell_editor, context, main_window = _project_rig()
    try:
        context.load_handler({"format": 1, "cell": np.eye(3).tolist(), "elements": ["Si"], "frac": [[0, 0, 0]],
                              "space_group": 227, "bonds": [], "name": "x"})
        app.processEvents()
        assert cell_editor._pending_state is None
        mol = context.current_molecule
        assert _json_cell(mol) == pytest.approx(np.eye(3) * 10.0)  # untouched
    finally:
        main_window.close()
        cell_editor._pending_state = None


def _json_cell(mol):
    return np.array(json.loads(mol.GetProp(host.CELL_PROPERTY))["lattice"])
