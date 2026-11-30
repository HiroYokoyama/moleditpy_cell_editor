import json

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyvistaqt")

from rdkit import Chem

from cell_editor import host
from cell_editor.model import DragSession


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication

    application = QApplication.instance() or QApplication([])
    yield application


class FakeContext:
    def __init__(self, mol):
        self._mol = mol
        self.windows = {}
        self.checkpoints = 0
        self.modified = False
        self.messages = []
        self.menu_actions = []

    @property
    def current_molecule(self):
        return self._mol

    @current_molecule.setter
    def current_molecule(self, mol):
        self._mol = mol

    def get_main_window(self):
        return None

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


def test_window_loads_current_molecule(app):
    from cell_editor.window import CellEditorWindow

    context = FakeContext(make_water_mol())
    window = CellEditorWindow(context=context)
    try:
        assert window.model is not None
        assert len(window.model) == 3
        assert window.model.space_group == 1
        assert "Asymmetric unit: 3 atoms" in window.summary_label.text()
    finally:
        window.close()


def test_window_initializes_cell_from_property(app):
    from cell_editor.window import CellEditorWindow

    context = FakeContext(make_water_mol(cell=np.eye(3) * 12.0))
    window = CellEditorWindow(context=context)
    try:
        lengths, angles = window.model.cell_parameters()
        assert lengths == pytest.approx((12.0, 12.0, 12.0))
        assert angles == pytest.approx((90.0, 90.0, 90.0))
    finally:
        window.close()


def test_drag_session_commit_and_apply_to_host(app):
    from cell_editor.window import CellEditorWindow

    context = FakeContext(make_water_mol())
    window = CellEditorWindow(context=context)
    try:
        start_x = float(window.model.positions[0][0])
        session = DragSession(window.model, [0])
        session.apply_delta(np.array([1.0, 0.0, 0.0]))
        display = window.model.generated()
        window.scene.update_positions(display.cart, [0, 1, 2])
        session.commit()
        assert window.model.can_undo

        window.apply_to_host()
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
        window.close()


def test_space_group_switch_and_operation_highlight(app):
    pytest.importorskip("spglib")
    from cell_editor.window import CellEditorWindow

    context = FakeContext(make_water_mol())
    window = CellEditorWindow(context=context)
    try:
        row = next(
            r for r in range(window.group_combo.count())
            if window.group_combo.itemData(r) == 14
        )
        window._on_group_activated(row)
        assert window.model.space_group == 14
        assert window.ops_list.count() == 4
        assert "operations: 4" in window.ops_header.text()
        window.select_generated_atom(0)
        assert "operation 1" in window.info_label.text()
        assert window._op_highlight == 0
        window._on_op_selected(1)
        assert window._op_highlight == 1
        assert len(window.scene._selection_indices) > 0
    finally:
        window.close()


def test_initialize_registers_menu_action(app):
    import cell_editor

    context = FakeContext(make_water_mol())
    cell_editor.initialize(context)
    assert [path for path, _fn in context.menu_actions] == ["3D Edit/Cell Editor..."]
    assert cell_editor.PLUGIN_NAME == "Cell Editor"
    assert cell_editor.PLUGIN_VERSION == "0.0.1"
