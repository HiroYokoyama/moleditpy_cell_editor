"""Edits in the panel: undo steps, dialogs, saved projects and messages."""

import json

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyvistaqt")

from PySide6.QtCore import QPointF
from PySide6.QtGui import QEnterEvent
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from cell_editor import geometry, host
from cell_editor.model import EditorModel
from test_gui import _project_rig, _strip, app, make_panel, make_rig, make_water_mol  # noqa: F401
from test_settings import cif

BOX = np.eye(3) * 10.0


@pytest.fixture
def boxes(monkeypatch):
    """Message boxes that answer by themselves; the texts are collected."""
    texts = []
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda _p, _t, text, *a: texts.append(text)))
    return texts


@pytest.fixture
def rig(app):  # noqa: F811
    context, _mw, _plotter = make_rig(make_water_mol(cell=BOX))
    panel = make_panel(context)
    yield context, panel
    panel.set_active(False)
    panel.close()


def test_refused_cell_leaves_undo_and_redo_alone(rig, boxes):
    context, panel = rig
    panel.wrap_atoms()
    panel.undo()
    context.modified = False
    for name, value in (("alpha", 10.0), ("gamma", 170.0)):
        panel.param_inputs[name].setValue(value)
    panel.apply_cell_parameters()
    assert boxes and not context.modified
    assert not panel.model.can_undo and panel.model.can_redo


def test_every_edit_marks_the_project_as_modified(rig, boxes, monkeypatch):
    context, panel = rig
    monkeypatch.setattr(
        QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes)
    )
    panel.control_tabs.setCurrentIndex(panel._EDIT_TAB_INDEX)
    panel._atom_table.selectRow(1)
    for edit in (
        panel._apply_selected_row, panel._apply_all_rows, panel._set_bond, panel.detect_bonds,
        panel.apply_cell_parameters, panel.optimize_cell_size, panel.wrap_atoms, panel.undo, panel.redo,
        panel._add_atom_row, panel._remove_selected_atom,
    ):
        panel._bond_idx2.setValue(1)
        panel._bond_idx1.setValue(0)
        context.modified = False
        edit()
        assert context.modified, edit.__name__
    assert not boxes
    context.modified = False
    panel.show_bonds_checkbox.setChecked(False)  # display only
    assert not context.modified


def test_changed_atom_count_is_reported_and_avoidable(rig):
    pytest.importorskip("spglib")
    context, panel = rig
    for with_cell, atoms in ((False, 36), (True, 8)):
        panel.set_model(EditorModel(
            ["Na", "Cl"], [[0.0, 0.0, 0.0], [2.82, 2.82, 2.82]], cell=np.eye(3) * 5.64, space_group=225
        ))
        panel.info_label.setText("")
        panel.keep_fractional_checkbox.setChecked(with_cell)
        panel.param_inputs["a"].setValue(5.70)
        panel.apply_cell_parameters()
        assert context.current_molecule.GetNumAtoms() == atoms
        assert ("instead of 8" in panel.info_label.text()) is not with_cell


def test_atoms_move_with_the_cell_by_default_above_p1(rig):
    pytest.importorskip("spglib")
    context, panel = rig
    box = panel.keep_fractional_checkbox

    def salt(group):
        return EditorModel(
            ["Na", "Cl"], [[0.0, 0.0, 0.0], [2.82, 2.82, 2.82]], cell=np.eye(3) * 5.64, space_group=group
        )

    panel.set_model(salt(1))
    assert not box.isChecked()
    panel.set_model(salt(225))
    assert box.isChecked()
    panel.param_inputs["a"].setValue(5.70)
    panel.apply_cell_parameters()
    assert context.current_molecule.GetNumAtoms() == 8
    panel._on_group_activated(0)  # P 1
    assert not box.isChecked()
    box.click()
    box.click()  # chosen by the user: no longer changed
    panel.set_model(salt(225))
    assert not box.isChecked()


@pytest.mark.parametrize("change", ["remove", "undo", "load", "new document"])
def test_dialogs_with_old_atom_numbers_are_closed(rig, change):
    _context, panel = rig
    panel.wrap_atoms()
    panel._open_group_op_dialog([1])
    panel.open_delete_dialog()
    dialogs = panel._group_op_dialog, panel._delete_dialog
    assert all(dialog.isVisible() for dialog in dialogs)
    if change == "remove":
        panel._edit_selected_idx = 0
        panel._remove_selected_atom()
    elif change == "undo":
        panel.undo()
    elif change == "load":
        panel.set_model(EditorModel(["He"], [[1.0, 1.0, 1.0]], cell=BOX))
    else:
        panel.forget_structure()
    assert not any(dialog.isVisible() for dialog in dialogs)


def test_group_dialog_stays_open_for_its_own_moves(rig):
    _context, panel = rig
    panel._open_group_op_dialog([1])
    dialog = panel._group_op_dialog
    dialog._t_xyz.setChecked(True)
    dialog._t_spins[0].setValue(0.5)
    dialog._apply_translation()
    dialog._apply_translation()
    assert dialog.isVisible() and panel.model.positions[1][0] == pytest.approx(6.96)
    dialog.close()


def test_rotation_is_reported_in_degrees(rig, boxes, monkeypatch):
    _context, panel = rig
    monkeypatch.setattr(panel.model, "find_rotation_candidates", lambda: [{"count": 2, "name": "c-axis"}])
    monkeypatch.setattr(type(panel.model), "apply_rotation_candidate", lambda self, c: np.pi / 2)
    monkeypatch.setattr(QMessageBox, "exec", lambda self: 0)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda self: self.buttons()[0])
    monkeypatch.setattr(
        QMessageBox, "buttons",
        lambda self, _real=QMessageBox.buttons: [b for b in _real(self) if "Auto" in b.text()],
    )
    panel.rotate_into_cell()
    assert boxes == ["Rotated by 90.0 degrees around c-axis."]


def test_large_supercell_is_not_displayed(rig):
    context, panel = rig
    panel.set_model(EditorModel(["He"] * 11, [[i, 0.0, 0.0] for i in range(11)], cell=np.eye(3) * 20.0))
    for spin in panel.supercell_spinboxes.values():
        spin.setValue(10)
    panel.supercell_checkbox.setChecked(True)
    assert context.current_molecule.GetNumAtoms() == 11
    assert "11000 atoms" in panel.info_label.text()
    panel.supercell_spinboxes["a"].setValue(1)
    assert context.current_molecule.GetNumAtoms() == 1100


@pytest.mark.parametrize("copy", ["bonds", "supercell"])
def test_project_saved_while_a_display_copy_is_shown(app, copy):  # noqa: F811
    cell_editor, context, main_window = _project_rig()
    try:
        panel = context.menu_actions[0][1]().widget()
        panel.set_active(True)
        if copy == "bonds":
            panel.show_bonds_checkbox.setChecked(False)
        else:
            panel.supercell_spinboxes["b"].setValue(2)
            panel.supercell_checkbox.setChecked(True)
        saved = json.loads(json.dumps(context.save_handler()))
        stored = _strip(context.current_molecule)
        main_window.close()
        context.windows.clear()
        context.reset_handler()
        context.load_handler(saved)
        context.current_molecule = stored
        app.processEvents()
        mol = context.current_molecule
        assert mol.GetNumAtoms() == 3 and mol.GetNumBonds() == 2
        assert host.cell_from_property(mol) == pytest.approx(BOX)
        panel = context.menu_actions[0][1]().widget()  # opened only now
        assert len(panel.model) == 3 and panel.model.cell == pytest.approx(BOX)
        assert cell_editor._pending_state is None
    finally:
        main_window.close()
        cell_editor._pending_state = None


def test_charge_set_in_moleditpy_survives_a_deletion(rig):
    context, panel = rig
    context.current_molecule.GetAtomWithIdx(0).SetFormalCharge(-1)
    here = QPointF(1.0, 1.0)
    panel.enterEvent(QEnterEvent(here, here, here))
    panel._edit_selected_idx = 2
    panel._remove_selected_atom()
    assert context.current_molecule.GetNumAtoms() == 2
    assert context.current_molecule.GetAtomWithIdx(0).GetFormalCharge() == -1


def test_loading_a_cif_with_two_structures_asks_and_shows_bonds(rig, tmp_path, monkeypatch):
    context, panel = rig
    pair = (("C1", (0.1, 0.1, 0.1)), ("O1", (0.1, 0.1, 0.22)))
    target = tmp_path / "two.cif"
    target.write_text(cif(sites=pair, name="first") + cif(name="second"), encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(target), "")))
    asked = []
    monkeypatch.setattr(
        QInputDialog, "getItem",
        staticmethod(lambda _p, _t, _l, items, *a: (asked.append(items), (items[0], True))[1]),
    )
    panel.load_file()
    assert asked == [["1: first", "2: second"]]
    assert panel.model.name == "first" and panel.model.bonds == [(0, 1, 1)]
    assert context.current_molecule.GetNumBonds() == 1
    assert geometry.detect_bonds(panel.model.positions, panel.model.elements) == [(0, 1, 1)]
