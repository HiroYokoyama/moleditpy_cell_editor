"""The molecule changes in MoleditPy while the editor has one of its own."""

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyvistaqt")

from PySide6.QtGui import QEnterEvent
from PySide6.QtCore import QPointF
from rdkit import Chem

from cell_editor import geometry, host, symmetry
from cell_editor.model import EditorModel
from test_gui import StubEvent, app, make_panel, make_rig, make_water_mol, qt_coords_for  # noqa: F401
from test_settings import P21N, cif

BOX = np.eye(3) * 10.0
needs_spglib = pytest.mark.skipif(not symmetry.SPGLIB_AVAILABLE, reason="spglib is not installed")


def positions_of(mol):
    return np.array(mol.GetConformer().GetPositions())


def moved(mol, shift=0.3, keep_cell=True):
    """The molecule as an optimizer hands it back: new coordinates."""
    changed = Chem.Mol(mol)
    points = positions_of(mol)
    points[1] += [shift, 0.0, 0.0]
    for index, point in enumerate(points):
        changed.GetConformer().SetAtomPosition(index, point.tolist())
    if not keep_cell:
        changed.ClearProp(host.CELL_PROPERTY)
    return changed


def close(panel):
    panel.set_active(False)
    panel.close()


@pytest.mark.parametrize("keep_cell", [True, False])
def test_reopened_panel_takes_the_changed_molecule(app, keep_cell):  # noqa: F811
    context, _mw, _plotter = make_rig(make_water_mol(cell=BOX))
    panel = make_panel(context)
    try:
        before = positions_of(context.current_molecule)
        panel.set_active(False)
        context.current_molecule = moved(context.current_molecule, keep_cell=keep_cell)
        wanted = positions_of(context.current_molecule)
        panel.set_active(True)
        assert positions_of(context.current_molecule) == pytest.approx(wanted)
        assert panel.model.positions == pytest.approx(wanted)
        assert panel.model.cell == pytest.approx(BOX)
        assert context.current_molecule.HasProp(host.CELL_PROPERTY)
        assert len(panel.model.bonds) == 2
        assert "changed in MoleditPy" in panel.info_label.text()
        panel.undo()  # the editor's structure is one step back, not lost
        assert positions_of(context.current_molecule) == pytest.approx(before)
    finally:
        close(panel)


def test_changes_in_place_are_noticed_too(app):  # noqa: F811
    context, _mw, _plotter = make_rig(make_water_mol(cell=BOX))
    panel = make_panel(context)
    try:
        panel.set_active(False)
        context.current_molecule.GetConformer().SetAtomPosition(0, [4.0, 5.0, 5.0])
        panel.set_active(True)
        assert panel.model.positions[0] == pytest.approx([4.0, 5.0, 5.0])
    finally:
        close(panel)


def test_another_molecule_gets_its_own_cell(app):  # noqa: F811
    context, _mw, _plotter = make_rig(make_water_mol(cell=BOX))
    panel = make_panel(context)
    try:
        panel.set_active(False)
        nitrogen = Chem.RWMol()
        conformer = Chem.Conformer(2)
        for index in range(2):
            nitrogen.AddAtom(Chem.Atom(7))
            conformer.SetAtomPosition(index, [1.1 * index, 0.0, 0.0])
        nitrogen.AddBond(0, 1, Chem.BondType.TRIPLE)
        nitrogen.AddConformer(conformer)
        context.current_molecule = nitrogen.GetMol()
        panel.set_active(True)
        assert panel.model.elements == ["N", "N"] and panel.model.bonds == [(0, 1, 3)]
        assert context.current_molecule.GetNumAtoms() == 2
        assert host.cell_from_property(context.current_molecule) == pytest.approx(panel.model.cell)
        assert not np.allclose(panel.model.cell, BOX)
    finally:
        close(panel)


def test_unchanged_molecule_keeps_the_editor_state(app):  # noqa: F811
    pytest.importorskip("spglib")
    context, _mw, _plotter = make_rig(make_water_mol())
    panel = make_panel(context)
    try:
        panel.build_tab.proto_combo.setCurrentText("Rutile (TiO2)")
        panel.build_tab.build_proto_button.click()
        for hide in ({}, {"bonds": True}, {"supercell": True}):
            panel.show_bonds_checkbox.setChecked("bonds" not in hide)
            panel.supercell_spinboxes["a"].setValue(2)
            panel.supercell_checkbox.setChecked("supercell" in hide)
            panel.set_active(False)
            panel.set_active(True)
            assert panel.model.space_group == 136 and len(panel.model) == 2
            assert "changed in MoleditPy" not in panel.info_label.text()
    finally:
        close(panel)


def test_the_next_edit_does_not_undo_the_change(app):  # noqa: F811
    context, _mw, _plotter = make_rig(make_water_mol(cell=BOX))
    panel = make_panel(context)
    try:
        context.current_molecule = moved(context.current_molecule)
        wanted = positions_of(context.current_molecule)
        panel.param_inputs["a"].setValue(12.0)
        panel.apply_cell_parameters()
        assert positions_of(context.current_molecule) == pytest.approx(wanted)
        assert panel.model.positions == pytest.approx(wanted)
        assert "changed in MoleditPy" in panel.info_label.text()
        panel.param_inputs["a"].setValue(12.0)
        panel.apply_cell_parameters()  # works on the new molecule
        assert panel.model.cell_parameters()[0][0] == pytest.approx(12.0)
        assert positions_of(context.current_molecule) == pytest.approx(wanted)
    finally:
        close(panel)


def test_a_charge_set_in_moleditpy_survives_the_next_edit(app):  # noqa: F811
    context, _mw, _plotter = make_rig(make_water_mol(cell=BOX))
    panel = make_panel(context)
    try:
        charged = Chem.Mol(context.current_molecule)
        charged.GetAtomWithIdx(0).SetFormalCharge(1)
        context.current_molecule = charged  # the same atoms, places and bonds
        panel.show_bonds_checkbox.setChecked(False)
        panel.show_bonds_checkbox.setChecked(True)
        panel.wrap_atoms()
        assert context.current_molecule.GetAtomWithIdx(0).GetFormalCharge() == 1
        assert "changed in MoleditPy" not in panel.info_label.text()
    finally:
        close(panel)


def test_the_pointer_entering_the_panel_loads_the_change(app):  # noqa: F811
    context, _mw, _plotter = make_rig(make_water_mol(cell=BOX))
    panel = make_panel(context)
    try:
        changed = context.current_molecule = moved(context.current_molecule)
        panel.open_group_control()
        here = QPointF(1.0, 1.0)
        panel.enterEvent(QEnterEvent(here, here, here))
        assert panel.model.positions == pytest.approx(positions_of(changed))
        assert context.current_molecule is changed  # nothing was pushed back
        assert not panel._group_pick_dialog.isVisible()  # its atom numbers are old
        with pytest.raises(ValueError):
            context.current_molecule = moved(changed)
            panel._push_undo()
    finally:
        close(panel)


def test_moleditpys_undo_brings_back_the_space_group(app):  # noqa: F811
    pytest.importorskip("spglib")
    context, _mw, _plotter = make_rig(make_water_mol())
    panel = make_panel(context)
    try:
        panel.build_tab.proto_combo.setCurrentText("Rutile (TiO2)")
        panel.build_tab.build_proto_button.click()
        earlier = Chem.Mol(context.current_molecule)
        earlier.ClearProp(host.CELL_PROPERTY)  # MoleditPy's undo keeps no properties
        panel.build_tab.primitive_button.click()
        panel.model.translate(None, [0.5, 0.0, 0.0])
        panel.redraw()
        context.current_molecule = earlier
        panel.set_active(False)
        panel.set_active(True)
        assert panel.model.space_group == 136 and len(panel.model) == 2
        assert context.current_molecule.HasProp(host.CELL_PROPERTY)
    finally:
        close(panel)


def test_changed_display_copies_are_taken_as_they_are(app):  # noqa: F811
    context, _mw, _plotter = make_rig(make_water_mol(cell=BOX))
    panel = make_panel(context)
    try:
        panel.show_bonds_checkbox.setChecked(False)
        context.current_molecule = moved(context.current_molecule, 0.05)
        panel.set_active(False)  # must not put the old structure back either
        wanted = positions_of(context.current_molecule)
        panel.set_active(True)
        assert panel.model.positions == pytest.approx(wanted)
        assert len(panel.model.bonds) == 2  # hidden, not lost
        panel.show_bonds_checkbox.setChecked(True)

        panel.supercell_spinboxes["a"].setValue(2)
        panel.supercell_checkbox.setChecked(True)
        context.current_molecule = moved(context.current_molecule, 0.05)
        panel.set_active(False)
        panel.set_active(True)
        assert len(panel.model) == 6 and context.current_molecule.GetNumAtoms() == 6
        assert not panel.supercell_checkbox.isChecked()
        assert panel.model.cell_parameters()[0] == pytest.approx((20.0, 10.0, 10.0))
    finally:
        close(panel)


@needs_spglib
def test_loaded_cif_shows_its_setting(app, tmp_path, monkeypatch):  # noqa: F811
    from PySide6.QtWidgets import QFileDialog

    context, _mw, _plotter = make_rig(make_water_mol())
    panel = make_panel(context)
    try:
        for name, operations, atoms, group in (
            ("p21n.cif", P21N, 4, 14), ("odd.cif", ["x, y, z", "x+1/2, y, z"], 2, 1),
        ):
            target = tmp_path / name
            target.write_text(cif(operations, tags="_space_group_IT_number 14"), encoding="utf-8")
            monkeypatch.setattr(
                QFileDialog, "getOpenFileName", staticmethod(lambda *a, _t=target, **k: (str(_t), ""))
            )
            panel.load_file()
            assert panel.model.space_group == group
            assert context.current_molecule.GetNumAtoms() == atoms
        assert "P 1" in panel.info_label.text()
        panel.model.space_group = 14
        panel.model.hall_number = symmetry.settings_for_symbol("P 21/n")[0]
        panel._build_ops_list()
        assert "P 1 21/n 1" in panel.ops_header.text()
    finally:
        close(panel)


@needs_spglib
def test_drag_off_a_special_position_redraws_the_full_cell(app):  # noqa: F811
    context, _mw, _plotter = make_rig(make_water_mol())
    panel = make_panel(context)
    try:
        cell = geometry.cellpar_to_cell((6.0, 6.0, 6.0), (90, 90, 90))
        panel.set_model(EditorModel(["Fe"], [[3.0, 3.0, 3.0]], cell=cell, space_group=2))
        assert context.current_molecule.GetNumAtoms() == 1
        x, y = qt_coords_for((3.0, 3.0))
        for step, atoms in ((40.0, 2), (-40.0, 1)):
            assert panel._press_event(StubEvent(x, y))
            panel._move_event(StubEvent(x + step, y))
            panel._release_event(StubEvent(x + step, y))
            x += step
            assert context.current_molecule.GetNumAtoms() == atoms
            assert "changed in MoleditPy" not in panel.info_label.text()
    finally:
        close(panel)
