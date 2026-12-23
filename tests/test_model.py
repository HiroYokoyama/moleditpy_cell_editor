import numpy as np
import pytest

from cell_editor import geometry
from cell_editor.model import DragSession, EditorModel


def water_model() -> EditorModel:
    positions = np.array(
        [
            [5.0, 5.0, 5.0],
            [5.96, 5.0, 5.0],
            [4.72, 5.76, 5.0],
        ]
    )
    return EditorModel(
        elements=["O", "H", "H"],
        positions=positions,
        bonds=[(0, 1, 1), (0, 2, 1)],
        cell=np.eye(3) * 10.0,
    )


def test_translate_and_rotate():
    model = water_model()
    matrix = geometry.rotation_matrix(np.array([0.0, 0.0, 1.0]), np.pi / 2)
    model.rotate([1], matrix, model.positions[0])
    offset = model.positions[1] - model.positions[0]
    assert offset == pytest.approx([0.0, 0.96, 0.0], abs=1e-9)
    model.translate([0], np.array([1.0, 0.0, 0.0]))
    assert model.positions[0] == pytest.approx([6.0, 5.0, 5.0])


def test_remove_atom_reindexes_bonds():
    model = water_model()
    model.add_atom("H", np.array([5.0, 4.0, 5.0]))
    model.set_bond(0, 3, 1)
    model.remove_atoms([1])
    assert model.elements == ["O", "H", "H"]
    assert model.bonds == [(0, 1, 1), (0, 2, 1)]


def test_set_bond_and_remove():
    model = water_model()
    model.set_bond(1, 2, 2)
    assert (1, 2, 2) in model.bonds
    model.set_bond(1, 2, 0)
    assert all((i, j) != (1, 2) for i, j, _ in model.bonds)
    with pytest.raises(ValueError):
        model.set_bond(0, 0, 1)


def test_undo_redo():
    model = water_model()
    before = model.positions.copy()
    model.push_undo()
    model.translate(None, np.array([1.0, 1.0, 1.0]))
    assert model.undo()
    assert model.positions == pytest.approx(before)
    assert model.redo()
    assert model.positions == pytest.approx(before + 1.0)
    assert not EditorModel().undo()


def test_complete_molecule_split_water():
    cell = np.eye(3) * 10.0
    # Water split by the boundary: O at x=9.8, its H images at x=0.76/0.52.
    positions = np.array(
        [
            [9.8, 5.0, 5.0],
            [0.76, 5.0, 5.0],
            [0.52, 5.76, 5.0],
        ]
    )
    model = EditorModel(
        elements=["O", "H", "H"], positions=positions,
        bonds=[(0, 1, 1), (0, 2, 1)], cell=cell,
    )
    model.complete_molecule()
    assert np.linalg.norm(model.positions[1] - model.positions[0]) == pytest.approx(0.96, abs=1e-9)
    assert np.linalg.norm(model.positions[2] - model.positions[0]) == pytest.approx(1.0, abs=0.05)


def test_wrap_and_shift():
    model = water_model()
    model.translate(None, np.array([7.0, 0.0, 0.0]))
    model.wrap()
    frac = model.frac_positions
    assert (frac >= 0.0).all() and (frac < 1.0).all()
    model.shift_into_cell()
    masses = np.array([geometry.atomic_mass(e) for e in model.elements])
    com = (model.positions * masses[:, None]).sum(axis=0) / masses.sum()
    assert com == pytest.approx([5.0, 5.0, 5.0], abs=1e-9)


def test_set_cell_keeps_cartesian_positions():
    model = water_model()
    before = model.positions.copy()
    model.set_cell_parameters((12.0, 12.0, 12.0), (90.0, 90.0, 90.0))
    assert model.positions == pytest.approx(before)
    lengths, _ = model.cell_parameters()
    assert lengths == pytest.approx((12.0, 12.0, 12.0))


def test_autofit_model():
    model = water_model()
    params = model.autofit()
    assert params["a"] > 0
    lengths, _ = model.cell_parameters()
    assert lengths[0] == pytest.approx(params["a"])


def test_drag_session_commit_and_cancel():
    model = water_model()
    before = model.positions.copy()
    session = DragSession(model, [0, 1])
    session.apply_delta(np.array([1.0, 2.0, 3.0]))
    assert model.positions[0] == pytest.approx(before[0] + [1.0, 2.0, 3.0])
    assert model.positions[2] == pytest.approx(before[2])
    session.cancel()
    assert model.positions == pytest.approx(before)
    assert not model.can_undo

    session = DragSession(model, [2])
    session.apply_delta(np.array([0.5, 0.0, 0.0]))
    session.commit()
    assert model.can_undo
    assert model.undo()
    assert model.positions == pytest.approx(before)


def test_drag_session_absolute_deltas():
    model = water_model()
    before = model.positions.copy()
    session = DragSession(model, [0])
    session.apply_delta(np.array([1.0, 0.0, 0.0]))
    session.apply_delta(np.array([0.25, 0.0, 0.0]))
    assert model.positions[0] == pytest.approx(before[0] + [0.25, 0.0, 0.0])
    session.cancel()


def test_connected_component():
    model = water_model()
    assert model.connected_component(1) == {0, 1, 2}
    model.set_bond(0, 1, 0)
    assert model.connected_component(1) == {1}
    assert model.connected_component(0) == {0, 2}


def test_symmetry_drag_source_mapping():
    pytest.importorskip("spglib")
    cell = np.eye(3) * 10.0
    model = EditorModel(
        elements=["C"], positions=np.array([[1.0, 2.0, 3.0]]),
        cell=cell, space_group=14,
    )
    display = model.generated()
    assert len(display.elements) == 4
    sources = set(display.source.tolist())
    assert sources == {0}
    session = DragSession(model, [0])
    session.apply_delta(np.array([0.5, 0.0, 0.0]))
    moved = model.generated()
    assert moved.cart[0] == pytest.approx(display.cart[0] + [0.5, 0.0, 0.0])
    assert len(moved.elements) == 4
    session.cancel()
    restored = model.generated()
    assert restored.cart == pytest.approx(display.cart)


def test_apply_supercell_water():
    model = water_model()
    before = model.snapshot()
    model.push_undo()
    model.apply_supercell((2, 1, 1))
    assert len(model) == 6
    assert model.elements == ["O", "H", "H", "O", "H", "H"]
    assert model.space_group == 1
    lengths, angles = model.cell_parameters()
    assert lengths == pytest.approx((20.0, 10.0, 10.0))
    assert angles == pytest.approx((90.0, 90.0, 90.0))
    assert model.positions[3] == pytest.approx(before["positions"][0] + [10.0, 0.0, 0.0])
    assert sorted(model.bonds) == [(0, 1, 1), (0, 2, 1), (3, 4, 1), (3, 5, 1)]
    assert model.undo()
    assert model.elements == before["elements"]
    assert model.positions == pytest.approx(before["positions"])
    assert model.bonds == before["bonds"]
    assert model.cell == pytest.approx(before["cell"])
    assert model.space_group == before["space_group"]


def test_apply_supercell_symmetry_group():
    pytest.importorskip("spglib")
    model = EditorModel(
        elements=["Na", "Cl"],
        positions=np.array([[0.0, 0.0, 0.0], [2.82, 2.82, 2.82]]),
        cell=np.eye(3) * 5.64,
        space_group=225,
    )
    assert len(model.generated().elements) == 8
    before = model.snapshot()
    model.push_undo()
    model.apply_supercell((1, 1, 2))
    assert len(model) == 16
    assert model.space_group == 1
    lengths, _angles = model.cell_parameters()
    assert lengths == pytest.approx((5.64, 5.64, 11.28))
    assert model.undo()
    assert len(model) == 2
    assert model.space_group == 225
    assert model.positions == pytest.approx(before["positions"])
    assert model.cell == pytest.approx(before["cell"])


def test_display_bonds_symmetry_detected():
    pytest.importorskip("spglib")
    model = EditorModel(
        elements=["Fe"], positions=np.array([[0.0, 0.0, 0.0]]),
        cell=np.eye(3) * 2.87, space_group=229,
    )
    display = model.generated()
    assert len(display.elements) == 2
    # Display bonds come from distance detection, not the AU bond list:
    # the two Fe images sit at the bcc nearest-neighbour distance.
    assert model.display_bonds(display) == [(0, 1, 1)]


def test_replace_element_counts_and_keeps_positions():
    model = EditorModel(elements=["Pt", "Pt", "O"], positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    before = model.positions.copy()
    assert model.replace_element("pt", "au") == 2
    assert model.elements == ["Au", "Au", "O"]
    assert np.allclose(model.positions, before)
    with pytest.raises(ValueError):
        model.replace_element("O", "Xx")


def rocksalt() -> EditorModel:
    return EditorModel(
        elements=["Na", "Cl"], positions=[[0.0, 0.0, 0.0], [2.82, 2.82, 2.82]],
        cell=np.eye(3) * 5.64, space_group=225,
    )


def test_atoms_can_move_with_the_cell():
    pytest.importorskip("spglib")
    model = rocksalt()
    model.set_cell_parameters((5.70,) * 3, (90.0,) * 3, keep_fractional=True)
    assert model.frac_positions[1] == pytest.approx([0.5] * 3)
    assert len(model.generated().elements) == 8


def test_new_cell_parameters_keep_the_orientation_of_the_cell():
    turn = geometry.rotation_matrix([1.0, 2.0, 3.0], 0.7)
    model = water_model()
    model.cell = model.cell @ turn.T
    old = model.cell.copy()
    model.set_cell_parameters((10.0, 10.0, 12.0), (90.0, 90.0, 90.0))
    assert model.cell == pytest.approx(old * [[1.0], [1.0], [1.2]])


def test_failed_edit_leaves_no_undo_step():
    model = water_model()
    model.push_undo()
    model.translate(None, [1.0, 0.0, 0.0])
    model.undo()
    with pytest.raises(ValueError):
        with model.edit():
            model.positions += 1.0
            model.set_cell_parameters((5.0, 5.0, 5.0), (10.0, 90.0, 170.0))
    assert not model.can_undo and model.can_redo
    assert model.positions == pytest.approx(water_model().positions)


@pytest.mark.parametrize("axis, index", [("a-axis", 0), ("c-axis", 2), ("Z-axis", 2)])
def test_fit_adds_the_vdw_margin_on_every_axis(axis, index):
    model = EditorModel(["C", "C", "O"], [[0, 0, 0], [0, 1.5, 0], [0, 2.9, 0]], cell=np.eye(3) * 30.0)
    result = model.fit_to_axis([0, 1, 2], [2], axis, 0.5, True)
    wanted = 2.9 + 2.0 * geometry.vdw_radius("O")
    assert model.cell_parameters()[0][index] == pytest.approx(wanted)
    assert result["cell_params"]["abc"[index]] == pytest.approx(wanted)


@pytest.mark.parametrize("axis, index", [("b-axis", 1), ("Y-axis", 1)])
def test_fit_turns_a_molecule_that_points_the_other_way(axis, index):
    model = EditorModel(["C", "C", "O"], [[5, 5, 5], [5, 3.5, 5], [5, 2.1, 5]], cell=np.eye(3) * 12.0)
    model.fit_to_axis([0, 1, 2], [2], axis, 0.5, False)
    along = model.positions[:, index]
    assert along[2] > along[1] > along[0]
    assert geometry.detect_bonds(model.positions, model.elements) == [(0, 1, 1), (1, 2, 1)]


def test_drag_of_a_symmetry_copy_follows_the_pointer():
    pytest.importorskip("spglib")
    cell = geometry.cellpar_to_cell((8.0, 9.0, 10.0), (90.0, 105.0, 90.0))
    model = EditorModel(["C"], np.array([[0.13, 0.27, 0.31]]) @ cell, cell=cell, space_group=14)
    before = model.generated()
    delta = np.array([0.3, -0.2, 0.1])
    for op in range(4):
        session = DragSession(model, [0], op)
        session.apply_delta(delta)
        moved = model.generated().cart[op] - before.cart[op]
        session.cancel()
        assert moved == pytest.approx(delta)
