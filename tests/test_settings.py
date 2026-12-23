"""Space-group settings of a CIF, rounded special positions and unwrapped atoms."""

import json

import numpy as np
import pytest
from rdkit import Chem

from cell_editor import builder, cif_io, geometry, host, project_state, symmetry
from cell_editor.model import EditorModel

needs_spglib = pytest.mark.skipif(not symmetry.SPGLIB_AVAILABLE, reason="spglib is not installed")

P21N = ["x, y, z", "-x+1/2, y+1/2, -z+1/2", "-x, -y, -z", "x+1/2, -y+1/2, z+1/2"]
SITE = (0.13, 0.27, 0.31)


def cif(operations=(), sites=(("C1", SITE),), tags="", cell=(8.0, 9.0, 10.0, 90.0, 103.0, 90.0), quote="'",
        key="_symmetry_equiv_pos_as_xyz", name="test"):
    lines = [f"data_{name}"]
    for label, value in zip(("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma"), cell):
        lines.append(f"_cell_{label} {value}")
    lines += [tags] if tags else []
    if operations:
        lines += ["loop_", key, *(f"{quote}{op}{quote}" for op in operations)]
    lines += ["loop_", "_atom_site_label", "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z"]
    lines += [f"{label} {x} {y} {z}" for label, (x, y, z) in sites]
    return "\n".join(lines) + "\n"


def load(text):
    data = cif_io.read_cif(text)
    cell = geometry.cellpar_to_cell(data["lengths"], data["angles"])
    return data, EditorModel(
        elements=data["elements"], positions=geometry.fractional_to_cartesian(data["frac"], cell), cell=cell,
        space_group=data["space_group"], hall_number=data["hall_number"], name=data["name"],
    )


def expected(operations, sites):
    """The images worked out here, straight from the operations in the file."""
    images = []
    for _label, site in sites:
        for op in operations:
            rotation, translation = symmetry.parse_symmetry_operation(op)
            images.append(rotation @ np.array(site) + translation)
    return np.array(images)


def assert_same_sites(found, wanted, tol=2e-3):
    assert len(found) == len(wanted)
    delta = np.asarray(found)[:, None, :] - np.asarray(wanted)[None, :, :]
    near = (np.abs(delta - np.round(delta)) < tol).all(axis=2)
    assert near.any(axis=0).all() and near.any(axis=1).all()


# -- the operations of the file -------------------------------------------------


@needs_spglib
@pytest.mark.parametrize("tags", ["_space_group_IT_number 14", "_symmetry_space_group_name_H-M 'P 21/n'", ""])
def test_p21n_uses_the_operations_of_the_file(tags):
    data, model = load(cif(P21N, tags=tags))
    assert data["space_group"] == 14 and data["note"] == ""
    assert_same_sites(model.generated().frac, expected(P21N, [("C1", SITE)]))
    assert sorted(symmetry.operations_as_xyz(14, model.hall_number)) == sorted(P21N)


@needs_spglib
def test_save_cif_keeps_the_setting():
    _data, model = load(cif(P21N, tags="_space_group_IT_number 14"))
    text = cif_io.write_cif(model)
    assert "'P 1 21/n 1'" in text and "-x+1/2, y+1/2, -z+1/2" in text
    _again, back = load(text)
    assert back.hall_number == model.hall_number
    assert_same_sites(back.generated().frac, model.generated().frac, 1e-6)


@needs_spglib
def test_every_setting_is_recognised_and_fits_its_cell():
    for hall in range(1, 531):
        number = symmetry.number_of_setting(hall)
        setting = symmetry.hall_setting(number, hall)
        rotations, translations = symmetry.operations_for(number, setting)
        # In another order, and with the digits a file has.
        found = symmetry.setting_for_operations(rotations[::-1], np.round(translations[::-1], 3))
        assert symmetry.number_of_setting(found) == number
        again = symmetry.operations_as_xyz(number, symmetry.hall_setting(number, found))
        assert sorted(again) == sorted(symmetry.operations_as_xyz(number, setting))
        lengths, angles = symmetry.apply_constraints(number, (5.1, 6.2, 7.3), (82.0, 86.0, 94.0), setting)
        assert symmetry.fits_cell(hall, lengths, angles, 1e-9), hall
        assert np.array_equal(rotations[0], np.eye(3)) and not translations[0].any()


@needs_spglib
@pytest.mark.parametrize(
    "tags, cell, symbol",
    [
        ("_symmetry_space_group_name_H-M 'P 21/n'", (8, 9, 10, 90, 103, 90), "P 1 21/n 1"),
        ("_symmetry_space_group_name_H-M 'P 21/n'\n_space_group_IT_number 14", (8, 9, 10, 90, 103, 90), "P 1 21/n 1"),
        ("_symmetry_space_group_name_H-M 'P 21/n'", (8, 9, 10, 90, 90, 103), "P 1 1 21/n"),
        ("_symmetry_space_group_name_Hall '-P 2yab'", (8, 9, 10, 90, 103, 90), "P 1 21/a 1"),
        ("_symmetry_space_group_name_H-M 'P b n m'", (5.3, 5.5, 7.6, 90, 90, 90), "P 21/b 21/n 21/m"),
        ("_space_group_name_H-M_alt 'F d -3 m :1'", (5.4, 5.4, 5.4, 90, 90, 90), "F 41/d -3 2/m:1"),
        ("_space_group_name_H-M_alt 'R -3 m H'", (4, 4, 20, 90, 90, 120), "R -3 2/m"),
        ("_space_group_IT_number 166", (6, 6, 6, 60, 60, 60), "R -3 2/m:R"),
    ],
)
def test_symbols_pick_the_setting_without_operations(tags, cell, symbol):
    data, _model = load(cif(tags=tags, cell=cell))
    assert symmetry.info_for(data["space_group"], data["hall_number"]).full_symbol == symbol
    assert symbol in data["note"]  # the user is told what was assumed


@needs_spglib
def test_operations_win_over_the_group_number():
    data, model = load(cif(P21N, tags="_space_group_IT_number 62"))
    assert data["space_group"] == 14 and "No. 62" in data["note"]
    assert len(model.generated().elements) == 4
    data, model = load(cif(["x, y, z"], tags="_space_group_IT_number 14"))
    assert data["space_group"] == 1 and "x, y, z" in data["note"]
    assert len(model.generated().elements) == 1


@needs_spglib
def test_unknown_setting_opens_as_the_full_cell_in_p1():
    # I -1: a centred cell of P -1 that spglib does not list.
    operations = ["-x, -y, -z", "x, y, z", "x+1/2, y+1/2, z+1/2", "-x+1/2, -y+1/2, -z+1/2"]
    sites = [("Si1", (0.1, 0.2, 0.3)), ("O1", (0.0, 0.0, 0.0))]
    data, model = load(cif(operations, sites, tags="_symmetry_space_group_name_H-M 'I -1'"))
    assert data["space_group"] == 1 and "I -1" in data["note"]
    assert data["elements"].count("Si") == 4 and data["elements"].count("O") == 2
    silicon = data["frac"][[e == "Si" for e in data["elements"]]]
    assert_same_sites(silicon, expected(operations, sites[:1]))
    assert silicon[0] == pytest.approx(sites[0][1])
    assert len(model.generated().elements) == 6


def test_unknown_group_without_operations_is_reported():
    data = cif_io.read_cif(cif(tags="_symmetry_space_group_name_H-M 'Q 9'"))
    assert data["space_group"] == 1 and "Q 9" in data["note"]
    assert cif_io.read_cif(cif(tags="_symmetry_space_group_name_H-M 'P 1'"))["note"] == ""


def test_operations_without_spglib_give_the_full_cell(monkeypatch):
    monkeypatch.setattr(symmetry, "_spglib", None)
    monkeypatch.setattr(symmetry, "SPGLIB_AVAILABLE", False)
    data = cif_io.read_cif(cif(P21N, tags="_space_group_IT_number 14"))
    assert data["space_group"] == 1 and "spglib" in data["note"]
    assert_same_sites(data["frac"], expected(P21N, [("C1", SITE)]))


@needs_spglib
def test_unquoted_and_unreadable_operations():
    data, _model = load(cif(P21N, quote=""))
    assert data["space_group"] == 14
    with pytest.raises(ValueError, match="cannot be read"):
        cif_io.read_cif(cif([*P21N[:3], "x+1/2, oops, z"]))
    assert load(cif([*P21N, "?"]))[0]["space_group"] == 14


@needs_spglib
def test_symmetry_of_another_structure_is_not_mixed_in():
    first = cif(P21N, tags="_space_group_IT_number 14", name="one")
    second = cif(["x, y, z", "-x, -y, -z"], name="two")
    data, _model = load(first + second + "data_refs\n_journal_year 2020\n")
    assert data["space_group"] == 2 and data["name"] == "two" and data["note"] == ""


@needs_spglib
def test_magnetic_cif_applies_operations_and_centrings():
    text = cif(["x, y, z, +1", "-x, -y, -z, -1"], key="_space_group_symop_magn_operation.xyz").replace(
        "loop_\n_atom", "loop_\n_space_group_symop_magn_centering.xyz\n'x, y, z, +1'\n'x+1/2, y+1/2, z, -1'\nloop_\n_atom"
    )
    _data, model = load(text)
    wanted = ["x, y, z", "-x, -y, -z", "x+1/2, y+1/2, z", "-x+1/2, -y+1/2, -z"]
    assert_same_sites(model.generated().frac, expected(wanted, [("C1", SITE)]))


@needs_spglib
def test_cell_edits_undo_and_projects_keep_the_setting():
    _data, model = load(cif(P21N))
    hall = model.hall_number
    model.push_undo()
    model.set_space_group(2)
    assert model.hall_number is None
    model.undo()
    assert model.hall_number == hall
    state = json.loads(json.dumps(project_state.state_from_model(model)))
    kind, back = project_state.match(state, host.mol_from_model(model))
    assert kind == "full" and back.hall_number == hall
    assert "hall_number" not in project_state.state_from_model(EditorModel(["C"], [[0, 0, 0]], space_group=14))

    rhombohedral = symmetry.settings_for_symbol("R -3 m :R")[0]
    model = EditorModel(["Bi"], [[0, 0, 0]], cell=geometry.cellpar_to_cell((4.7,) * 3, (57.0,) * 3),
                        space_group=166, hall_number=rhombohedral)
    model.set_cell_parameters((4.8, 4.8, 4.8), (58.0, 58.0, 58.0))
    assert model.cell_parameters()[1] == pytest.approx((58.0, 58.0, 58.0))


# -- rounded special positions --------------------------------------------------


@needs_spglib
@pytest.mark.parametrize("third, two_thirds", [(0.3333, 0.6667), (0.33333, 0.66667), (0.333, 0.667), (1 / 3, 2 / 3)])
def test_rounded_thirds_are_one_site(third, two_thirds):
    cell = geometry.cellpar_to_cell((3.209, 3.209, 5.211), (90, 90, 120))
    model = EditorModel(["Mg"], np.array([[third, two_thirds, 0.25]]) @ cell, cell=cell, space_group=194)
    display = model.generated()
    assert len(display.elements) == 2
    assert_same_sites(display.frac, [[1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]], 1e-9)
    assert host.mol_from_model(model).GetNumAtoms() == 2
    # The saved file is exact, so another program does not multiply the atom.
    assert "0.33333333 0.66666667 0.25000000" in cif_io.write_cif(model)


@needs_spglib
def test_rounded_x_2x_is_one_site():
    cell = geometry.cellpar_to_cell((10.0, 10.0, 7.0), (90, 90, 120))
    exact = symmetry.generate([[0.1234, 0.2468, 0.1]], ["O"], 194, cell=cell)
    rounded = symmetry.generate([[0.1234, 0.2469, 0.1]], ["O"], 194, cell=cell)
    assert len(rounded.elements) == len(exact.elements) == 12


@needs_spglib
def test_close_atoms_of_a_disordered_site_stay():
    cell = np.eye(3) * 10.0
    # 0.06 A from an inversion centre: its image is another atom 0.12 A away.
    split = symmetry.generate([[0.006, 0.0, 0.0]], ["O"], 2, cell=cell)
    assert len(split.elements) == 2
    assert split.frac[0] == pytest.approx([0.006, 0.0, 0.0])
    # Two sites of the file are never merged, however close, nor two elements on one point.
    pair = symmetry.generate([[0.2, 0.2, 0.2], [0.201, 0.2, 0.2], [0.2, 0.2, 0.2]], ["O", "O", "N"], 2, cell=cell)
    assert len(pair.elements) == 6


@needs_spglib
@pytest.mark.parametrize("third, two_thirds", [(0.3333, 0.6667), (0.33333, 0.66667)])
def test_project_saved_with_tripled_atoms_is_recognised(third, two_thirds):
    cell = geometry.cellpar_to_cell((3.209, 3.209, 5.211), (90, 90, 120))
    model = EditorModel(["Mg"], np.array([[third, two_thirds, 0.25]]) @ cell, cell=cell, space_group=194)
    old = model.generated(1e-6)
    assert len(old.elements) == 6
    mol = host.mol_from_model(EditorModel(old.elements, geometry.wrap_fractional(old.frac) @ cell, cell=cell))
    kind, back = project_state.match(project_state.state_from_model(model), mol)
    assert kind == "full" and len(back.generated().elements) == 2


# -- atoms are not wrapped ------------------------------------------------------


def split_water():
    """O at x = 9.8 and its two H on the other side of a 10 A box."""
    return EditorModel(
        ["O", "H", "H"], [[9.8, 5.0, 5.0], [0.76, 5.0, 5.0], [0.52, 5.76, 5.0]],
        bonds=[(0, 1, 1), (0, 2, 1)], cell=np.eye(3) * 10.0,
    )


@pytest.mark.parametrize("bonds", [[(0, 1, 1), (0, 2, 1)], []])
def test_complete_molecule_reaches_moleditpy(bonds):
    model = split_water()
    model.bonds = list(bonds)  # a file gives the pieces without bonds
    model.complete_molecule()
    points = host.mol_from_model(model).GetConformer().GetPositions()
    assert np.linalg.norm(points[1:] - points[0], axis=1) == pytest.approx([0.96, 1.047], abs=1e-3)


def test_complete_molecule_adds_the_bonds_it_closes():
    model = split_water()
    model.bonds = []
    model.add_atom("H", [0.76, 5.7, 5.0])
    model.set_bond(1, 3, 1)  # some bonds, but none across the boundary
    model.complete_molecule()
    assert (0, 1, 1) in model.bonds and (0, 2, 1) in model.bonds


def test_p1_atoms_stay_outside_the_cell_until_wrapped():
    model = split_water()
    model.positions[:] = [[9.8, 5.0, 5.0], [10.76, 5.0, 5.0], [10.52, 5.76, 5.0]]
    assert model.generated().cart == pytest.approx(model.positions)
    model.wrap()
    assert model.generated().frac.max() < 1.0


@needs_spglib
def test_copies_of_a_molecule_are_not_cut():
    water = np.array([[0.02, 0.0, 0.02], [-0.076, 0.0, 0.02], [0.048, 0.076, 0.02]])
    model = EditorModel(["O", "H", "H"], water * 10.0, cell=np.eye(3) * 10.0, space_group=14)
    display = model.generated()
    assert display.frac[display.op_index == 0] == pytest.approx(water)
    for op in range(4):
        cart = display.cart[display.op_index == op]
        assert np.linalg.norm(cart[1:] - cart[0], axis=1) == pytest.approx([0.96, 0.81], abs=1e-2)
        centre = display.frac[display.op_index == op].mean(axis=0)
        if op:
            assert (centre > -1e-5).all() and (centre < 1.0).all()


@needs_spglib
@pytest.mark.parametrize("prototype", builder.PROTOTYPES, ids=lambda p: p.name)
def test_every_atom_of_a_prototype_is_in_the_cell_once(prototype):
    model = EditorModel()
    model.replace(builder.build_prototype(prototype.name, [], 4.5))
    display = model.generated()
    alone = symmetry.generate(model.frac_positions, model.elements, model.space_group, cell=model.cell)
    assert display.elements == alone.elements
    delta = display.frac - alone.frac
    assert delta == pytest.approx(np.round(delta), abs=1e-6)  # only whole cells apart


def test_opening_a_molecule_keeps_it_in_one_piece():
    # Iodine at one end: the centre of mass is far from the middle.
    count = 11
    positions = [[1.28 * i + (0.8 if i else 0.0), 0.3 * (i % 2), 0.0] for i in range(count)]
    mol = Chem.RWMol()
    conformer = Chem.Conformer(count)
    for i, point in enumerate(positions):
        mol.AddAtom(Chem.Atom(53 if i == 0 else 6))
        conformer.SetAtomPosition(i, point)
        if i:
            mol.AddBond(i - 1, i, Chem.BondType.SINGLE)
    mol.AddConformer(conformer, assignId=True)
    model = host.model_from_mol(mol.GetMol())
    shown = host.mol_from_model(model).GetConformer().GetPositions()
    assert np.diff(shown, axis=0) == pytest.approx(np.diff(positions, axis=0))
    assert model.frac_positions.min() > 0.0 and model.frac_positions.max() < 1.0
