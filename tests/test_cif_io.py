import numpy as np
import pytest

from cell_editor import cif_io, geometry
from cell_editor.model import EditorModel


def test_round_trip_p1():
    model = EditorModel(
        elements=["O", "H", "H"],
        positions=np.array([[5.0, 5.0, 5.0], [5.96, 5.0, 5.0], [4.72, 5.76, 5.0]]),
        cell=np.eye(3) * 10.0,
        name="water",
    )
    text = cif_io.write_cif(model)
    data = cif_io.read_cif(text)
    assert data["space_group"] == 1
    assert data["elements"] == ["O", "H", "H"]
    assert data["frac"] == pytest.approx(model.frac_positions, abs=1e-6)
    assert data["lengths"] == pytest.approx((10.0, 10.0, 10.0))


def test_round_trip_symmetry_group():
    pytest.importorskip("spglib")
    cell = geometry.cellpar_to_cell((10.0, 12.0, 14.0), (90.0, 105.0, 90.0))
    model = EditorModel(
        elements=["Si"],
        positions=geometry.fractional_to_cartesian(np.array([[0.13, 0.27, 0.31]]), cell),
        cell=cell,
        space_group=14,
        name="silicon-ish",
    )
    text = cif_io.write_cif(model)
    assert "P 1 21/c 1" in text
    assert "_symmetry_equiv_pos_as_xyz" in text
    # Only the asymmetric-unit site is written, not the 4 generated atoms.
    assert text.count("Si1") == 1
    data = cif_io.read_cif(text)
    assert data["space_group"] == 14
    assert data["elements"] == ["Si"]
    assert data["frac"] == pytest.approx(np.array([[0.13, 0.27, 0.31]]), abs=1e-6)
    assert data["angles"] == pytest.approx((90.0, 105.0, 90.0), abs=1e-4)


def test_read_group_from_symop_loop_only():
    pytest.importorskip("spglib")
    from cell_editor import symmetry

    ops = "\n".join(f"  '{op}'" for op in symmetry.operations_as_xyz(14))
    text = f"""data_test
_cell_length_a 10.0
_cell_length_b 12.0
_cell_length_c 14.0
_cell_angle_alpha 90.0
_cell_angle_beta 105.0
_cell_angle_gamma 90.0
loop_
_symmetry_equiv_pos_as_xyz
{ops}
loop_
_atom_site_label
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
  Si1 0.13 0.27 0.31
"""
    data = cif_io.read_cif(text)
    assert data["space_group"] == 14
    assert data["elements"] == ["Si"]


def test_read_cartesian_sites():
    text = """data_cart
_cell_length_a 10.0
_cell_length_b 10.0
_cell_length_c 10.0
_cell_angle_alpha 90.0
_cell_angle_beta 90.0
_cell_angle_gamma 90.0
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_Cartn_x
_atom_site_Cartn_y
_atom_site_Cartn_z
  Fe1 Fe 1.0 2.0 3.0
"""
    data = cif_io.read_cif(text)
    assert data["elements"] == ["Fe"]
    assert data["frac"] == pytest.approx(np.array([[0.1, 0.2, 0.3]]))


def test_read_missing_cell_raises():
    with pytest.raises(ValueError):
        cif_io.read_cif("data_x\n_atom_site_label Fe\n")


def _cif(rows, columns=(), tags="", name="x"):
    head = [f"data_{name}", *(f"_cell_length_{a} 10.0" for a in "abc")]
    head += [f"_cell_angle_{a} 90.0" for a in ("alpha", "beta", "gamma")]
    head += [tags, "loop_", "_atom_site_label"]
    head += ["_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z", *columns]
    return "\n".join([*head, *rows]) + "\n"


def test_occupancies_and_disorder_are_reported_and_saved():
    text = _cif(
        ["Fe1 0 0 0 0.6 . .", "Ni1 0 0 0 0.4 . .", "O1 0.5 0 0 1 A 1", "O2 0.5 0.1 0 . A 2", "C1 0 0.5 0 1.0 . ."],
        ("_atom_site_occupancy", "_atom_site_disorder_assembly", "_atom_site_disorder_group"),
    )
    data = cif_io.read_cif(text)
    assert "4 site(s)" in data["note"] and "Fe1, Ni1, O1, O2" in data["note"]
    assert data["atom_data"][0] == {"occupancy": 0.6}
    assert data["atom_data"][3] == {"disorder_assembly": "A", "disorder_group": "2"}
    cell = np.eye(3) * 10.0
    model = EditorModel(data["elements"], data["frac"] @ cell, cell=cell, atom_data=data["atom_data"])
    again = cif_io.read_cif(cif_io.write_cif(model))
    assert again["atom_data"] == data["atom_data"]
    assert cif_io.read_cif(_cif(["C1 0 0 0"]))["note"] == ""


def test_left_out_sites_are_reported():
    data = cif_io.read_cif(_cif(["C1 0 0 0", "H1 ? ? ?", "C2 0.1 0.1 0.1", "O1 0.2 0.2"]))
    assert data["elements"] == ["C", "C"]
    assert "H1" in data["note"] and "incomplete" in data["note"]


def test_elements_without_type_symbols_follow_the_formula():
    rows = ["HO1 0 0 0", "CD1 0.1 0 0", "O1 0.2 0 0"]
    assert cif_io.read_cif(_cif(rows, tags="_chemical_formula_sum 'C2 H6 O'"))["elements"] == ["H", "C", "O"]
    assert cif_io.read_cif(_cif(rows, tags="_chemical_formula_sum 'Cd Ho O3'"))["elements"] == ["Ho", "Cd", "O"]
    typed = _cif(["HO1 0 0 0 ?", "X1 0.1 0 0 Cd2+"], ("_atom_site_type_symbol",), "_chemical_formula_sum 'Cd H2'")
    assert cif_io.read_cif(typed)["elements"] == ["H", "Cd"]


def test_deuterium_is_hydrogen_2():
    data = cif_io.read_cif(_cif(["D1 0 0 0 D"], ("_atom_site_type_symbol",)))
    assert data["elements"] == ["H"] and data["atom_data"] == [{"isotope": 2}]


def test_each_structure_of_a_file_can_be_read():
    text = _cif(["C1 0 0 0"], name="one") + _cif(["O1 0 0 0", "N1 0.2 0 0"], name="two")
    assert cif_io.structure_names(text) == ["one", "two"]
    assert cif_io.read_cif(text, 0)["elements"] == ["C"]
    assert cif_io.read_cif(text, 1)["name"] == cif_io.read_cif(text)["name"] == "two"
