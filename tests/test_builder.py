"""The cell builders: prototypes, symmetry finding, reduction, supercells, slabs, formats."""

import numpy as np
import pytest

pytest.importorskip("spglib")

from cell_editor import builder, geometry, symmetry


def full(structure):
    gen = symmetry.generate(structure.frac, structure.elements, structure.space_group)
    return structure.cell, gen.frac, gen.elements


@pytest.mark.parametrize("proto", builder.PROTOTYPES, ids=lambda p: p.name)
def test_prototype_regenerates_and_is_found_again(proto):
    structure = builder.build_prototype(proto.name, [], proto.a)
    cell, frac, elements = full(structure)
    assert len(elements) == proto.atoms
    found = builder.find_symmetry(cell, frac, elements)
    assert found.space_group == proto.space_group
    assert (
        len(symmetry.generate(found.frac, found.elements, found.space_group).elements)
        == proto.atoms
    )


@pytest.mark.parametrize(
    "name, density",
    [
        ("fcc (Cu)", 8.935),
        ("Diamond (Si)", 2.329),
        ("Rocksalt (NaCl)", 2.164),
        ("hcp (Mg)", 1.737),
    ],
)
def test_prototype_density_matches_the_literature(name, density):
    structure = builder.build_prototype(name, [], builder.prototype(name).a)
    cell, _frac, elements = full(structure)
    assert builder.cell_info(cell, elements)["density"] == pytest.approx(
        density, abs=0.01
    )


def test_prototype_elements_and_free_parameter():
    structure = builder.build_prototype(
        "Wurtzite (ZnO)", ["Ga", "n"], 3.19, 5.19, 0.377
    )
    assert structure.elements == ["Ga", "N"]
    assert structure.frac[1][2] == pytest.approx(0.377)
    lengths, angles = geometry.cell_to_cellpar(structure.cell)
    assert lengths == pytest.approx((3.19, 3.19, 5.19))
    assert angles[2] == pytest.approx(120.0)
    with pytest.raises(ValueError):
        builder.build_prototype("fcc (Cu)", ["Qq"], 3.6)


def test_find_symmetry_of_a_p1_cell_recovers_the_asymmetric_unit():
    # A rocksalt cell written in P 1 with slightly noisy positions.
    cell, frac, elements = full(builder.build_prototype("Rocksalt (NaCl)", [], 5.64))
    noisy = frac + np.random.default_rng(0).normal(0, 1e-4, frac.shape)
    found = builder.find_symmetry(cell, noisy, elements, symprec=1e-2)
    assert found.space_group == 225
    assert sorted(found.elements) == ["Cl", "Na"]


def test_primitive_and_niggli():
    cell, frac, elements = full(builder.build_prototype("fcc (Cu)", [], 3.615))
    prim = builder.primitive_cell(cell, frac, elements)
    assert len(prim.elements) == 1
    lengths, angles = geometry.cell_to_cellpar(prim.cell)
    assert lengths == pytest.approx((3.615 / np.sqrt(2),) * 3)
    assert angles == pytest.approx((60.0, 60.0, 60.0))
    skew = np.array([[1, 0, 0], [3, 1, 0], [0, 0, 1]]) @ cell
    niggli = builder.niggli_cell(
        skew, geometry.cartesian_to_fractional(frac @ cell, skew), elements
    )
    assert geometry.cell_to_cellpar(niggli.cell)[0] == pytest.approx((3.615,) * 3)


def test_matrix_supercell_counts_and_volume():
    cell, frac, elements = full(builder.build_prototype("fcc (Cu)", [], 3.615))
    sup = builder.matrix_supercell(
        cell, frac, elements, [[1, -1, 0], [1, 1, 0], [0, 0, 1]]
    )
    assert len(sup.elements) == 8
    assert abs(np.linalg.det(sup.cell)) == pytest.approx(2 * abs(np.linalg.det(cell)))
    # No two atoms on top of each other (periodic distance).
    f = sup.frac
    d = (f[:, None, :] - f[None, :, :] + 0.5) % 1.0 - 0.5
    dist = np.linalg.norm(d @ sup.cell, axis=2) + np.eye(len(f)) * 99
    assert dist.min() == pytest.approx(3.615 / np.sqrt(2), abs=1e-6)
    with pytest.raises(ValueError):
        builder.matrix_supercell(
            cell, frac, elements, [[1, 0, 0], [1, 0, 0], [0, 0, 1]]
        )


@pytest.mark.parametrize("hkl", [(1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 1, 1)])
def test_slab_is_normal_to_c_with_the_vacuum(hkl):
    cell, frac, elements = full(builder.build_prototype("fcc (Cu)", [], 3.615))
    slab = builder.slab(cell, frac, elements, hkl, 2, 12.0)
    a, b, c = slab.cell
    assert np.dot(a, c) == pytest.approx(0, abs=1e-8) and np.dot(b, c) == pytest.approx(
        0, abs=1e-8
    )
    cart = slab.frac @ slab.cell
    normal = c / np.linalg.norm(c)
    heights = cart @ normal
    gap = np.linalg.norm(c) - (heights.max() - heights.min())
    assert gap == pytest.approx(12.0)
    assert np.all((slab.frac[:, 2] > 0) & (slab.frac[:, 2] < 1))
    # The in-plane vectors lie in the (hkl) plane, and the basis keeps the volume.
    basis = builder.surface_basis(cell, hkl)
    assert basis[0] @ np.array(hkl) == 0 and basis[1] @ np.array(hkl) == 0
    assert abs(round(np.linalg.det(basis))) == 1


def test_add_vacuum_sets_the_gap_and_keeps_the_layer():
    cell, frac, elements = full(
        builder.build_prototype("Graphene (hexagonal layer)", [], 2.46)
    )
    out = builder.add_vacuum(cell, frac, elements, 2, 20.0)
    assert geometry.cell_to_cellpar(out.cell)[0][2] == pytest.approx(20.0)
    assert out.frac[:, 2] == pytest.approx([0.5, 0.5])
    first = geometry.cell_to_cellpar(out.cell)[0][:2]
    assert first == pytest.approx((2.46, 2.46))


def test_formula_and_z():
    assert builder.formula(["Cl"] * 4 + ["Na"] * 4) == ("NaCl", 4)
    assert builder.formula(["O", "O", "O", "Ti", "Sr"]) == ("SrTiO3", 1)
    assert builder.formula(["O", "C", "H", "H", "H", "H"]) == ("CH4O", 1)
    assert builder.formula([]) == ("", 0)


def test_poscar_and_extxyz_round_trip():
    cell, frac, elements = full(
        builder.build_prototype("Perovskite (SrTiO3)", [], 3.905)
    )
    text = builder.write_poscar(cell, frac, elements, "STO")
    back = builder.read_poscar(text)
    assert back.elements == ["Sr", "Ti", "O", "O", "O"]
    assert np.allclose(back.cell, cell)
    xyz = builder.read_extxyz(builder.write_extxyz(cell, frac, elements))
    assert np.allclose(xyz.frac % 1.0, frac % 1.0, atol=1e-8)
    qe = builder.write_qe(cell, frac, elements)
    assert "ATOMIC_POSITIONS crystal" in qe and "nat = 5, ntyp = 3" in qe


def test_poscar_cartesian_selective_and_scale():
    text = """Si
  2.0
 2.715 0 0
 0 2.715 0
 0 0 2.715
 Si
 2
Selective dynamics
Cartesian
 0 0 0 T T T
 0.67875 0.67875 0.67875 F F F
"""
    structure = builder.read_poscar(text)
    assert geometry.cell_to_cellpar(structure.cell)[0] == pytest.approx((5.43,) * 3)
    assert structure.frac[1] == pytest.approx([0.25, 0.25, 0.25])
    with pytest.raises(ValueError):
        builder.read_poscar(text.replace(" Si\n 2\n", " 2\n"))


def test_slab_uses_the_smallest_surface_cell():
    cell, frac, elements = full(builder.build_prototype("fcc (Cu)", [], 3.615))
    slab = builder.slab(cell, frac, elements, (1, 1, 1), 4, 10.0)
    assert len(slab.elements) == 4  # one atom per (111) layer
    lengths, angles = geometry.cell_to_cellpar(slab.cell)
    assert lengths[:2] == pytest.approx((3.615 / np.sqrt(2),) * 2)
    assert angles[2] in (pytest.approx(60.0), pytest.approx(120.0))
    heights = np.sort((slab.frac @ slab.cell)[:, 2])
    assert np.diff(heights) == pytest.approx([3.615 / np.sqrt(3)] * 3)


def test_matrix_supercell_of_a_slab_keeps_boundary_atoms():
    cell, frac, elements = full(builder.build_prototype("fcc (Cu)", [], 3.924))
    slab = builder.slab(cell, frac, elements, (1, 1, 1), 2, 12.0)
    sup = builder.matrix_supercell(
        slab.cell, slab.frac, slab.elements, [[2, 0, 0], [0, 2, 0], [0, 0, 1]]
    )
    assert len(sup.elements) == 4 * len(slab.elements)
    edge = slab.frac.copy()
    edge[0, 0] = 1.0 - 1e-12  # on the boundary within rounding
    again = builder.matrix_supercell(
        slab.cell, edge, slab.elements, [[3, 0, 0], [0, 1, 0], [0, 0, 1]]
    )
    assert len(again.elements) == 3 * len(slab.elements)


def _handedness(cell, frac):
    cart = np.asarray(frac) @ np.asarray(cell)
    return np.sign(np.linalg.det(cart[1:4] - cart[0]))


CHIRAL = np.array([[0.1, 0.1, 0.1], [0.3, 0.1, 0.1], [0.1, 0.25, 0.1], [0.1, 0.1, 0.4]])


def test_left_handed_cells_keep_the_chirality():
    elements = ["C", "F", "Cl", "Br"]
    cell = np.diag([10.0, 11.0, 12.0])
    before = _handedness(cell, CHIRAL)
    swapped = builder.matrix_supercell(cell, CHIRAL, elements, [[0, 1, 0], [1, 0, 0], [0, 0, 1]])
    order = [swapped.elements.index(e) for e in elements]
    assert _handedness(swapped.cell, swapped.frac[order]) == before
    assert "reversed" in swapped.note
    text = builder.write_poscar(cell[[1, 0, 2]], CHIRAL[:, [1, 0, 2]], elements)
    loaded = builder.read_poscar(text)
    assert _handedness(loaded.cell, loaded.frac) == before


def test_poscar_scale_applies_to_cartesian_positions():
    text = """Si
  {scale}
 1 0 0
 0 1 0
 0 0 1
 Si
 1
Cartesian
 0.5 0.5 0.5
"""
    volume = builder.read_poscar(text.format(scale="-64"))
    assert geometry.cell_to_cellpar(volume.cell)[0] == pytest.approx((4.0,) * 3)
    assert volume.frac[0] == pytest.approx([0.5] * 3)
    three = builder.read_poscar(text.format(scale="4.0 5.0 6.0"))
    assert geometry.cell_to_cellpar(three.cell)[0] == pytest.approx((4.0, 5.0, 6.0))
    assert three.frac[0] == pytest.approx([0.5] * 3)
    commented = builder.read_poscar(text.format(scale="4.0 ! Angstrom"))
    assert geometry.cell_to_cellpar(commented.cell)[0] == pytest.approx((4.0,) * 3)
    for bad in ("0.0", "1 -1 1", "x"):
        with pytest.raises(ValueError):
            builder.read_poscar(text.format(scale=bad))


def test_vacuum_does_not_tear_a_layer_at_the_boundary():
    cell = geometry.cellpar_to_cell((3.16, 3.16, 12.3), (90, 90, 120))
    z = 1.56 / 12.3
    frac = np.array([[1 / 3, 2 / 3, 0.0], [2 / 3, 1 / 3, z], [2 / 3, 1 / 3, 1.0 - z]])
    out = builder.add_vacuum(cell, frac, ["Mo", "S", "S"], 2, 20.0)
    heights = (out.frac @ out.cell)[:, 2]
    assert out.cell[2, 2] == pytest.approx(3.12 + 20.0)
    assert heights - heights[0] == pytest.approx([0.0, 1.56, -1.56])
    # A layer that is in one piece already, and a molecule longer than the cell, stay.
    whole = np.array([[0.0, 0.0, -0.1], [0.0, 0.0, 0.1]])
    assert builder._cut_at_largest_gap(whole, 2) is whole
    long = np.array([[0.0, 0.0, z] for z in (0.0, 0.4, 0.8, 1.2)])
    assert builder._cut_at_largest_gap(long, 2) is long


def test_extxyz_columns_follow_the_properties():
    head = 'Lattice="10 0 0 0 10 0 0 0 10" Properties={}'
    rows = {
        "species:S:1:pos:R:3": "O 1 2 3",
        "id:I:1:species:S:1:pos:R:3": "7 O 1 2 3",
        "species:S:1:forces:R:3:pos:R:3": "O 9 9 9 1 2 3",
        "pos:R:3:Z:I:1": "1 2 3 8",
    }
    for properties, row in rows.items():
        found = builder.read_extxyz(f"1\n{head.format(properties)}\n{row}\n")
        assert found.elements == ["O"]
        assert found.frac[0] == pytest.approx([0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        builder.read_extxyz(f"1\n{head.format('species:S:1:forces:R:3')}\nO 1 2 3\n")
