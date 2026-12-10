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
