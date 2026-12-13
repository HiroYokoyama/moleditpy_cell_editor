import numpy as np
import pytest

from cell_editor import geometry, symmetry

pytestmark = pytest.mark.skipif(
    not symmetry.SPGLIB_AVAILABLE, reason="spglib is not installed"
)


def test_all_230_groups_listed():
    groups = symmetry.space_groups()
    assert len(groups) == 230
    assert [g.number for g in groups] == list(range(1, 231))
    assert groups[0].symbol == "P1"
    assert groups[0].crystal_system == "Triclinic"
    assert symmetry.info_for(229).crystal_system == "Cubic"
    assert symmetry.info_for(194).crystal_system == "Hexagonal"


def test_operations_count_p21c():
    rotations, translations = symmetry.operations_for(14)
    assert len(rotations) == 4
    assert rotations.shape == (4, 3, 3)
    assert translations.shape == (4, 3)


def test_generate_im3m_fe():
    gen = symmetry.generate(np.array([[0.0, 0.0, 0.0]]), ["Fe"], 229)
    assert len(gen.elements) == 2
    assert sorted(map(tuple, np.round(gen.frac, 6))) == [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)]
    assert (gen.source == 0).all()


def test_generate_fd3m_si():
    gen = symmetry.generate(np.array([[0.125, 0.125, 0.125]]), ["Si"], 227)
    assert len(gen.elements) == 8
    assert set(gen.elements) == {"Si"}


def test_generate_fm3m_nacl():
    frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    gen = symmetry.generate(frac, ["Na", "Cl"], 225)
    assert gen.elements.count("Na") == 4
    assert gen.elements.count("Cl") == 4
    assert sorted(gen.source.tolist()) == [0, 0, 0, 0, 1, 1, 1, 1]


def test_generate_p21c_general_position():
    gen = symmetry.generate(np.array([[0.13, 0.27, 0.31]]), ["O"], 14)
    assert len(gen.elements) == 4
    assert sorted(gen.op_index.tolist()) == [0, 1, 2, 3]


def test_generate_p63mmc_special_position():
    gen = symmetry.generate(np.array([[1 / 3, 2 / 3, 0.25]]), ["Mg"], 194)
    assert len(gen.elements) == 2


def test_constraints_per_system():
    cubic = symmetry.constraints(229)
    assert cubic["length_groups"] == (0, 0, 0)
    assert cubic["angle_fixed"] == (90.0, 90.0, 90.0)
    hexagonal = symmetry.constraints(194)
    assert hexagonal["length_groups"] == (0, 0, 1)
    assert hexagonal["angle_fixed"] == (90.0, 90.0, 120.0)
    tetragonal = symmetry.constraints(100)
    assert tetragonal["length_groups"] == (0, 0, 1)
    assert tetragonal["angle_fixed"] == (90.0, 90.0, 90.0)
    orthorhombic = symmetry.constraints(47)
    assert orthorhombic["length_groups"] == (0, 1, 2)
    assert orthorhombic["angle_fixed"] == (90.0, 90.0, 90.0)
    monoclinic = symmetry.constraints(14)
    assert monoclinic["angle_fixed"] == (90.0, None, 90.0)
    rhombohedral = symmetry.constraints(155)
    assert rhombohedral["length_groups"] == (0, 0, 1)
    assert rhombohedral["angle_fixed"] == (90.0, 90.0, 120.0)
    triclinic = symmetry.constraints(2)
    assert triclinic["angle_fixed"] == (None, None, None)


def test_all_230_space_groups_preserve_metric_tensor():
    from cell_editor import geometry

    for number in range(1, 231):
        lengths, angles = symmetry.apply_constraints(
            number, (5.1, 6.2, 7.3), (82.0, 86.0, 94.0)
        )
        cell = geometry.cellpar_to_cell(lengths, angles)
        metric = cell @ cell.T
        rotations, _ = symmetry.operations_for(number)
        for rot in rotations:
            assert np.allclose(rot.T @ metric @ rot, metric, atol=1e-8), (
                f"Space group {number} rotation does not preserve constrained metric tensor"
            )


def test_apply_constraints_cubic_averages():
    lengths, angles = symmetry.apply_constraints(229, (4.0, 5.0, 6.0), (80.0, 95.0, 100.0))
    assert lengths == pytest.approx((5.0, 5.0, 5.0))
    assert angles == (90.0, 90.0, 90.0)


def test_format_operation_identity():
    assert symmetry.format_operation(np.eye(3, dtype=int), np.zeros(3)) == "x, y, z"


def test_format_operation_screw():
    rotation = np.diag([1, -1, -1])
    translation = np.array([0.0, 0.5, 0.0])
    assert symmetry.format_operation(rotation, translation) == "x, -y+1/2, -z"


def test_format_operation_two_translations():
    rotation = np.diag([-1, 1, -1])
    translation = np.array([0.5, 0.25, 0.0])
    assert symmetry.format_operation(rotation, translation) == "-x+1/2, y+1/4, -z"


def test_format_operation_mixed_terms():
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    assert symmetry.format_operation(rotation, np.zeros(3)) == "-y, x, z"


def test_operations_as_xyz_p1():
    assert symmetry.operations_as_xyz(1) == ["x, y, z"]


def test_parse_symmetry_operation_round_trip():
    rotations, translations = symmetry.operations_for(14)
    for rotation, translation in zip(rotations, translations):
        text = symmetry.format_operation(rotation, translation)
        parsed_r, parsed_t = symmetry.parse_symmetry_operation(text)
        assert np.array_equal(parsed_r, rotation)
        assert parsed_t == pytest.approx(np.mod(translation, 1.0))


def test_number_for_symbol():
    assert symmetry.number_for_symbol("P 1 21/c 1") == 14
    assert symmetry.number_for_symbol("Fm-3m") == 225
    assert symmetry.number_for_symbol("not a group") is None


def test_operation_bookkeeping_matches_generation():
    frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    gen = symmetry.generate(frac, ["Na", "Cl"], 225)
    rotations, translations = symmetry.operations_for(225)
    for position, source, op_index in zip(gen.frac, gen.source, gen.op_index):
        expected = geometry.wrap_fractional(
            rotations[op_index] @ frac[source] + translations[op_index]
        )
        assert position == pytest.approx(expected, abs=1e-5)
