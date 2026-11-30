import numpy as np
import pytest

from cell_editor import geometry


def test_cellpar_round_trip():
    lengths = (5.0, 6.0, 7.0)
    angles = (80.0, 100.0, 110.0)
    cell = geometry.cellpar_to_cell(lengths, angles)
    back_lengths, back_angles = geometry.cell_to_cellpar(cell)
    assert back_lengths == pytest.approx(lengths, abs=1e-8)
    assert back_angles == pytest.approx(angles, abs=1e-6)


def test_cellpar_cubic():
    cell = geometry.cellpar_to_cell((4.0, 4.0, 4.0), (90.0, 90.0, 90.0))
    assert cell == pytest.approx(np.eye(3) * 4.0, abs=1e-10)


def test_cellpar_invalid():
    with pytest.raises(ValueError):
        geometry.cellpar_to_cell((0.0, 5.0, 5.0), (90.0, 90.0, 90.0))
    with pytest.raises(ValueError):
        geometry.cellpar_to_cell((5.0, 5.0, 5.0), (200.0, 90.0, 90.0))
    with pytest.raises(ValueError):
        geometry.cellpar_to_cell((5.0, 5.0, 5.0), (150.0, 150.0, 150.0))


def test_fractional_cartesian_round_trip():
    cell = geometry.cellpar_to_cell((5.0, 6.0, 7.0), (80.0, 100.0, 110.0))
    frac = np.array([[0.1, 0.2, 0.3], [0.9, 0.8, 0.7]])
    cart = geometry.fractional_to_cartesian(frac, cell)
    assert geometry.cartesian_to_fractional(cart, cell) == pytest.approx(frac)


def test_wrap_fractional():
    frac = np.array([[1.25, -0.1, 0.5], [2.0, 0.9999999995, -1.0]])
    wrapped = geometry.wrap_fractional(frac)
    assert wrapped == pytest.approx(np.array([[0.25, 0.9, 0.5], [0.0, 0.0, 0.0]]), abs=1e-8)


def test_min_image_offset():
    cell = np.eye(3) * 10.0
    offset = geometry.min_image_cart_offset(cell, np.array([1.0, 5.0, 5.0]), np.array([9.0, 5.0, 5.0]))
    assert offset == pytest.approx(np.array([-2.0, 0.0, 0.0]))


def test_rotation_matrix_quarter_turn():
    matrix = geometry.rotation_matrix(np.array([0.0, 0.0, 1.0]), np.pi / 2)
    rotated = geometry.rotate_points(np.array([[1.0, 0.0, 0.0]]), matrix, np.zeros(3))
    assert rotated[0] == pytest.approx(np.array([0.0, 1.0, 0.0]), abs=1e-10)


def test_euler_xyz_matches_single_axis():
    matrix = geometry.euler_xyz_matrix((90.0, 0.0, 0.0))
    rotated = geometry.rotate_points(np.array([[0.0, 1.0, 0.0]]), matrix, np.zeros(3))
    assert rotated[0] == pytest.approx(np.array([0.0, 0.0, 1.0]), abs=1e-10)


def test_principal_axis():
    points = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 2.0, 0.0], [3.0, 3.0, 0.0]])
    axis = geometry.principal_axis(points)
    expected = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    assert abs(float(axis @ expected)) == pytest.approx(1.0, abs=1e-10)


def test_autofit_sizes():
    positions = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    radii = np.array([1.0, 1.0])
    params = geometry.autofit_cell_params(positions, radii, None)
    assert params["a"] == pytest.approx(4.0)
    assert params["b"] == pytest.approx(2.0)
    assert params["c"] == pytest.approx(2.0)
    assert (params["alpha"], params["beta"], params["gamma"]) == (90.0, 90.0, 90.0)


def test_rotation_angle_search_finds_fit():
    cell = np.eye(3) * 6.0
    # A rod along x rotated 30 degrees about z sticks out of the cell in y;
    # the search rotates about z, so an angle near -30 or 150 degrees fits.
    rod = np.array([[3.0, 3.0, 3.0], [3.0 + 2.5, 3.0 + 1.44, 3.0], [3.0 - 2.5, 3.0 - 1.44, 3.0]])
    angle = geometry.rotation_angle_search(rod, np.array([0.0, 0.0, 1.0]), np.array([3.0, 3.0, 3.0]), cell, [1])
    rotated = geometry.rotate_points(rod, geometry.rotation_matrix(np.array([0.0, 0.0, 1.0]), angle), np.array([3.0, 3.0, 3.0]))
    frac = geometry.cartesian_to_fractional(rotated, cell)
    assert frac[:, 1].min() >= -1e-9
    assert frac[:, 1].max() <= 1.0 + 1e-9


def test_detect_bonds():
    positions = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [5.0, 5.0, 5.0]])
    bonds = geometry.detect_bonds(positions, ["O", "H", "H"])
    assert bonds == [(0, 1, 1)]


def test_element_helpers():
    assert geometry.normalize_symbol("fe") == "Fe"
    assert geometry.is_valid_element("Fe")
    assert not geometry.is_valid_element("Xx")
    assert geometry.vdw_radius("C") == pytest.approx(1.7)
    assert geometry.atomic_number("O") == 8
