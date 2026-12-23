import numpy as np
import pytest

from cell_editor import elements3d


def _single(rotation, translation):
    elements = elements3d.elements_from_operations(
        np.array([rotation]), np.array([translation], dtype=float)
    )
    assert len(elements) == 1
    return elements[0]


def test_classify_kinds():
    assert elements3d.classify(np.diag([-1, 1, -1]), np.array([0.0, 0.5, 0.0])) == ("axis", 2)
    assert elements3d.classify(np.diag([1, -1, 1]), np.zeros(3)) == ("plane", None)
    assert elements3d.classify(-np.eye(3, dtype=int), np.array([0.5, 0.5, 0.5])) == ("centre", None)
    assert elements3d.classify(np.eye(3, dtype=int), np.zeros(3)) == ("identity", None)
    assert elements3d.classify(np.eye(3, dtype=int), np.array([0.5, 0.0, 0.0])) == ("translation", None)


def test_screw_axis_along_b():
    element = _single(np.diag([-1, 1, -1]), np.array([0.0, 0.5, 0.0]))
    assert isinstance(element, elements3d.AxisElement)
    assert element.order == 2
    assert element.screw
    assert element.pitch == pytest.approx(0.5)
    assert tuple(element.direction) == (0, 1, 0)


def test_mirror_plane_normal_b():
    element = _single(np.diag([1, -1, 1]), np.zeros(3))
    assert isinstance(element, elements3d.PlaneElement)
    assert not element.glide
    assert tuple(element.normal) == (0, 1, 0)
    assert element.offset == pytest.approx(0.0)


def test_glide_plane():
    element = _single(np.diag([1, -1, 1]), np.array([0.5, 0.0, 0.0]))
    assert isinstance(element, elements3d.PlaneElement)
    assert element.glide
    assert np.asarray(element.glide_vector) == pytest.approx((0.5, 0.0, 0.0))


def test_inversion_centre():
    element = _single(-np.eye(3, dtype=int), np.array([0.5, 0.5, 0.5]))
    assert isinstance(element, elements3d.CentreElement)
    assert np.asarray(element.point) == pytest.approx((0.25, 0.25, 0.25))


def test_identity_and_translation_yield_no_elements():
    rotations = np.array([np.eye(3, dtype=int), np.eye(3, dtype=int)])
    translations = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    assert elements3d.elements_from_operations(rotations, translations) == []


def test_plane_polygon_on_cell_face():
    polygon = elements3d.plane_polygon((1, 0, 0), 0.0)
    assert len(polygon) == 4
    for point in polygon:
        assert point[0] == pytest.approx(0.0, abs=1e-9)
        assert 0.0 <= point[1] <= 1.0
        assert 0.0 <= point[2] <= 1.0


def test_axis_clipping_diagonal():
    segment = elements3d.clip_axis_to_cell((0.0, 0.0, 0.0), (1, 1, 1))
    assert segment is not None
    start, end = segment
    assert start == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)
    assert end == pytest.approx((1.0, 1.0, 1.0), abs=1e-9)


def test_axis_clipping_outside():
    assert elements3d.clip_axis_to_cell((2.0, 0.5, 0.5), (0, 1, 0)) is None


def test_p21c_element_counts():
    # P21/c has four operations: identity, a 2_1 screw along b, an
    # inversion, and a c-glide perpendicular to b.  After dedupe that is
    # exactly one screw-axis family, one glide-plane family and one
    # inversion centre (at the origin).
    elements = elements3d.elements_for_group(14)
    axes = [e for e in elements if isinstance(e, elements3d.AxisElement)]
    planes = [e for e in elements if isinstance(e, elements3d.PlaneElement)]
    centres = [e for e in elements if isinstance(e, elements3d.CentreElement)]
    assert len(axes) == 1
    assert axes[0].screw
    assert tuple(axes[0].direction) == (0, 1, 0)
    assert len(planes) == 1
    assert planes[0].glide
    assert tuple(planes[0].normal) == (0, 1, 0)
    assert len(centres) == 1
    assert np.asarray(centres[0].point) == pytest.approx((0.0, 0.0, 0.0))


def _of(kind, elements):
    return [e for e in elements if isinstance(e, kind)]


def test_the_cell_shows_every_inversion_centre_axis_and_plane():
    pytest.importorskip("spglib")
    centres = _of(elements3d.CentreElement, elements3d.elements_in_cell(2))
    points = {tuple(np.round(e.point, 6)) for e in centres}
    assert points == {(x, y, z) for x in (0, 0.5, 1) for y in (0, 0.5, 1) for z in (0, 0.5, 1)}

    p21c = elements3d.elements_in_cell(14)
    assert sorted(e.offset for e in _of(elements3d.PlaneElement, p21c)) == pytest.approx([0.25, 0.75])
    axes = _of(elements3d.AxisElement, p21c)
    assert all(e.screw and tuple(e.direction) == (0, 1, 0) for e in axes)
    assert {(round(e.point[0], 6), round(e.point[2], 6)) for e in axes} == {
        (x, z) for x in (0, 0.5, 1) for z in (0.25, 0.75)
    }

    p4 = {(tuple(np.round(e.point[:2], 6)), e.order, e.screw) for e in elements3d.elements_in_cell(75)}
    assert p4 == {((x, y), 4, False) for x, y in ((0, 0), (0, 1), (1, 0), (1, 1), (0.5, 0.5))} | {
        ((x, y), 2, False) for x, y in ((0, 0.5), (0.5, 0), (1, 0.5), (0.5, 1))
    }


def test_centred_group_has_mirrors_and_glides_between_them():
    pytest.importorskip("spglib")
    planes = _of(elements3d.PlaneElement, elements3d.elements_in_cell(5 + 3))  # C m
    assert sorted((round(e.offset, 6), e.glide) for e in planes) == [
        (0.0, False), (0.25, True), (0.5, False), (0.75, True), (1.0, False)
    ]


def test_plane_through_the_far_corner_is_whole():
    for normal, offset in (((1, 0, 0), 1.0), ((1, -1, 0), 0.0)):
        assert len(elements3d.plane_polygon(normal, offset)) == 4
