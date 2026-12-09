import json

import numpy as np
import pytest
from rdkit import Chem

from cell_editor import host

LATTICE = [[10.0, 0.0, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 12.0]]


def _mol(record=None, raw=None):
    mol = Chem.MolFromSmiles("O")
    if raw is not None:
        mol.SetProp(host.CELL_PROPERTY, raw)
    elif record is not None:
        mol.SetProp(host.CELL_PROPERTY, json.dumps(record))
    return mol


def _record(**overrides):
    record = {"lattice": LATTICE, "origin": [0.0, 0.0, 0.0], "pbc": [True, True, True]}
    record.update(overrides)
    return record


def test_valid_record_returns_the_lattice():
    cell = host.cell_from_property(_mol(_record()))
    assert cell == pytest.approx(np.array(LATTICE))


def test_no_property_gives_none():
    assert host.cell_from_property(_mol()) is None
    assert host.cell_from_property(None) is None


def test_malformed_json_gives_none():
    assert host.cell_from_property(_mol(raw="not json")) is None


def test_determinant_just_below_threshold_is_rejected():
    # det = 0.01 * 0.01 * 0.005 = 5e-7: inside the old 1e-9..1e-6 window
    # where this reader used to accept a lattice everyone else rejects.
    lattice = [[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.005]]
    assert host.cell_from_property(_mol(_record(lattice=lattice))) is None


def test_determinant_just_above_threshold_is_accepted():
    # det = 0.01 * 0.01 * 0.02 = 2e-6
    lattice = [[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.02]]
    cell = host.cell_from_property(_mol(_record(lattice=lattice)))
    assert cell == pytest.approx(np.array(lattice))


def test_malformed_pbc_is_rejected():
    assert host.cell_from_property(_mol(_record(pbc="yes"))) is None
    assert host.cell_from_property(_mol(_record(pbc=[True, False]))) is None
    assert host.cell_from_property(_mol(_record(pbc=[1, 1, 1]))) is None
    assert host.cell_from_property(_mol(_record(pbc=[]))) is None


def test_partial_pbc_is_accepted():
    cell = host.cell_from_property(_mol(_record(pbc=[True, True, False])))
    assert cell == pytest.approx(np.array(LATTICE))


def test_absent_pbc_and_origin_are_accepted():
    record = _record()
    del record["pbc"], record["origin"]
    cell = host.cell_from_property(_mol(record))
    assert cell == pytest.approx(np.array(LATTICE))


def test_malformed_origin_is_rejected():
    assert host.cell_from_property(_mol(_record(origin=[1.0, 2.0]))) is None
    assert host.cell_from_property(_mol(_record(origin=[float("inf"), 0.0, 0.0]))) is None


def test_shifted_origin_is_accepted():
    cell = host.cell_from_property(_mol(_record(origin=[-24.8, -24.9, -24.5])))
    assert cell == pytest.approx(np.array(LATTICE))


def test_written_records_are_version_1():
    assert json.loads(host.cell_property_value(np.diag([5.0, 5.0, 5.0])))["version"] == 1


def test_version_1_and_unversioned_records_are_read():
    assert host.cell_from_property(_mol(_record(version=1))) is not None
    assert host.cell_from_property(_mol(_record())) is not None


@pytest.mark.parametrize("version", [2, 0, "1", 1.0, True, None])
def test_other_record_versions_are_refused(version):
    assert host.cell_from_property(_mol(_record(version=version))) is None


def test_a_non_object_record_is_refused():
    assert host.cell_from_property(_mol(raw="[1, 2, 3]")) is None
