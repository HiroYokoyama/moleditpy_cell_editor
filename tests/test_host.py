import json
from types import SimpleNamespace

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


def _embedded(smiles):
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMultipleConfs(mol, 2, randomSeed=7)
    return mol


def test_charges_isotopes_and_aromatic_bonds_survive_an_edit():
    from cell_editor import builder

    mol = _embedded("[2H]c1cccc[nH+]1")
    model = host.model_from_mol(mol)
    ring = [i for i, e in enumerate(model.elements) if e == "C"]
    aromatic = [b for b in host.structure_of(mol).bonds if b[2] == host.AROMATIC]
    assert len(ring) == 5 and len(aromatic) == 6

    def check(changed, copies=1):
        assert Chem.GetFormalCharge(changed) == copies
        assert sum(b.GetIsAromatic() for b in changed.GetBonds()) == 6 * copies
        assert sum(a.GetIsotope() == 2 for a in changed.GetAtoms()) == copies

    model.add_atom("He", [0.0, 0.0, 0.0])
    check(host.mol_from_model(model, source_mol=mol))
    check(host.mol_from_supercell(model, (2, 1, 1)), 2)
    frac, elements = model.full_cell()
    model.replace(builder.matrix_supercell(model.cell, frac, elements, np.diag([2, 1, 1])))
    check(host.mol_from_model(model), 2)
    # A cut ring has no aromatic bonds; the molecule is still a valid one.
    cut = host.model_from_mol(mol)
    cut.remove_atoms([ring[0]])
    left = host.mol_from_model(cut)
    assert Chem.GetFormalCharge(left) == 1 and not any(b.GetIsAromatic() for b in left.GetBonds())


def test_other_conformers_stay_while_the_molecule_only_shifts():
    mol = _embedded("CCO")
    apart = mol.GetConformer(1).GetPositions() - mol.GetConformer(0).GetPositions()
    model = host.model_from_mol(mol)  # centred in a new cell
    shown = host.mol_from_model(model, source_mol=mol)
    assert shown.GetNumConformers() == 2
    assert shown.GetConformer(1).GetPositions() - shown.GetConformer(0).GetPositions() == pytest.approx(apart)
    model.translate([0], [0.5, 0.0, 0.0])
    assert host.mol_from_model(model, source_mol=mol).GetNumConformers() == 1


def _at(point, record):
    mol = Chem.RWMol()
    mol.AddAtom(Chem.Atom(10))
    conformer = Chem.Conformer(1)
    conformer.SetAtomPosition(0, point)
    mol.AddConformer(conformer)
    mol.SetProp(host.CELL_PROPERTY, json.dumps(record))
    return mol


def test_origin_and_periodic_directions_of_a_record_are_used():
    model = host.model_from_mol(_at([-9.0, 0.0, 6.0], _record(origin=[-10.0, -5.5, 0.0], pbc=[True, True, False])))
    assert model.positions[0] == pytest.approx([1.0, 5.5, 6.0])
    written = json.loads(host.mol_from_model(model).GetProp(host.CELL_PROPERTY))
    assert written["pbc"] == [True, True, False] and written["origin"] == [0, 0, 0]


def test_left_handed_record_becomes_right_handed():
    lattice = [LATTICE[1], LATTICE[0], LATTICE[2]]
    model = host.model_from_mol(_at([1.0, 2.0, 3.0], _record(lattice=lattice)))
    assert np.linalg.det(model.cell) > 0
    assert model.frac_positions[0] == pytest.approx([1 - 2 / 11, 1 - 1 / 10, 1 - 3 / 12])


def _ethene():
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("C=C"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    return mol


def _shared(mol, before=None, flag=False):
    window = SimpleNamespace(is_xyz_derived=flag)
    buttons = []
    context = SimpleNamespace(
        current_molecule=before,
        get_main_window=lambda: window,
        set_3d_features_enabled=lambda on: buttons.append((on, window.is_xyz_derived)),
    )
    host.share(context, mol)
    assert context.current_molecule is mol
    assert buttons == ([] if window.is_xyz_derived is flag else [(True, not flag)])
    return window.is_xyz_derived


def test_host_knows_when_bond_orders_are_unknown():
    """MoleditPy must not optimize bonds that come from the distances alone."""
    source = _ethene()
    model = host.model_from_mol(source)
    known = host.mol_from_model(model, source_mol=source)
    assert _shared(known) is False
    assert _shared(known, flag=True) is True  # set by another reader

    model.push_undo()
    model.detect_bonds()
    detected = host.mol_from_model(model, source_mol=known)
    assert _shared(detected) is True
    assert _shared(host.mol_from_supercell(model, (2, 1, 1))) is True
    assert host.model_from_mol(detected).orders_unknown is True
    assert _shared(known, before=detected, flag=True) is False

    model.set_bond(0, 1, 2)  # by hand
    assert _shared(host.mol_from_model(model), before=detected, flag=True) is False


def test_undo_brings_the_known_orders_back():
    model = host.model_from_mol(_ethene())
    model.push_undo()
    model.detect_bonds()
    assert model.orders_unknown
    model.undo()
    assert not model.orders_unknown


def test_the_view_without_bonds_is_marked():
    mol = _ethene()
    assert _shared(host.without_bonds(mol)) is True
    assert not mol.HasProp("_xyz_skip_checks")
