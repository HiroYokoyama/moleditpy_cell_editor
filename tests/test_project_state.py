"""The editor state stored in a MoleditPy project and matched on load."""

import json

import numpy as np
import pytest

pytest.importorskip("spglib")

from cell_editor import builder, host, project_state
from cell_editor.model import EditorModel


def rutile():
    model = EditorModel()
    model.replace(builder.build_prototype("Rutile (TiO2)", [], 4.594))
    return model


def test_state_is_json_and_round_trips():
    model = rutile()
    state = json.loads(json.dumps(project_state.state_from_model(model)))
    back = project_state.model_from_state(state)
    assert back.space_group == 136
    assert back.elements == model.elements
    assert np.allclose(back.cell, model.cell)
    assert np.allclose(back.positions, model.positions)
    assert sorted(back.bonds) == sorted(model.bonds)


def test_full_match_restores_the_space_group():
    model = rutile()
    mol = host.mol_from_model(model)
    kind, back = project_state.match(project_state.state_from_model(model), mol)
    assert kind == "full"
    assert back.space_group == 136 and len(back) == 2


def test_moved_atoms_restore_only_the_cell():
    model = rutile()
    mol = host.mol_from_model(model)
    conformer = mol.GetConformer()
    point = conformer.GetAtomPosition(0)
    conformer.SetAtomPosition(0, (point.x + 0.2, point.y, point.z))
    kind, back = project_state.match(project_state.state_from_model(model), mol)
    assert kind == "cell"
    assert np.allclose(back.cell, model.cell)


def test_other_molecule_or_bad_record_is_dropped():
    model = rutile()
    state = project_state.state_from_model(model)
    other = EditorModel(elements=["O", "H", "H"], positions=np.eye(3))
    assert project_state.match(state, host.mol_from_model(other)) == (None, None)
    assert project_state.match({}, host.mol_from_model(model)) == (None, None)
    assert project_state.match({**state, "format": 99}, host.mol_from_model(model)) == (
        None,
        None,
    )
    assert project_state.match(
        {**state, "cell": [[0] * 3] * 3}, host.mol_from_model(model)
    ) == (None, None)
    assert project_state.match(
        {**state, "elements": ["Qq", "O"]}, host.mol_from_model(model)
    ) == (None, None)
    assert project_state.match(state, None) == (None, None)
