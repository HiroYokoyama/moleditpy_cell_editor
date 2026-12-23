"""The editor state kept in a MoleditPy project file, and its match on load.

MoleditPy saves the molecule without its RDKit properties, so a project
reload loses the ``moleditpy_cell`` record and the space group. The plugin's
save handler stores the asymmetric unit, the space group, the cell and the
bonds; on load the state is matched against the restored molecule:

- the same atoms at the same positions: the whole model comes back,
  space group included (``"full"``);
- the same elements in the same order but moved (edited in MoleditPy after the
  editor was closed): only the cell comes back, in P 1 (``"cell"``);
- anything else: the state belongs to another structure and is dropped.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from . import geometry, host, symmetry
from .model import EditorModel

FORMAT = 1
POSITION_TOLERANCE = host.POSITION_TOLERANCE


def state_from_model(model: EditorModel) -> dict:
    """A JSON-serializable record of the editor model."""
    state = {
        "format": FORMAT,
        "name": model.name,
        "space_group": int(model.space_group),
        "cell": [
            [float(v) for v in row] for row in np.asarray(model.cell, dtype=float)
        ],
        "elements": list(model.elements),
        "frac": [[float(v) for v in row] for row in model.frac_positions],
        "bonds": [[int(i), int(j), int(order)] for i, j, order in model.bonds],
    }
    if model.hall_number is not None:  # not the standard setting of the group
        state["hall_number"] = int(model.hall_number)
    if any(model.atom_data):
        state["atom_data"] = [dict(data) for data in model.atom_data]
    if not all(model.pbc):
        state["pbc"] = list(model.pbc)
    return state


def model_from_state(state) -> Optional[EditorModel]:
    """The model a saved record describes, or None if the record is unusable."""
    if not isinstance(state, dict) or state.get("format") != FORMAT:
        return None
    try:
        cell = np.asarray(state["cell"], dtype=float).reshape(3, 3)
        elements = [str(e) for e in state["elements"]]
        frac = np.asarray(state["frac"], dtype=float).reshape(len(elements), 3)
        if not np.isfinite(cell).all() or not np.isfinite(frac).all():
            return None
        if abs(np.linalg.det(cell)) < 1e-9:
            return None
        if any(not geometry.is_valid_element(e) for e in elements):
            return None
        bonds = [
            (int(i), int(j), int(order))
            for i, j, order in state.get("bonds", [])
            if 0 <= int(i) < len(elements) and 0 <= int(j) < len(elements)
        ]
        positions = (
            geometry.fractional_to_cartesian(frac, cell) if len(elements) else None
        )
        atom_data = state.get("atom_data")
        if not (
            isinstance(atom_data, list)
            and len(atom_data) == len(elements)
            and all(isinstance(data, dict) for data in atom_data)
        ):
            atom_data = None
        return EditorModel(
            elements=elements,
            positions=positions,
            bonds=bonds,
            cell=cell,
            space_group=int(state.get("space_group", 1)),
            name=str(state.get("name", "structure")),
            hall_number=state.get("hall_number"),
            atom_data=atom_data,
            pbc=state.get("pbc", (True, True, True)),
        )
    except (KeyError, TypeError, ValueError):
        return None


def match(state, mol) -> tuple[Optional[str], Optional[EditorModel]]:
    """How a saved record fits the restored molecule: ("full" | "cell" | None, model).

    A ``shown_supercell`` in the record says that the project was saved while
    MoleditPy held that supercell of the structure for display.
    """
    model = model_from_state(state)
    if model is None or mol is None or len(model) == 0:
        return None, None
    try:
        repeats = [int(v) for v in state.get("shown_supercell", (1, 1, 1))]
        copies = int(np.prod(repeats))
        symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
        positions = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
    except Exception:
        return None, None
    # Versions up to 0.5.5 kept the images of a rounded special position apart;
    # the other tries know the molecule of such a project again (their limit was
    # 1e-5 of the cell, which 0.33333 meets in some cells and misses in others).
    kind = None
    for tol in (symmetry.MERGE_TOLERANCE, 1e-4, 1e-6):
        try:
            display = model.generated(tol)
        except Exception:
            return None, None
        if copies * list(display.elements) != symbols:
            continue
        kind = "cell" if copies == 1 else None
        # The same up to whole cells: older projects hold wrapped atoms.
        shift = geometry.cartesian_to_fractional(positions - np.tile(display.cart, (copies, 1)), model.cell)
        shift = geometry.fractional_to_cartesian(shift - np.round(shift), model.cell)
        if np.abs(shift).max() < POSITION_TOLERANCE:
            return "full", model
    return kind, model if kind else None


def match_snapshot(mol, snapshots) -> Optional[dict]:
    """The editor state *mol* shows, or None.

    MoleditPy's own undo brings back a molecule the editor made earlier; the
    state knows its cell and space group, which the molecule may have lost.
    """
    cell = host.cell_from_property(mol)
    bonds = host.structure_of(mol).bonds
    for snap in snapshots:
        if cell is not None and not np.allclose(cell, snap["cell"], atol=1e-4):
            continue
        model = EditorModel()
        model.restore(snap)
        if len(model) == 0 or match(state_from_model(model), mol)[0] != "full":
            continue
        # No bonds at all is the editor's own display copy.
        if not bonds or bonds == sorted(model.display_bonds()):
            return snap
    return None
