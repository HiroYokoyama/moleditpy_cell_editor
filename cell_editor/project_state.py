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

from . import geometry
from .model import EditorModel

FORMAT = 1
POSITION_TOLERANCE = 1e-3  # Angstrom


def state_from_model(model: EditorModel) -> dict:
    """A JSON-serializable record of the editor model."""
    return {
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
        return EditorModel(
            elements=elements,
            positions=positions,
            bonds=bonds,
            cell=cell,
            space_group=int(state.get("space_group", 1)),
            name=str(state.get("name", "structure")),
        )
    except (KeyError, TypeError, ValueError):
        return None


def match(state, mol) -> tuple[Optional[str], Optional[EditorModel]]:
    """How a saved record fits the restored molecule: ("full" | "cell" | None, model)."""
    model = model_from_state(state)
    if model is None or mol is None or len(model) == 0:
        return None, None
    try:
        symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
        positions = np.asarray(mol.GetConformer().GetPositions(), dtype=float)
    except Exception:
        return None, None
    try:
        display = model.generated()
    except Exception:
        return None, None
    if list(display.elements) != symbols:
        return None, None
    if len(positions) == len(display.cart) and np.allclose(
        positions, display.cart, atol=POSITION_TOLERANCE
    ):
        return "full", model
    return "cell", model
