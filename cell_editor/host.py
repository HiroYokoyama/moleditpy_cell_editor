"""Conversion between the host's RDKit molecule and the editor model.

The cell travels on the molecule as the ``moleditpy_cell`` string property:
compact JSON with the lattice rows in Angstrom, a zero origin and full
periodicity, the convention shared with the other MoleditPy cell tools.
"""

from __future__ import annotations

import json
from typing import NamedTuple, Optional

import numpy as np
from rdkit import Chem

from . import geometry
from .model import EditorModel

CELL_PROPERTY = "moleditpy_cell"
POSITION_TOLERANCE = 1e-3  # Angstrom

_BOND_ORDERS = {
    Chem.BondType.SINGLE: 1,
    Chem.BondType.DOUBLE: 2,
    Chem.BondType.TRIPLE: 3,
    Chem.BondType.AROMATIC: 1,
}
_BOND_TYPES = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}


def cell_property_value(cell) -> str:
    lattice = np.round(np.asarray(cell, dtype=float), 8)
    payload = {
        "version": 1,
        "lattice": lattice.tolist(),
        "origin": [0, 0, 0],
        "pbc": [True, True, True],
    }
    return json.dumps(payload, separators=(",", ":"))


def _cell_version_ok(record) -> bool:
    """True for a ``moleditpy_cell`` record of version 1 (no ``version`` means 1)."""
    version = record.get("version", 1)
    return type(version) is int and version == 1


def cell_from_property(mol) -> Optional[np.ndarray]:
    if mol is None or not mol.HasProp(CELL_PROPERTY):
        return None
    try:
        payload = json.loads(mol.GetProp(CELL_PROPERTY))
        if not isinstance(payload, dict) or not _cell_version_ok(payload):
            return None
        lattice = np.asarray(payload["lattice"], dtype=float)
        if "origin" in payload:
            origin = np.asarray(payload["origin"], dtype=float)
            if origin.shape != (3,) or not np.isfinite(origin).all():
                return None
        if "pbc" in payload:
            pbc = payload["pbc"]
            if (
                not isinstance(pbc, (list, tuple))
                or len(pbc) != 3
                or not all(isinstance(axis, bool) for axis in pbc)
            ):
                return None
    except (ValueError, KeyError, TypeError):
        return None
    if lattice.shape != (3, 3) or not np.isfinite(lattice).all():
        return None
    if abs(float(np.linalg.det(lattice))) < 1e-6:
        return None
    return lattice


def model_from_mol(mol) -> EditorModel:
    elements: list[str] = []
    positions: list[list[float]] = []
    conformer = mol.GetConformer() if mol.GetNumConformers() else None
    for index, atom in enumerate(mol.GetAtoms()):
        elements.append(atom.GetSymbol())
        if conformer is not None:
            point = conformer.GetAtomPosition(index)
            positions.append([point.x, point.y, point.z])
        else:
            positions.append([0.0, 0.0, 0.0])
    bonds = [
        (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), _BOND_ORDERS.get(bond.GetBondType(), 1))
        for bond in mol.GetBonds()
    ]
    model = EditorModel(elements=elements, positions=positions, bonds=bonds, name="structure")
    cell = cell_from_property(mol)
    if cell is not None:
        model.cell = cell
    elif len(model):
        radii = np.array([geometry.vdw_radius(e) for e in model.elements])
        params = geometry.autofit_cell_params(model.positions, radii, None)
        model.cell = geometry.cellpar_to_cell(
            (params["a"], params["b"], params["c"]),
            (params["alpha"], params["beta"], params["gamma"]),
        )
        # The middle of the box the cell was fitted to, not the centre of mass:
        # with a heavy atom at one end the other end would stick out.
        reach = radii[:, None]
        low = (model.positions - reach)[model.positions.argmin(axis=0), range(3)]
        high = (model.positions + reach)[model.positions.argmax(axis=0), range(3)]
        model.translate(None, model.cell.sum(axis=0) / 2.0 - (low + high) / 2.0)
    return model


class HostStructure(NamedTuple):
    """What the editor handed to MoleditPy, to notice when it changes there."""

    symbols: list
    positions: np.ndarray
    bonds: list
    cell: Optional[np.ndarray]

    def same_as(self, other: "HostStructure") -> bool:
        if self.symbols != other.symbols or self.bonds != other.bonds:
            return False
        if self.positions.size and np.abs(self.positions - other.positions).max() > POSITION_TOLERANCE:
            return False
        # MoleditPy's own undo loses the cell record; that alone is no change.
        return self.cell is None or other.cell is None or np.allclose(self.cell, other.cell, atol=1e-4)


def structure_of(mol) -> HostStructure:
    count = mol.GetNumAtoms()
    positions = mol.GetConformer().GetPositions() if mol.GetNumConformers() else np.zeros((count, 3))
    bonds = sorted(
        (
            min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
            max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
            _BOND_ORDERS.get(b.GetBondType(), 1),
        )
        for b in mol.GetBonds()
    )
    return HostStructure(
        [atom.GetSymbol() for atom in mol.GetAtoms()],
        np.array(positions, dtype=float).reshape(-1, 3),
        bonds,
        cell_from_property(mol),
    )


def without_bonds(mol):
    """A copy of *mol* with every bond removed, for a bond-free display."""
    if mol is None or mol.GetNumBonds() == 0:
        return mol
    editable = Chem.RWMol(mol)
    for bond in list(editable.GetBonds())[::-1]:
        editable.RemoveBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
    return editable.GetMol()


def mol_from_model(model: EditorModel, source_mol=None):
    """Build the molecule handed back to the host: the full generated cell.

    When nothing structural changed (P 1, same atoms in the same order with
    the same bonds), the source molecule is cloned so its charges and other
    properties survive; only the coordinates and the cell property move.
    """
    display = model.generated()
    if source_mol is not None and model.space_group == 1:
        source_bonds = sorted(
            (min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), _BOND_ORDERS.get(b.GetBondType(), 1))
            for b in source_mol.GetBonds()
        )
        if (
            display.elements == [atom.GetSymbol() for atom in source_mol.GetAtoms()]
            and sorted(model.bonds) == source_bonds
        ):
            mol = Chem.Mol(source_mol)
            conformer = Chem.Conformer(len(display.elements))
            for index, point in enumerate(display.cart):
                conformer.SetAtomPosition(index, Chem.rdGeometry.Point3D(*map(float, point)))
            mol.RemoveAllConformers()
            mol.AddConformer(conformer, assignId=True)
            mol.SetProp(CELL_PROPERTY, cell_property_value(model.cell))
            return mol

    editable = Chem.RWMol()
    for element in display.elements:
        editable.AddAtom(Chem.Atom(geometry.atomic_number(element)))
    conformer = Chem.Conformer(len(display.elements))
    for index, point in enumerate(display.cart):
        conformer.SetAtomPosition(index, Chem.rdGeometry.Point3D(*map(float, point)))
    editable.AddConformer(conformer, assignId=True)
    for i, j, order in model.display_bonds(display):
        editable.AddBond(int(i), int(j), _BOND_TYPES.get(int(order), Chem.BondType.SINGLE))
    mol = editable.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        pass
    mol.SetProp(CELL_PROPERTY, cell_property_value(model.cell))
    return mol


def _build_mol(elements, cart, bonds, cell):
    editable = Chem.RWMol()
    for element in elements:
        editable.AddAtom(Chem.Atom(geometry.atomic_number(element)))
    conformer = Chem.Conformer(len(elements))
    for index, point in enumerate(cart):
        conformer.SetAtomPosition(index, Chem.rdGeometry.Point3D(*map(float, point)))
    editable.AddConformer(conformer, assignId=True)
    for i, j, order in bonds:
        editable.AddBond(int(i), int(j), _BOND_TYPES.get(int(order), Chem.BondType.SINGLE))
    mol = editable.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        pass
    mol.SetProp(CELL_PROPERTY, cell_property_value(cell))
    return mol


def mol_from_supercell(model: EditorModel, repeats):
    """Build the tiled supercell molecule for display in the host view.

    The recorded cell is the supercell lattice, so the host and the other
    cell tools see the structure exactly as displayed.
    """
    elements, cart, bonds = model.supercell(repeats)
    return _build_mol(elements, cart, bonds, model.supercell_lattice(repeats))
