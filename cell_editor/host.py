"""Conversion between the host's RDKit molecule and the editor model.

The cell travels on the molecule as the ``moleditpy_cell`` string property:
compact JSON with the lattice rows in Angstrom, a zero origin and the
periodic directions, the convention shared with the other MoleditPy cell tools.
"""

from __future__ import annotations

import json
from typing import NamedTuple, Optional

import numpy as np
from rdkit import Chem

from . import geometry
from .model import AROMATIC, EditorModel

CELL_PROPERTY = "moleditpy_cell"
#: The host's own mark of a molecule whose bonds come from the distances alone.
UNKNOWN_BONDS_PROPERTY = "_xyz_skip_checks"
POSITION_TOLERANCE = 1e-3  # Angstrom

_BOND_ORDERS = {
    Chem.BondType.SINGLE: 1,
    Chem.BondType.DOUBLE: 2,
    Chem.BondType.TRIPLE: 3,
    Chem.BondType.AROMATIC: AROMATIC,
}
_BOND_TYPES = {order: kind for kind, order in _BOND_ORDERS.items()}
#: Atom data RDKit has no place for travels as atom properties.
_SITE_PROPERTIES = {key: f"cell_editor_{key}" for key in ("occupancy", "disorder_assembly", "disorder_group")}


def cell_property_value(cell, pbc=(True, True, True)) -> str:
    lattice = np.round(np.asarray(cell, dtype=float), 8)
    payload = {
        "version": 1,
        "lattice": lattice.tolist(),
        "origin": [0, 0, 0],
        "pbc": [bool(axis) for axis in pbc],
    }
    return json.dumps(payload, separators=(",", ":"))


def _cell_version_ok(record) -> bool:
    """True for a ``moleditpy_cell`` record of version 1 (no ``version`` means 1)."""
    version = record.get("version", 1)
    return type(version) is int and version == 1


class CellRecord(NamedTuple):
    lattice: np.ndarray
    origin: np.ndarray
    pbc: tuple


def cell_from_property(mol) -> Optional[np.ndarray]:
    record = cell_record(mol)
    return None if record is None else record.lattice


def cell_record(mol) -> Optional[CellRecord]:
    """The ``moleditpy_cell`` record of a molecule, or None without a usable one."""
    if mol is None or not mol.HasProp(CELL_PROPERTY):
        return None
    try:
        payload = json.loads(mol.GetProp(CELL_PROPERTY))
        if not isinstance(payload, dict) or not _cell_version_ok(payload):
            return None
        lattice = np.asarray(payload["lattice"], dtype=float)
        origin, pbc = np.zeros(3), (True, True, True)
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
    return CellRecord(lattice, origin, tuple(pbc))


def atom_data_of(mol) -> list[dict]:
    """Per atom what EditorModel.atom_data holds: charge, isotope, radical, occupancy."""
    found = []
    for atom in mol.GetAtoms():
        data: dict = {}
        if atom.GetFormalCharge():
            data["charge"] = atom.GetFormalCharge()
        if atom.GetIsotope():
            data["isotope"] = atom.GetIsotope()
        if atom.GetNumRadicalElectrons():
            data["radical"] = atom.GetNumRadicalElectrons()
        for key, name in _SITE_PROPERTIES.items():
            if atom.HasProp(name):
                data[key] = float(atom.GetProp(name)) if key == "occupancy" else atom.GetProp(name)
        found.append(data)
    return found


def _set_atom_data(atom, data: dict) -> None:
    atom.SetFormalCharge(int(data.get("charge", 0)))
    atom.SetIsotope(int(data.get("isotope", 0)))
    atom.SetNumRadicalElectrons(int(data.get("radical", 0)))
    for key, name in _SITE_PROPERTIES.items():
        if key in data:
            atom.SetProp(name, str(data[key]))
        else:
            atom.ClearProp(name)


def take_atom_data(model: EditorModel, mol, before=None) -> None:
    """Take charges, isotopes and radicals of the full cell *mol* into the model.

    With *before* (an earlier :func:`atom_data_of`), only of the atoms that
    changed since.  Occupancies stay when the molecule does not know them.
    """
    source = model.generated().source
    found = atom_data_of(mol)
    if len(found) != len(source):
        return
    seen = set()
    for index, (au_index, data) in enumerate(zip(source.tolist(), found)):
        if au_index in seen or (before is not None and data == before[index]):
            continue
        seen.add(au_index)
        sites = {k: v for k, v in model.atom_data[au_index].items() if k in _SITE_PROPERTIES}
        model.atom_data[au_index] = {**sites, **data}


def _bonds_of(mol) -> list[tuple[int, int, int]]:
    return sorted(
        (
            min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
            max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()),
            _BOND_ORDERS.get(b.GetBondType(), 1),
        )
        for b in mol.GetBonds()
    )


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
    model = EditorModel(
        elements=elements, positions=positions, bonds=bonds, name="structure", atom_data=atom_data_of(mol)
    )
    model.orders_unknown = bool(mol.HasProp(UNKNOWN_BONDS_PROPERTY))
    record = cell_record(mol)
    if record is not None:
        model.cell, model.pbc = record.lattice, record.pbc
        shift = -record.origin  # the editor's cell starts at 0, 0, 0
        if np.linalg.det(model.cell) < 0:
            # The same lattice with right-handed vectors, from the opposite corner.
            shift = shift - model.cell.sum(axis=0)
            model.cell = -model.cell
        if shift.any():
            model.translate(None, shift)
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
    atom_data: list  # not compared by same_as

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
    return HostStructure(
        [atom.GetSymbol() for atom in mol.GetAtoms()],
        np.array(positions, dtype=float).reshape(-1, 3),
        _bonds_of(mol),
        cell_from_property(mol),
        atom_data_of(mol),
    )


def share(context, mol) -> None:
    """Make *mol* the host's molecule and tell it whether bond orders are unknown.

    The host then offers no 3D optimization, as for an XYZ file read without them. A
    molecule without the mark only takes back what a marked one before it set.
    """
    window = context.get_main_window()
    known = getattr(window, "is_xyz_derived", False)
    if window is not None and mol is not None:
        before = context.current_molecule
        if mol.HasProp(UNKNOWN_BONDS_PROPERTY):
            window.is_xyz_derived = True
        elif before is not None and before.HasProp(UNKNOWN_BONDS_PROPERTY):
            window.is_xyz_derived = False
    context.current_molecule = mol
    if getattr(window, "is_xyz_derived", False) != known and hasattr(
        context, "set_3d_features_enabled"
    ):
        context.set_3d_features_enabled(True)  # the host sets its buttons only here


def _mark(mol, unknown: bool):
    if unknown:
        mol.SetIntProp(UNKNOWN_BONDS_PROPERTY, 1)
    elif mol.HasProp(UNKNOWN_BONDS_PROPERTY):
        mol.ClearProp(UNKNOWN_BONDS_PROPERTY)
    return mol


def without_bonds(mol):
    """A copy of *mol* with every bond removed, for a bond-free display."""
    if mol is None or mol.GetNumBonds() == 0:
        return mol
    editable = Chem.RWMol(mol)
    for bond in list(editable.GetBonds())[::-1]:
        editable.RemoveBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
    return _mark(editable.GetMol(), True)


def mol_from_model(model: EditorModel, source_mol=None):
    """Build the molecule handed back to the host: the full generated cell.

    When nothing structural changed (P 1, same atoms in the same order with
    the same bonds), the source molecule is cloned so its other properties
    survive; only the coordinates, the atom data and the cell property move.
    """
    display = model.generated()
    data = model.data_of(display.source)
    if source_mol is not None and model.space_group == 1:
        if (
            display.elements == [atom.GetSymbol() for atom in source_mol.GetAtoms()]
            and sorted(model.bonds) == _bonds_of(source_mol)
        ):
            mol = Chem.Mol(source_mol)
            _set_positions(mol, display.cart)
            for atom, known, wanted in zip(mol.GetAtoms(), atom_data_of(mol), data):
                if known != wanted:
                    _set_atom_data(atom, wanted)
            mol.SetProp(CELL_PROPERTY, cell_property_value(model.cell, model.pbc))
            return _mark(mol, model.orders_unknown)
    mol = _build_mol(display.elements, display.cart, model.display_bonds(display), model.cell, data, model.pbc)
    return _mark(mol, model.orders_unknown)


def _set_positions(mol, cart) -> None:
    """Move the molecule; its other conformers follow a shift and are dropped otherwise."""
    if mol.GetNumConformers():
        shift = np.asarray(cart, dtype=float) - mol.GetConformer().GetPositions()
        if not len(shift) or np.abs(shift - shift[0]).max() < 1e-6:
            for conformer in mol.GetConformers():
                conformer.SetPositions(conformer.GetPositions() + (shift[0] if len(shift) else 0.0))
            return
        mol.RemoveAllConformers()
    mol.AddConformer(_conformer(cart), assignId=True)


def _conformer(cart):
    conformer = Chem.Conformer(len(cart))
    for index, point in enumerate(cart):
        conformer.SetAtomPosition(index, Chem.rdGeometry.Point3D(*map(float, point)))
    return conformer


def _build_mol(elements, cart, bonds, cell, data=None, pbc=(True, True, True)):
    editable = Chem.RWMol()
    for index, element in enumerate(elements):
        atom = Chem.Atom(geometry.atomic_number(element))
        if data and data[index]:
            _set_atom_data(atom, data[index])
        editable.AddAtom(atom)
    editable.AddConformer(_conformer(cart), assignId=True)
    aromatic = False
    for i, j, order in bonds:
        kind = _BOND_TYPES.get(int(order), Chem.BondType.SINGLE)
        editable.AddBond(int(i), int(j), kind)
        if kind == Chem.BondType.AROMATIC:
            aromatic = True
            editable.GetBondBetweenAtoms(int(i), int(j)).SetIsAromatic(True)
            editable.GetAtomWithIdx(int(i)).SetIsAromatic(True)
            editable.GetAtomWithIdx(int(j)).SetIsAromatic(True)
    mol = editable.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        if aromatic:  # the ring was cut: no aromatic bonds are left in it
            plain = [(i, j, 1 if order == AROMATIC else order) for i, j, order in bonds]
            return _build_mol(elements, cart, plain, cell, data, pbc)
    mol.SetProp(CELL_PROPERTY, cell_property_value(cell, pbc))
    return mol


def mol_from_supercell(model: EditorModel, repeats, tiled=None):
    """Build the tiled supercell molecule for display in the host view.

    The recorded cell is the supercell lattice, so the host and the other
    cell tools see the structure exactly as displayed.  *tiled* is the result
    of ``model.supercell(repeats)`` when the caller has it already.
    """
    elements, cart, bonds = model.supercell(repeats) if tiled is None else tiled
    data = model.data_of(model.generated().source)
    copies = len(elements) // max(1, len(data))
    mol = _build_mol(elements, cart, bonds, model.supercell_lattice(repeats), data * copies, model.pbc)
    return _mark(mol, model.orders_unknown)
