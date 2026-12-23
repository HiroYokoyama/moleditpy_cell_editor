"""Compact CIF reader/writer.

The writer emits the cell, the space group (name and number), the symmetry
operation loop and the asymmetric-unit sites.  The reader treats the sites
in the file as an asymmetric unit.  The file's own operation loop decides the
group and its setting; the Hall symbol, the name and the number are used only
without one.  Operations that belong to none of spglib's settings are applied
here, and the full cell is returned in P 1.
"""

from __future__ import annotations

import re
from typing import Optional

import numpy as np

from . import geometry, symmetry

_NUMBER_KEYS = ("_space_group_it_number", "_symmetry_int_tables_number")
_SYMBOL_KEYS = (
    "_space_group_name_h-m_alt",
    "_symmetry_space_group_name_h-m",
    "_space_group.symmetry_space_group_name_h-m",
)
_SYMOP_KEYS = (
    "_symmetry_equiv_pos_as_xyz",
    "_space_group_symop_operation_xyz",
    "_space_group_symop.operation_xyz",
)
# A magnetic CIF lists the operations and, apart from them, the centring
# translations of the magnetic cell, which its sites belong to.
_MAGNETIC_OPERATION_KEYS = (
    "_space_group_symop_magn_operation.xyz",
    "_space_group_symop_magn_operation_xyz",
)
_MAGNETIC_CENTERING_KEYS = (
    "_space_group_symop_magn_centering.xyz",
    "_space_group_symop_magn_centering_xyz",
)
_ALL_SYMOP_KEYS = _SYMOP_KEYS + _MAGNETIC_OPERATION_KEYS + _MAGNETIC_CENTERING_KEYS
_HALL_KEYS = ("_space_group_name_hall", "_symmetry_space_group_name_hall")
_FRACT_KEYS = ("_atom_site.fract_x", "_atom_site.fract_y", "_atom_site.fract_z")
_CART_KEYS = ("_atom_site.cartn_x", "_atom_site.cartn_y", "_atom_site.cartn_z")
_INCOMPLETE = "incomplete"  # marks a row that ends before its last column


def _tokens(line: str) -> list[str]:
    tokens: list[str] = []
    index, length = 0, len(line)
    while index < length:
        char = line[index]
        if char.isspace():
            index += 1
            continue
        if char == "#":
            break
        if char in "'\"":
            end = index + 1
            while end < length:
                if line[end] == char and (end + 1 == length or line[end + 1].isspace()):
                    break
                end += 1
            if end < length:
                tokens.append(line[index + 1 : end])
                index = end + 1
                continue
        end = index
        while end < length and not line[end].isspace():
            end += 1
        tokens.append(line[index:end])
        index = end
    return tokens


def _logical_lines(text: str) -> list[str]:
    lines: list[str] = []
    in_field = False
    buffer: list[str] = []
    for raw in text.splitlines():
        if in_field:
            if raw.startswith(";"):
                lines.append("\n".join(buffer))
                in_field = False
                buffer = []
            else:
                buffer.append(raw)
            continue
        if raw.startswith(";"):
            in_field = True
            buffer = [raw[1:]] if raw[1:].strip() else []
            continue
        stripped = raw.strip()
        if stripped:
            lines.append(stripped)
    return lines


def _symop_values(line: str, headers: list[str]) -> list[str]:
    """Values of one loop line, an unquoted ``x, y, z`` as one value."""
    values = _tokens(line)
    before = len(headers) - 1
    if (
        headers
        and headers[-1] in _ALL_SYMOP_KEYS
        and len(values) > before + 1
        and values[before].count(",") < 2
        and "," in line
    ):
        return values[:before] + ["".join(values[before:])]
    return values


def _has_sites(headers) -> bool:
    return any(key in headers for key in _FRACT_KEYS + _CART_KEYS)


def structure_names(text: str) -> list[str]:
    """The names of the structures in a CIF, in file order; :func:`read_cif` takes the index."""
    return [name or f"structure {index + 1}" for index, (_t, _l, name) in enumerate(_structures(_blocks(text)))]


def _structures(blocks) -> list:
    return [block for block in blocks if any(_has_sites(headers) for headers, _rows in block[1])]


def _parse(text: str, index: int = -1):
    """(tags, loops, name) of one structure in the file, the last one by default.

    Data blocks without sites are read along with it; the tags and loops of
    another structure are not, so its symmetry cannot be mixed in.
    """
    blocks = _blocks(text)
    structures = _structures(blocks)
    if not structures:
        return blocks[-1]
    own_tags, own_loops, name = structures[index]
    others = [block for block in blocks if block not in structures]
    tags: dict[str, str] = {}
    for block_tags, _loops, _name in others:
        tags.update(block_tags)
    tags.update(own_tags)
    return tags, own_loops + [loop for block in others for loop in block[1]], name


def _blocks(text: str) -> list:
    """(tags, loops, name) of every data block."""
    lines = _logical_lines(text)
    tags: dict[str, str] = {}
    loops: list[tuple[list[str], list[dict[str, str]]]] = []
    name = ""
    blocks = [(tags, loops, name)]
    index = 0
    while index < len(lines):
        line = lines[index]
        lower = line.lower()
        if lower.startswith("data_"):
            tags, loops = {}, []
            name = line[5:].strip() or name
            blocks.append((tags, loops, name))
            index += 1
            continue
        if lower == "loop_":
            index += 1
            headers = []
            while index < len(lines) and lines[index].startswith("_"):
                headers.append(lines[index].split()[0].lower().replace("_atom_site_", "_atom_site."))
                index += 1
            values: list[str] = []
            while index < len(lines):
                current = lines[index]
                current_lower = current.lower()
                if current_lower == "loop_" or current.startswith("_") or current_lower.startswith("data_"):
                    break
                values.extend(_symop_values(current, headers))
                index += 1
            rows = []
            if headers:
                width = len(headers)
                for start in range(0, len(values) - width + 1, width):
                    rows.append(dict(zip(headers, values[start : start + width])))
                rest = len(values) % width
                if rest and _has_sites(headers):  # a cut last line
                    rows.append({**dict(zip(headers, values[-rest:])), _INCOMPLETE: ""})
            loops.append((headers, rows))
            continue
        if line.startswith("_"):
            parts = _tokens(line)
            if len(parts) >= 2:
                tags[parts[0].lower()] = parts[1]
            elif index + 1 < len(lines):
                tags[parts[0].lower()] = lines[index + 1]
                index += 1
        index += 1
    return blocks


def _number(raw: str) -> float:
    text = str(raw).strip().strip("'\"")
    if "(" in text:
        text = text[: text.index("(")]
    return float(text)


def _formula_elements(tags) -> set[str]:
    """The elements ``_chemical_formula_sum`` names, or an empty set."""
    text = _tag(tags, ("_chemical_formula_sum", "_chemical_formula.sum"))
    return set(re.findall(r"[A-Z][a-z]?", text))


def _element_from_label(raw: str, known=frozenset()) -> str:
    """The element a label or type symbol starts with.

    Two letters win over one (Ho, not H, for HO1) unless only the one-letter
    element is among the *known* ones of the formula.
    """
    text = str(raw).strip()
    letters = ""
    for char in text:
        if char.isalpha():
            letters += char
        else:
            break
    if len(letters) >= 2:
        candidate = geometry.normalize_symbol(letters[:2])
        single = geometry.normalize_symbol(letters[:1])
        if geometry.is_valid_element(candidate) and (candidate in known or single not in known):
            return candidate
    if letters:
        candidate = geometry.normalize_symbol(letters[:1])
        if candidate == "D" or geometry.is_valid_element(candidate):
            return candidate
    return "X"


def _operations_from_loop(loops, keys) -> list[tuple[np.ndarray, np.ndarray]]:
    """The operations of the first loop that lists any under one of *keys*."""
    for headers, rows in loops:
        key = next((name for name in headers if name in keys), None)
        if key is None:
            continue
        operations = []
        for row in rows:
            text = str(row[key]).strip()
            if text in ("?", ".", ""):  # an unfilled template row
                continue
            parts = text.split(",")
            if key not in _SYMOP_KEYS and len(parts) == 4:
                parts = parts[:3]  # the fourth is time reversal; it moves no atom
            try:
                rotation, translation = symmetry.parse_symmetry_operation(",".join(parts))
                if (
                    np.abs(rotation - np.round(rotation)).max() > 1e-6
                    or abs(abs(np.linalg.det(rotation)) - 1.0) > 1e-6
                ):
                    raise ValueError("not a symmetry operation of a lattice")
            except (ValueError, ZeroDivisionError) as exc:
                raise ValueError(
                    f"The symmetry operation {text!r} cannot be read. Without it atoms of "
                    "the crystal would be missing; correct it in the file."
                ) from exc
            operations.append((rotation, translation))
        if operations:
            return operations
    return []


def _operations(loops) -> list[tuple[np.ndarray, np.ndarray]]:
    """Every symmetry operation the file lists, centring translations included."""
    magnetic = _operations_from_loop(loops, _MAGNETIC_OPERATION_KEYS)
    centrings = _operations_from_loop(loops, _MAGNETIC_CENTERING_KEYS)
    if not magnetic and not centrings:
        return _operations_from_loop(loops, _SYMOP_KEYS)
    identity = [(np.eye(3), np.zeros(3))]
    return [
        (turn @ rotation, turn @ translation + shift)
        for turn, shift in centrings or identity
        for rotation, translation in magnetic or identity
    ]


def _tag(tags, keys) -> str:
    """The first of *keys* the file fills in, or an empty string."""
    values = (str(tags[key]).strip() for key in keys if key in tags)
    return next((value for value in values if value not in ("", "?", ".")), "")


def _named_setting(tags, declared: Optional[int], lengths, angles):
    """The Hall number the file's symbols and group number stand for, or None."""
    named = [symmetry.settings_for_hall_symbol(_tag(tags, _HALL_KEYS))]
    named += [symmetry.settings_for_symbol(_tag(tags, (key,))) for key in _SYMBOL_KEYS]
    if declared is not None:
        # The number decides the group and a symbol only the setting.
        of_group = symmetry.settings_for_number(declared)
        named = [[hall for hall in halls if hall in of_group] for halls in named] + [of_group]
    halls = next((halls for halls in named if halls), [])
    fitting = [hall for hall in halls if symmetry.fits_cell(hall, lengths, angles)]
    return next(iter(fitting or halls), None)


def _space_group(tags, loops, lengths, angles):
    """(number, Hall number or None, operations to apply here, note).

    The operations are None unless they belong to no known setting; then the
    number is 1.
    """
    declared = None
    try:
        declared = int(_number(_tag(tags, _NUMBER_KEYS)))
    except ValueError:
        pass
    if declared is not None and not 1 <= declared <= 230:  # 0 stands for "not known"
        declared = None
    symbol = _tag(tags, _SYMBOL_KEYS) or _tag(tags, _HALL_KEYS)
    group = symbol or (f"No. {declared}" if declared else "")

    operations = _operations(loops)
    if operations:
        rotations = np.array([rotation for rotation, _ in operations])
        translations = np.array([translation for _, translation in operations])
        if (np.abs(rotations - np.eye(3)) < 1e-6).all() and (
            np.abs(translations - np.round(translations)) < 1e-6
        ).all():
            note = ""
            if (declared or 1) != 1:
                note = (
                    f"The file names the space group {group} but lists only the operation x, y, z; "
                    "its atoms were loaded as they are, in P 1."
                )
            return 1, None, None, note
        hall = symmetry.setting_for_operations(rotations, translations)
        if hall is not None:
            number = symmetry.number_of_setting(hall)
            note = ""
            if declared not in (None, number):
                note = (
                    f"The symmetry operations in the file belong to space group No. {number}, "
                    f"not to No. {declared} as it says; the operations were used."
                )
            return number, symmetry.hall_setting(number, hall), None, note
        # The identity goes first; the atoms in the file exist, listed or not.
        rotations = np.concatenate([np.eye(3)[None], rotations])
        translations = np.concatenate([np.zeros((1, 3)), translations])
        reason = "are not a known setting of a space group"
        if not symmetry.SPGLIB_AVAILABLE:
            reason = "cannot be kept without spglib"
        return 1, None, (rotations, translations), (
            f"The symmetry operations in the file{f' ({group})' if group else ''} {reason}; "
            "the full cell was loaded in P 1."
        )

    hall = _named_setting(tags, declared, lengths, angles)
    if hall is not None:
        number = symmetry.number_of_setting(hall)
        if number == 1:
            return 1, None, None, ""
        hall = symmetry.hall_setting(number, hall)
        used = symmetry.info_for(number, hall).full_symbol
        return number, hall, None, (
            f"The file lists no symmetry operations; those of {used} (No. {number}) were used."
        )
    if declared is not None:  # no spglib: the caller says what is missing
        return declared, None, None, ""
    note = ""
    if group and re.sub(r"[\s_]", "", group).upper() != "P1":
        note = (
            f"The space group {group} is not known and the file lists no symmetry operations; "
            "only the atoms in the file were loaded, in P 1."
        )
    return 1, None, None, note


def _site_data(row, element: str) -> dict:
    """What the row says about the atom besides element and place (EditorModel.atom_data)."""
    data: dict = {"isotope": 2} if element == "D" else {}
    try:
        occupancy = _number(row.get("_atom_site.occupancy", "1"))
        if abs(occupancy - 1.0) > 1e-6:
            data["occupancy"] = occupancy
    except ValueError:  # "?" and "." stand for full occupancy
        pass
    for key in ("disorder_assembly", "disorder_group"):
        value = str(row.get(f"_atom_site.{key}", ".")).strip()
        if value not in ("", ".", "?"):
            data[key] = value
    return data


def _names(labels, limit: int = 6) -> str:
    shown = ", ".join(labels[:limit])
    return f"{shown}, ..." if len(labels) > limit else shown


def _site_notes(left_out, incomplete: bool, partial) -> list[str]:
    notes = []
    if left_out:
        notes.append(f"{len(left_out)} atom site(s) without readable coordinates were left out: {_names(left_out)}.")
    if incomplete:
        notes.append("The atom list ends in an incomplete line, which was left out; the file may be cut off.")
    if partial:
        notes.append(
            f"{len(partial)} site(s) are partly occupied or disordered ({_names(partial)}). All of them were "
            "loaded, also those that exclude each other; delete the ones you do not want before a calculation. "
            "Only Save CIF writes the occupancies."
        )
    return notes


def read_cif(text: str, index: int = -1) -> dict:
    """The structure *index* (see :func:`structure_names`; default the last) of a CIF."""
    tags, loops, name = _parse(text, index)
    try:
        lengths = tuple(_number(tags[f"_cell_length_{axis}"]) for axis in "abc")
        angles = tuple(_number(tags[f"_cell_angle_{name_}"]) for name_ in ("alpha", "beta", "gamma"))
    except KeyError as exc:
        raise ValueError(f"CIF is missing required tag {exc}.") from exc
    cell = geometry.cellpar_to_cell(lengths, angles)

    atom_rows: list[dict[str, str]] = []
    for headers, rows in loops:
        if _has_sites(headers):
            atom_rows = rows
    if not atom_rows:
        raise ValueError("CIF does not contain readable atom positions.")

    elements: list[str] = []
    frac: list[np.ndarray] = []
    atom_data: list[dict] = []
    left_out: list[str] = []
    partial: list[str] = []
    incomplete = False
    known = _formula_elements(tags)
    for row in atom_rows:
        if _INCOMPLETE in row:
            incomplete = True
            continue
        label = row.get("_atom_site.label") or row.get("_atom_site.id") or ""
        symbol = row.get("_atom_site.type_symbol", "")
        if symbol in ("", "?", "."):
            element = _element_from_label(label, known)
        else:
            element = _element_from_label(symbol)
        try:
            if all(key in row for key in _FRACT_KEYS):
                site = np.array([_number(row[key]) for key in _FRACT_KEYS])
            elif all(key in row for key in _CART_KEYS):
                cart = np.array([_number(row[key]) for key in _CART_KEYS])
                site = geometry.cartesian_to_fractional(cart, cell)
            else:
                raise ValueError("no coordinates")
            if not np.isfinite(site).all():
                raise ValueError("not a position")
        except ValueError:
            left_out.append(label or symbol)
            continue
        data = _site_data(row, element)
        if "occupancy" in data or "disorder_group" in data:
            partial.append(label or symbol)
        elements.append("H" if element == "D" else element)
        atom_data.append(data)
        frac.append(site)
    if not frac:
        raise ValueError("CIF does not contain readable atom positions.")

    number, hall, operations, note = _space_group(tags, loops, lengths, angles)
    positions = np.array(frac, dtype=float)
    if operations is not None:
        full = symmetry.expand(positions, elements, operations, cell=cell)
        positions, elements = full.frac, full.elements
        atom_data = [dict(atom_data[source]) for source in full.source]

    note = " ".join([note] * bool(note) + _site_notes(left_out, incomplete, partial))
    return {
        "elements": elements,
        "frac": positions,
        "lengths": lengths,
        "angles": angles,
        "space_group": number,
        "hall_number": hall,
        "note": note,
        "name": name or "structure",
        "atom_data": atom_data,
    }


def write_cif(model, name: Optional[str] = None) -> str:
    info = symmetry.info_for(model.space_group, model.hall_number)
    lengths, angles = model.cell_parameters()
    lines = [
        f"data_{(name or model.name or 'structure').replace(' ', '_')}",
        f"_symmetry_space_group_name_H-M   '{info.full_symbol}'",
        f"_symmetry_Int_Tables_number      {info.number}",
        f"_cell_length_a    {lengths[0]:.8f}",
        f"_cell_length_b    {lengths[1]:.8f}",
        f"_cell_length_c    {lengths[2]:.8f}",
        f"_cell_angle_alpha {angles[0]:.6f}",
        f"_cell_angle_beta  {angles[1]:.6f}",
        f"_cell_angle_gamma {angles[2]:.6f}",
        "loop_",
        "_symmetry_equiv_pos_as_xyz",
    ]
    lines += [f"  '{op}'" for op in symmetry.operations_as_xyz(model.space_group, model.hall_number)]
    lines += [
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "_atom_site_occupancy",
    ]
    disorder = any("disorder_group" in data for data in model.atom_data)
    if disorder:
        lines += ["_atom_site_disorder_assembly", "_atom_site_disorder_group"]
    counters: dict[str, int] = {}
    # The atoms of the asymmetric unit as generated: a rounded special position
    # is written exactly, so that other programs do not multiply it.
    display = model.generated()
    wrapped = geometry.wrap_fractional(display.frac[display.op_index == 0])
    for element, site, data in zip(model.elements, wrapped, model.atom_data):
        counters[element] = counters.get(element, 0) + 1
        lines.append(
            f"  {element}{counters[element]:<5} {element:<3} "
            f"{site[0]:.8f} {site[1]:.8f} {site[2]:.8f} {data.get('occupancy', 1.0):.4f}"
            + (f" {data.get('disorder_assembly', '.')} {data.get('disorder_group', '.')}" if disorder else "")
        )
    return "\n".join(lines) + "\n"
