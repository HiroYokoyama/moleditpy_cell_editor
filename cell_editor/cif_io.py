"""Compact CIF reader/writer.

The writer emits the cell, the space group (name and number), the symmetry
operation loop and the asymmetric-unit sites.  The reader treats the sites
in the file as an asymmetric unit: it reads the group from the number tag,
the name tag, or by matching the file's operation loop against the
database, and never expands symmetry itself.
"""

from __future__ import annotations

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
_FRACT_KEYS = ("_atom_site.fract_x", "_atom_site.fract_y", "_atom_site.fract_z")
_CART_KEYS = ("_atom_site.cartn_x", "_atom_site.cartn_y", "_atom_site.cartn_z")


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


def _parse(text: str):
    lines = _logical_lines(text)
    tags: dict[str, str] = {}
    loops: list[tuple[list[str], list[dict[str, str]]]] = []
    name = ""
    index = 0
    while index < len(lines):
        line = lines[index]
        lower = line.lower()
        if lower.startswith("data_"):
            name = line[5:].strip() or name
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
                values.extend(_tokens(current))
                index += 1
            rows = []
            if headers:
                width = len(headers)
                for start in range(0, len(values) - width + 1, width):
                    rows.append(dict(zip(headers, values[start : start + width])))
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
    return tags, loops, name


def _number(raw: str) -> float:
    text = str(raw).strip().strip("'\"")
    if "(" in text:
        text = text[: text.index("(")]
    return float(text)


def _element_from_label(raw: str) -> str:
    text = str(raw).strip()
    letters = ""
    for char in text:
        if char.isalpha():
            letters += char
        else:
            break
    if len(letters) >= 2:
        candidate = geometry.normalize_symbol(letters[:2])
        if geometry.is_valid_element(candidate):
            return candidate
    if letters:
        candidate = geometry.normalize_symbol(letters[:1])
        if geometry.is_valid_element(candidate):
            return candidate
    return "X"


def _group_from_operations(operations) -> Optional[int]:
    if len(operations) <= 1 or not symmetry.SPGLIB_AVAILABLE:
        return None

    def _key(ops):
        rotations, translations = ops
        return {
            (tuple(int(v) for v in r.flat), tuple(np.round(np.asarray(t) % 1.0, 5)))
            for r, t in zip(rotations, translations)
        }

    wanted = _key(operations)
    for info in symmetry.space_groups():
        if _key(symmetry.operations_for(info.number)) == wanted:
            return info.number
    return None


def read_cif(text: str) -> dict:
    tags, loops, name = _parse(text)
    try:
        lengths = tuple(_number(tags[f"_cell_length_{axis}"]) for axis in "abc")
        angles = tuple(_number(tags[f"_cell_angle_{name_}"]) for name_ in ("alpha", "beta", "gamma"))
    except KeyError as exc:
        raise ValueError(f"CIF is missing required tag {exc}.") from exc
    cell = geometry.cellpar_to_cell(lengths, angles)

    atom_rows: list[dict[str, str]] = []
    operations = []
    for headers, rows in loops:
        if any(key in headers for key in _SYMOP_KEYS):
            key = next(k for k in _SYMOP_KEYS if k in headers)
            for row in rows:
                try:
                    operations.append(symmetry.parse_symmetry_operation(row[key]))
                except ValueError:
                    continue
        if any(key in headers for key in _FRACT_KEYS + _CART_KEYS):
            atom_rows = rows
    if not atom_rows:
        raise ValueError("CIF does not contain readable atom positions.")

    elements: list[str] = []
    frac: list[np.ndarray] = []
    for row in atom_rows:
        label = row.get("_atom_site.label") or row.get("_atom_site.id") or ""
        symbol = row.get("_atom_site.type_symbol") or label
        elements.append(_element_from_label(symbol))
        try:
            if all(key in row for key in _FRACT_KEYS):
                site = np.array([_number(row[key]) for key in _FRACT_KEYS])
            elif all(key in row for key in _CART_KEYS):
                cart = np.array([_number(row[key]) for key in _CART_KEYS])
                site = geometry.cartesian_to_fractional(cart, cell)
            else:
                elements.pop()
                continue
        except ValueError:
            elements.pop()
            continue
        frac.append(site)
    if not frac:
        raise ValueError("CIF does not contain readable atom positions.")

    number: Optional[int] = None
    for key in _NUMBER_KEYS:
        if key in tags:
            try:
                number = int(_number(tags[key]))
            except ValueError:
                number = None
            break
    if number is None:
        for key in _SYMBOL_KEYS:
            if key in tags:
                number = symmetry.number_for_symbol(tags[key])
                if number is not None:
                    break
    if number is None and operations:
        rotations = np.array([op[0] for op in operations])
        translations = np.array([op[1] for op in operations])
        number = _group_from_operations((rotations, translations))
    if number is None:
        number = 1

    return {
        "elements": elements,
        "frac": np.array(frac, dtype=float),
        "lengths": lengths,
        "angles": angles,
        "space_group": number,
        "name": name or "structure",
    }


def write_cif(model, name: Optional[str] = None) -> str:
    info = symmetry.info_for(model.space_group)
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
    lines += [f"  '{op}'" for op in symmetry.operations_as_xyz(model.space_group)]
    lines += [
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "_atom_site_occupancy",
    ]
    counters: dict[str, int] = {}
    wrapped = geometry.wrap_fractional(model.frac_positions)
    for element, site in zip(model.elements, wrapped):
        counters[element] = counters.get(element, 0) + 1
        lines.append(
            f"  {element}{counters[element]:<5} {element:<3} "
            f"{site[0]:.8f} {site[1]:.8f} {site[2]:.8f} 1.0000"
        )
    return "\n".join(lines) + "\n"
