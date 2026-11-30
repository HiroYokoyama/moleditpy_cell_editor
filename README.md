# Cell Editor

A MoleditPy plugin for editing the current molecule as a crystal: unit-cell
parameters, space-group symmetry, and direct manipulation of atoms.
Version 0.2.0.

A MoleditPy plugin port of CelleditPy, Hiro Yokoyama's crystal cell editor.

## How it sits in MoleditPy

The editor is a panel docked on the **right side of the MoleditPy main
window** (open it from **3D Edit > Cell Editor...**; the menu action toggles
the panel). Opening the panel also minimizes the host's 2D editor so the
3D view gets the room; closing the panel leaves the 2D editor minimized
(bring it back with the host's own 2D panel toggle). It has no 3D view of
its own: all editing happens in the host's main 3D view. The generated
full cell is handed to the host as its current
molecule, so the host renders it with its usual styles; the panel only adds
overlay actors on the host plotter — the cell box with a/b/c labels,
symmetry elements, atom-index labels and selection highlights — and removes
them again when the panel is hidden. While the panel is hidden, the host
behaves exactly as before.

## Features

- **Cell editing** — set a/b/c and alpha/beta/gamma directly; changing the
  cell keeps the atoms where they stand in Cartesian space. Auto-fit shrinks
  or grows the cell to the smallest size containing the atoms (van der Waals
  aware, angles preserved).
- **Space groups** — all 230 groups from spglib's database. The editor holds
  the *asymmetric unit*; the full cell is generated from it. Cell spinboxes
  enforce the crystal-system constraints of the selected group (cubic
  a = b = c, hexagonal gamma = 120, and so on). The summary line shows
  "Asymmetric unit: N atoms -> full cell: M atoms".
- **Symmetry operations view** — every operation of the current group in
  standard xyz notation, with the identity marked. Selecting an operation
  highlights exactly the atoms it generates; selecting a generated atom (3D
  view or table) names the operation and asymmetric-unit atom behind it.
- **Symmetry elements in 3D** (View tab, off by default) — rotation and screw
  axes, mirror and glide planes, inversion centres and rotoinversion axes
  derived from the group's operations and drawn clipped to the cell as
  overlay actors, with sub-toggles for planes, axes and centres.
- **Direct dragging** — grab an atom in the main 3D view and move it in the
  camera plane. With a symmetry group set, dragging a generated atom moves
  its asymmetric-unit source and every equivalent follows live. A multi-atom
  selection moves rigidly. Release commits the drag as a single undo entry;
  Esc cancels it and restores the pre-drag positions.
- **Structure operations** — shift into cell (centre of mass to the cell
  centre), rotate into cell (angle search minimising overflow), fit molecule
  to an axis, wrap atoms into the cell, complete molecules split by the
  boundary (minimum-image unwrap), delete atoms by clicking.
- **Atom and bond editing** — a table editor for the asymmetric unit
  (fractional or Cartesian, apply row/all, add/remove atoms) and a bond
  editor with distance-based auto-detection.
- **Group operations** — click to select a whole connected molecule, then
  translate or rotate just that group (fractional/Cartesian translation;
  cell-axis, Cartesian or two-atom manual rotation axes).
- **Supercell display** — tile the cell na x nb x nc in the main view
  (display only; editing still acts on the unit cell). Hiding the panel
  while a supercell is shown puts the unit cell back. **Apply Supercell
  as New Cell** commits the tiled structure as the new working cell
  instead: the tiled atoms become the asymmetric unit of the supercell
  lattice in P 1, as a single undoable step (refused above 10,000
  atoms).
- **CIF I/O** — load CIF files (cell, sites in fractional or Cartesian form,
  space group by number, name, or symmetry-operation loop) and save CIF with
  the space group, its operation loop and the asymmetric-unit sites.
- **Undo/redo** — snapshot stack of 50 for every operation (the panel's own
  Undo/Redo buttons; the host's Ctrl+Z keeps driving the host's history).

## Usage

Install the plugin into MoleditPy's plugin folder (or use the Plugin
Installer), then open **3D Edit > Cell Editor...**. The editor starts from
the molecule currently open in MoleditPy:

- If the molecule carries a `moleditpy_cell` property, that cell is used.
- Otherwise a vacuum cell is fitted around the molecule and the molecule is
  centred in it.

While the panel is open, every change is pushed to the host immediately:
the host's current molecule is the generated full cell, with the cell
recorded in the `moleditpy_cell` property (compact JSON: lattice rows in
Angstrom, zero origin, full periodicity) — the convention shared with the
other MoleditPy cell tools, so e.g. the Large System Viewer draws the cell.
**Apply to MoleditPy** additionally records a host undo checkpoint and marks
the project modified, like an explicit commit of the current state.

### Dragging

- Press on an atom in the main 3D view to grab it; if it belongs to the
  current multi-atom selection, the whole selection moves, otherwise just
  that atom (with symmetry: its asymmetric-unit source, so all equivalents
  follow). Presses on empty space are left to the host, so camera control
  works as usual; while the panel is open, atom presses belong to the
  editor and take precedence over the host's own atom picking.
- The grabbed set moves in the plane parallel to the camera through the
  grab point. During the drag the host molecule's positions update in
  place (throttled like the host's own drag redraws, and release-only for
  very large cells) — no host undo checkpoints are created mid-drag.
- Release commits once (one plugin undo snapshot, one host undo
  checkpoint, project marked modified). Esc cancels and restores the
  pre-drag positions. A press released without moving is a click: it
  reports the atom's generating symmetry operation.
- While a picking dialog (Delete, Fit, Group) or the Edit tab is active,
  clicks pick atoms for that tool instead of starting a drag.
- The overlay actors are rebuilt after every redraw the editor triggers.
  A redraw caused by the host itself (for example switching the 3D style)
  clears the plotter, overlays included; they reappear at the editor's
  next refresh.

## Dependencies

- PySide6, numpy, RDKit, PyVista / pyvistaqt (as provided by MoleditPy)
- **spglib** — `pip install spglib`. Without it the editor still works but
  is limited to P 1.

## Notes and choices

- For space groups above P 1, bonds are kept for the asymmetric unit; the
  full-cell display bonds are detected by distance on the generated
  positions. Bonds crossing the cell boundary are not drawn.
- Displayed atom positions are not wrapped into the cell (the Wrap button
  does that explicitly), so what you see is where atoms actually are.
- The `moleditpy_cell` property, like the rest of the molecule, does not
  survive the host's undo/redo or a project reload.

## License

GPL-3.0-or-later. See `LICENSE`.
