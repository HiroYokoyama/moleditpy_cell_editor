# Cell Editor

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25158997.svg)](https://doi.org/10.5281/zenodo.25158997)

A MoleditPy plugin for editing the current molecule as a crystal: unit-cell
parameters, space-group symmetry, and direct manipulation of atoms, plus
the builders a calculation needs: crystal prototypes, symmetry finding,
primitive and Niggli cells, supercell matrices, surface slabs and vacuum, and
export to VASP, Quantum ESPRESSO and extended XYZ.
Version 0.5.7.

![SrTiO3 perovskite shown as a 2 x 2 x 2 supercell: cell parameters, space group Pm-3m, formula, Z and density](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_cell_editor/main/img/main.png)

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

## Building a cell

The **Build** tab turns a prototype or the current structure into a new cell.
Every step is one undoable change, and the result goes to MoleditPy at once.

![A Pt(111) slab, 4 layers with 12 A of vacuum, enlarged 3 x 3 with the supercell matrix](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_cell_editor/main/img/build.png)

- **Crystal prototypes**: simple cubic, fcc, bcc, hcp, diamond, rocksalt,
  zincblende, CsCl, fluorite, wurtzite, perovskite, rutile, graphene and
  h-BN. Choose the elements, a, c and the free coordinate u; the defaults are
  experimental lattice constants. Each prototype is built as its asymmetric
  unit in its space group, so it can be edited with the symmetry on.
- **Find Symmetry**: finds the space group of the full cell with spglib (a
  tolerance in A), and keeps only the asymmetric unit in the standard
  conventional cell. This works for a P 1 cell from a file or one you edited.
- **Primitive Cell** and **Niggli Reduce**: the smallest cell, or the same
  cell with the shortest, most nearly orthogonal vectors. Both are in P 1.
- **Supercell matrix**: any integer 3 x 3 transformation of the cell vectors,
  with the determinant shown, and presets for sqrt2 x sqrt2 and sqrt3 x sqrt3.
  This covers non-diagonal supercells, which the na x nb x nc supercell
  cannot.
- **Surface slab**: (hkl) indices of the current cell, a number of layers and
  a vacuum gap. c is made normal to the surface and the slab is centred. The
  slab is cut from the primitive cell, so its surface cell is the smallest one
  (the construction of Sun and Ceder, Surf. Sci. 617, 53 (2013)). Enlarge the
  surface with the supercell matrix.
- **Vacuum**: set the gap between the atoms and their images along a, b or c,
  measured normal to the other two vectors, for slabs, 2D layers and isolated
  molecules.
- **Cell information**: the Main tab shows the formula, Z, the volume and the
  density next to the atom counts.
- **File formats**: load CIF, VASP POSCAR/CONTCAR (direct or Cartesian
  coordinates, selective dynamics, negative scale as volume) and extended
  XYZ. Export the full cell as POSCAR, as Quantum ESPRESSO cards
  (`CELL_PARAMETERS`, `ATOMIC_SPECIES` with placeholder pseudopotential names,
  `ATOMIC_POSITIONS crystal`) or as extended XYZ for ASE and OVITO.

## Editing atoms

![The atom table in fractional coordinates, with the selected atom highlighted in orange](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_cell_editor/main/img/edit.png)

The **Edit** tab lists the asymmetric unit in a table. Switch between
fractional (a, b, c) and Cartesian (A) coordinates, edit the element or any
coordinate, and apply one row or all rows. You can also add and remove atoms
and set or detect bonds.

**Replace Element** swaps every atom of one element for another, for example
Pt for Au or Na for K. Positions, bonds and the space group are kept, and
symmetry equivalents follow. The whole replacement is one undo step.

Selecting a row highlights that atom in the 3D view in orange. Its symmetry
equivalents in the full cell are highlighted in yellow. Clicking an atom in the
3D view selects its row.

## Panel layout

The panel has five tabs:

| Tab | What it holds |
|---|---|
| **Main** | File (New, Load, Save CIF, Export, Undo/Redo, Apply to MoleditPy), the cell parameters with the formula, Z, volume and density, and the space group with its operations |
| **Build** | Prototypes, symmetry finding and reduction, the supercell matrix, slabs and vacuum |
| **Edit** | The atom table, element replacement and the bond editor |
| **Structure** | Shift, rotate, fit, wrap, complete and delete; the supercell display; and moving one molecule or all atoms |
| **View** | Atom numbers (off by default), bonds, the camera along a, b, c or a\*, b\*, c\*, and symmetry elements |

![The View tab with bonds hidden](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_cell_editor/main/img/view.png)

**Bonds** in the View tab hides the bonds in the 3D view. This is for display
only; the editor keeps the bonds. Apply to MoleditPy and closing the panel hand
MoleditPy the bonded structure.

## Features

- **Cell editing** — set a/b/c and alpha/beta/gamma directly; changing the
  cell moves the atoms with it if "Move atoms with the cell" is ticked, which
  is the default in every space group but P 1. Otherwise the atoms stay where
  they stand in Cartesian space. Auto-fit shrinks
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
- **CIF I/O** — load CIF files (cell, sites in fractional or Cartesian form)
  and save CIF with the space group, its operation loop and the
  asymmetric-unit sites. The file's own symmetry operations are used, so a
  structure in another setting (P 21/n, origin choice 1, rhombohedral axes)
  keeps it; the setting is named above the list of operations. A file without
  operations is read by its Hall symbol, name or number, and the panel says
  which group was used. If the operations belong to no known setting, the full
  cell is loaded in P 1, with a note.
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
Angstrom, zero origin, periodic directions) — the convention shared with the
other MoleditPy cell tools, so e.g. the Large System Viewer draws the cell.
If the molecule is changed in MoleditPy itself (optimized, edited, replaced, or
its undo used), the editor loads it when the panel is shown again or the pointer
comes back to it, and before its next change. The panel says so, and its Undo
brings back the editor's structure. An asymmetric unit cannot be kept then: the
full cell comes back in P 1, unless it is an earlier structure of the editor.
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
  does that explicitly), so what you see is where atoms actually are. The
  symmetry copies of a molecule are moved as a whole, so that its centre lies in
  the cell. Exported files hold wrapped positions.
- Two symmetry images of one atom closer than 0.05 Å are one atom on a special
  position, so 0.3333 is read as 1/3. Different atoms of the asymmetric unit are
  never merged.
- **Project files.** MoleditPy saves the molecule without its RDKit
  properties, so the Cell Editor stores its own state in the project
  (`.pmeprj`): the asymmetric unit, the space group, the cell and the bonds.
  When the project is opened again, the state is matched against the restored
  molecule:
  - same atoms at the same positions: the `moleditpy_cell` record is put back
    at once, for every cell-aware tool, and the editor reopens with its space
    group;
  - same elements, but atoms moved in MoleditPy after the editor was closed:
    only the cell comes back, in P 1;
  - a different molecule: the state is dropped.

  File > New forgets the state. The host's own undo/redo still does not keep
  the `moleditpy_cell` property.

## License

GPL-3.0-or-later. See `LICENSE`.
