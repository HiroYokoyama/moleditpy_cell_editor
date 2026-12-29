# Changelog

## 0.6.1 — 2026-12-29

### Fixed

- MoleditPy now knows when a structure has no bond orders, only single bonds from the
  distances: it no longer offers to optimize it with them, and its analysis takes the
  properties from the atoms.

## 0.6.0 — 2026-12-24

- "Move atoms with the cell" is on by default in every space group but P 1.
  Before, changing the cell of a crystal kept the Cartesian positions, so atoms
  left their special positions and the full cell held more atoms than it should
  (36 instead of 8 for NaCl). Untick it for the old behaviour; the choice is kept
  until the panel is closed. P 1 cells keep the Cartesian positions as before.

## 0.5.7 — 2026-12-23

### Wrong results

- **POSCAR files with a negative scale (a volume) and Cartesian positions, or
  with three scale factors, were read with wrong positions or a wrong cell.** The
  factor is applied to both now, as VASP does. Load these files again.
- **A supercell matrix with a negative determinant, and a left-handed cell in a
  POSCAR, an extended XYZ file or a `moleditpy_cell` record, gave the mirror
  image.** The cell vectors are reversed instead, and the message says so. Redo
  such cells of chiral crystals.
- **Set Vacuum tore a layer that crosses the cell boundary**, such as MoS2 with
  Mo at z = 0. The cell is cut at the largest empty gap now. Check slabs and
  layers made this way.
- **Charges, isotopes, radicals and aromatic bonds were lost when atoms, bonds or
  the cell changed**, for example after deleting a molecule or making a
  supercell, so an input generator could write charge 0 for an ion. They are kept
  now; the message says so when a builder cannot keep them (Find Symmetry,
  Primitive Cell, a slab of a centred cell). Check the charge in inputs made from
  such structures. Other conformers stay as long as the molecule only shifts.
- **Labels such as HO1 and CD1 were read as holmium and cadmium** in a CIF without
  type symbols. The chemical formula in the file decides now. D is read as
  hydrogen-2.
- **The extended XYZ reader ignored `Properties=`** and took columns 1 to 4,
  whatever they held.
- **Dragging a symmetry copy moved it in another direction than the pointer.**
- **Delete, Group and Fit dialogs kept old atom numbers** after an atom was removed,
  an undo or a new file, and then moved other atoms than those picked. They close
  now.
- The `origin` of a `moleditpy_cell` record was dropped without moving the atoms,
  and a record of a slab came back as periodic in all directions.

### Other fixes

- A CIF with partly occupied or disordered sites says so when it is loaded. All
  sites are still loaded, but Save CIF writes their occupancies and disorder
  groups instead of 1.0000, and Export says when it writes them as full atoms.
- Atom sites without readable coordinates and a cut last line are reported.
- A CIF with several structures asks which one to load.
- New option "Move atoms with the cell" (off): Apply keeps the fractional
  coordinates, as a lattice scan of a crystal needs. Without it atoms can leave
  their special positions; the panel now says when the number of atoms changed.
- A project saved while the bonds were hidden or a supercell was shown gets its
  real structure back when it is opened. Before, the copy for display was all that
  was left. (The file itself still holds the copy, because MoleditPy stores the
  molecule before it asks the plugin.)
- Large cells: bonds are searched among neighbours only, and a supercell of more
  than 10,000 atoms is not displayed.
- "Add VdW radius margin" works for the a, b and c axis too, and Fit to Axis turns
  a molecule that points exactly the other way.
- Rotate into Cell reports degrees, not radians.
- Changed cell parameters keep the orientation of a cell that does not have a
  along x.
- A CIF in P 1 shows its bonds when it is loaded.
- All symmetry elements in the cell are drawn: P -1 shows all its inversion
  centres, not only the one at the origin.
- Edits of the table, cell, group and bonds mark the project as modified, and a
  refused cell no longer leaves an empty undo step or clears Redo.

## 0.5.6 — 2026-12-23

- **Wrong results, 0.5.5 and earlier: a CIF in another setting than the standard
  one was expanded with the wrong symmetry operations.** The file's own
  operations were ignored when it had a space-group number, so a `P 21/n` file
  was built with the operations of `P 21/c`. The same went for `P 21/a`,
  `I 2/a`, `P b n m`, origin choice 1 and rhombohedral axes. Without a number,
  such a file opened with only its asymmetric unit, in P 1. The operations in
  the file are used now, and the setting is kept in the cell constraints, the
  saved CIF and the project. **Load these CIFs again, and redo the files
  exported or saved from them.**
- **Wrong results, 0.5.5 and earlier: atoms at 1/3, 2/3 written with four digits
  or fewer (0.3333, 0.6667) were tripled**, and sites like (x, 2x) could be
  doubled: Mg, ZnO, h-BN, MoS2 and graphite had too many atoms and too high a
  density. Images of one atom closer than 0.05 Å are one site now, put exactly
  on the special position. **Load these CIFs again, and redo the files exported
  from them.**
- **The editor no longer puts its old structure over a molecule that was
  optimized, edited or replaced in MoleditPy.** It loads the changed molecule
  instead, as one undo step. A charge set there on an unchanged structure is
  kept too.
- **Molecules are no longer cut at the cell boundary.** Atoms were always wrapped
  into the cell, so Complete Molecule had no visible effect, and just opening
  the panel could break a molecule with a heavy atom at one end. Complete
  Molecule also finds the pieces of a molecule loaded from a file. Exported
  files still hold wrapped positions.
- A CIF whose symmetry operations are of no known setting opens as the full cell
  in P 1, a file without operations says which group was used, and an unreadable
  operation is an error instead of being left out. With several structures in one
  file, the last one is loaded without the symmetry of the others.

## 0.5.5 — 2026-12-14

- Metadata release: normalised `CITATION.cff` (Hiromichi Yokoyama as the sole author) so Zenodo archives the release with the correct creator. No functional changes.

## 0.5.4 — 2026-12-14

- Added the Zenodo DOI badge to the README (concept DOI
  [10.5281/zenodo.25158997](https://doi.org/10.5281/zenodo.25158997), first
  archived from v0.5.3) so the shipped package README carries it. No
  functional changes.

## 0.5.3 — 2026-12-14

- Metadata release for Zenodo archiving: added `CITATION.cff` so releases
  are archived with a DOI and can be cited. No functional changes.

## 0.5.2 — 2026-12-13

- **Wrong results, 0.5.1 and earlier: trigonal/rhombohedral space groups (143–167) applied rhombohedral cell constraints (`a = b = c`, `α = β = γ`) while generating symmetry operations in hexagonal axes (`a = b`, `α = β = 90°`, `γ = 120°`).** For all 25 trigonal groups (`P 3` through `R -3 c`), the 3-fold rotation around `c` was not an isometry of the constrained cell, distorting generated structures (e.g. quartz `P 31 2 1`, corundum/calcite `R -3 c`). All groups 143–167 now enforce hexagonal cell constraints matching their symmetry operations, verified by `R^T G R = G` across all 230 space groups.

## 0.5.1 — 2026-12-11

- **The cell survives saving and reopening a project.** MoleditPy saves the
  molecule without its RDKit properties, so a reopened project lost the
  `moleditpy_cell` record and the space group. The editor now stores its
  state (asymmetric unit, space group, cell and bonds) in the project file
  through the plugin save hook. On load, the state is matched against the
  restored molecule:
  - With the same atoms at the same positions, the cell record is restored at
    once and the editor reopens with its space group.
  - If the atoms were moved in MoleditPy, only the cell comes back, in P 1.
  - For a different molecule, the state is dropped.
- File > New clears the editor's structure and the saved state.

## 0.5.0 — 2026-12-11

A cleaner panel, and element replacement.

- **Replace Element** in the Edit tab replaces every atom of one element with
  another, keeping positions, bonds and the space group. It is one undo step.
  Individual atoms can still be changed in the table.

- Each tab is organised into titled sections, with buttons in two columns.
  The Main tab now holds only File, Cell and Space Group. The structure
  operations and the supercell display moved to the Structure tab, alongside
  moving one molecule and translating or rotating all atoms.
- All tabs scroll and fit the docked panel's width. The atom table takes the
  spare height.
- Selecting a row in the atom table highlights that atom in orange and its
  symmetry equivalents in yellow. The highlight is larger and more opaque than
  before, so it is no longer hidden inside the atom.
- Atom numbers are off by default. Atom numbers and bonds are checkboxes in
  the View tab. Hiding bonds is for display only; Apply to MoleditPy and
  closing the panel hand MoleditPy the bonded structure.
- Clearer labels: Fractional/Cartesian, Cell axes/Cartesian/Two atoms, and
  units on the cell spin boxes.
- A GitHub Pages site.

## 0.4.0 — 2026-12-11

Building cells for calculations.

- A **Build** tab:
  - Crystal prototypes: sc, fcc, bcc, hcp, diamond, rocksalt, zincblende,
    CsCl, fluorite, wurtzite, perovskite, rutile, graphene and h-BN. Each has
    its own elements, lattice constants and free coordinate, and is built as
    an asymmetric unit in its space group.
  - Find Symmetry with a tolerance: the space group and asymmetric unit of
    the full cell, standardized with spglib in the editor's setting.
  - Primitive Cell and Niggli Reduce.
  - A supercell matrix (any integer 3 x 3 transformation, determinant shown,
    sqrt2 and sqrt3 presets).
  - Surface slabs from Miller indices, cut from the primitive cell for the
    smallest surface cell, with c normal to the surface and the slab
    centred.
  - Vacuum along a, b or c, measured normal to the other two vectors.
- Load VASP POSCAR/CONTCAR and extended XYZ as well as CIF. Export the full
  cell as POSCAR, Quantum ESPRESSO cards (`CELL_PARAMETERS`,
  `ATOMIC_SPECIES`, `ATOMIC_POSITIONS crystal`) or extended XYZ.
- The Main tab shows the formula, Z, the volume and the density.
- The atom table no longer shows "-0.000000".
- README screenshots.
