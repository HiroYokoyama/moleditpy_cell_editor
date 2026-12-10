# Changelog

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
