# Changelog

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
