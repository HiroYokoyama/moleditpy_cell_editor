"""The Build tab: prototypes, symmetry finding, cell reduction, supercells, slabs, vacuum.

Each button turns the current structure (or a prototype) into a new
:class:`cell_editor.builder.Structure` and hands it to the panel, which
loads it as one undoable step.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from . import builder


def _double(value, low, high, step, decimals=3, suffix=""):
    box = QDoubleSpinBox()
    box.setDecimals(decimals)
    box.setRange(low, high)
    box.setSingleStep(step)
    box.setValue(value)
    if suffix:
        box.setSuffix(suffix)
    return box


def _int(value, low, high):
    box = QSpinBox()
    box.setRange(low, high)
    box.setValue(value)
    return box


def _heading(text):
    label = QLabel(f"=== {text} ===")
    return label


def _note(text):
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet("color: gray;")
    return label


class BuildTab(QScrollArea):
    """Scrollable tab content; *panel* is the :class:`CellEditorPanel`."""

    def __init__(self, panel, parent=None):
        super().__init__(parent)
        self.panel = panel
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.Shape.NoFrame)
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setAlignment(Qt.AlignmentFlag.AlignTop)
        lay.setSpacing(6)
        self._build_prototype(lay)
        lay.addSpacing(10)
        self._build_symmetry(lay)
        lay.addSpacing(10)
        self._build_matrix(lay)
        lay.addSpacing(10)
        self._build_slab(lay)
        lay.addSpacing(10)
        self._build_vacuum(lay)
        self.setWidget(body)
        self._on_prototype_changed()

    # -- prototype -----------------------------------------------------------

    def _build_prototype(self, lay):
        lay.addWidget(_heading("Crystal Prototype"))
        self.proto_combo = QComboBox()
        for proto in builder.PROTOTYPES:
            self.proto_combo.addItem(proto.name)
        self.proto_combo.currentIndexChanged.connect(self._on_prototype_changed)
        lay.addWidget(self.proto_combo)
        grid = QGridLayout()
        self.element_edits = []
        for i, slot in enumerate("ABC"):
            edit = QLineEdit()
            edit.setMaximumWidth(60)
            grid.addWidget(QLabel(f"{slot}:"), 0, i * 2)
            grid.addWidget(edit, 0, i * 2 + 1)
            self.element_edits.append(edit)
        self.proto_a = _double(3.6, 0.5, 100.0, 0.01, 4, " Å")
        self.proto_c = _double(5.0, 0.5, 200.0, 0.01, 4, " Å")
        self.proto_u = _double(0.3, 0.0, 1.0, 0.001, 4)
        grid.addWidget(QLabel("a:"), 1, 0)
        grid.addWidget(self.proto_a, 1, 1, 1, 2)
        self.proto_c_label = QLabel("c:")
        grid.addWidget(self.proto_c_label, 1, 3)
        grid.addWidget(self.proto_c, 1, 4, 1, 2)
        grid.addWidget(QLabel("u:"), 2, 0)
        grid.addWidget(self.proto_u, 2, 1, 1, 2)
        lay.addLayout(grid)
        self.proto_note = _note("")
        lay.addWidget(self.proto_note)
        self.build_proto_button = QPushButton("Build Prototype")
        self.build_proto_button.clicked.connect(self.build_prototype)
        lay.addWidget(self.build_proto_button)

    def _on_prototype_changed(self, _index=None):
        proto = builder.PROTOTYPES[self.proto_combo.currentIndex()]
        for i, edit in enumerate(self.element_edits):
            used = i < len(proto.elements)
            edit.setEnabled(used)
            edit.clear()
            edit.setPlaceholderText(proto.elements[i] if used else "")
        self.proto_a.setValue(proto.a)
        has_c = proto.layer or proto.c_over_a is not None
        self.proto_c.setEnabled(has_c)
        self.proto_c_label.setText("spacing:" if proto.layer else "c:")
        if proto.layer:
            self.proto_c.setValue(15.0)
        elif proto.c_over_a is not None:
            self.proto_c.setValue(round(proto.a * proto.c_over_a, 4))
        self.proto_u.setEnabled(proto.u is not None)
        if proto.u is not None:
            self.proto_u.setValue(proto.u)
        text = f"Space group {proto.space_group}, {proto.atoms} atoms in the cell."
        if proto.layer:
            text += " A 2D layer; the spacing is the c axis (layer plus vacuum)."
        self.proto_note.setText(
            text + " Default lattice constants are experimental values."
        )

    def build_prototype(self):
        proto = builder.PROTOTYPES[self.proto_combo.currentIndex()]
        elements = [edit.text().strip() for edit in self.element_edits]
        c = self.proto_c.value() if self.proto_c.isEnabled() else None
        u = self.proto_u.value() if self.proto_u.isEnabled() else None
        self._run(
            lambda: builder.build_prototype(
                proto.name, elements, self.proto_a.value(), c, u
            ),
            "Built",
        )

    # -- symmetry ------------------------------------------------------------

    def _build_symmetry(self, lay):
        lay.addWidget(_heading("Symmetry and Reduction"))
        row = QHBoxLayout()
        row.addWidget(QLabel("Tolerance:"))
        self.symprec = _double(0.001, 0.00001, 0.5, 0.001, 5, " Å")
        row.addWidget(self.symprec)
        lay.addLayout(row)
        grid = QGridLayout()
        self.find_symmetry_button = QPushButton("Find Symmetry")
        self.find_symmetry_button.setToolTip(
            "Find the space group of the full cell and keep only its asymmetric unit,\n"
            "in the standard conventional cell (positions idealized to the group)."
        )
        self.find_symmetry_button.clicked.connect(self.find_symmetry)
        self.primitive_button = QPushButton("Primitive Cell")
        self.primitive_button.setToolTip(
            "The smallest cell of the full structure, in P 1."
        )
        self.primitive_button.clicked.connect(self.primitive_cell)
        self.niggli_button = QPushButton("Niggli Reduce")
        self.niggli_button.setToolTip(
            "The Niggli-reduced cell: the same atoms, the shortest and\n"
            "most nearly orthogonal cell vectors, in P 1."
        )
        self.niggli_button.clicked.connect(self.niggli_cell)
        grid.addWidget(self.find_symmetry_button, 0, 0, 1, 2)
        grid.addWidget(self.primitive_button, 1, 0)
        grid.addWidget(self.niggli_button, 1, 1)
        lay.addLayout(grid)

    def _full(self):
        model = self.panel.model
        if model is None or len(model) == 0:
            raise ValueError("No atoms in the cell.")
        frac, elements = model.full_cell()
        return model.cell, frac, elements

    def find_symmetry(self):
        tol = self.symprec.value()
        self._run(lambda: builder.find_symmetry(*self._full(), symprec=tol), "Found")

    def primitive_cell(self):
        tol = self.symprec.value()
        self._run(
            lambda: builder.primitive_cell(*self._full(), symprec=tol), "Reduced to the"
        )

    def niggli_cell(self):
        self._run(lambda: builder.niggli_cell(*self._full()), "Reduced to the")

    # -- supercell matrix ----------------------------------------------------

    def _build_matrix(self, lay):
        lay.addWidget(_heading("Supercell Matrix"))
        grid = QGridLayout()
        self.matrix_spins = []
        for i, axis in enumerate(("a'", "b'", "c'")):
            grid.addWidget(QLabel(f"{axis} ="), i, 0)
            row = []
            for j, base in enumerate(("a", "b", "c")):
                spin = _int(1 if i == j else 0, -20, 20)
                spin.valueChanged.connect(self._update_det)
                grid.addWidget(spin, i, 1 + j * 2)
                grid.addWidget(QLabel(base), i, 2 + j * 2)
                row.append(spin)
            self.matrix_spins.append(row)
        lay.addLayout(grid)
        presets = QHBoxLayout()
        for label, matrix in (
            ("Identity", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
            ("√2×√2", [[1, -1, 0], [1, 1, 0], [0, 0, 1]]),
            ("√3×√3 (hex)", [[2, 1, 0], [-1, 1, 0], [0, 0, 1]]),
        ):
            button = QPushButton(label)
            button.clicked.connect(lambda _c=False, m=matrix: self.set_matrix(m))
            presets.addWidget(button)
        lay.addLayout(presets)
        self.det_label = _note("")
        lay.addWidget(self.det_label)
        self.apply_matrix_button = QPushButton("Apply Supercell Matrix")
        self.apply_matrix_button.clicked.connect(self.apply_matrix)
        lay.addWidget(self.apply_matrix_button)
        self._update_det()

    def matrix(self):
        return [[spin.value() for spin in row] for row in self.matrix_spins]

    def set_matrix(self, matrix):
        for row, values in zip(self.matrix_spins, matrix):
            for spin, value in zip(row, values):
                spin.setValue(int(value))

    def _update_det(self, _value=None):
        det = int(round(np.linalg.det(np.array(self.matrix(), dtype=float))))
        if det == 0:
            self.det_label.setText("Determinant 0: the vectors are not independent.")
        else:
            self.det_label.setText(
                f"Determinant {det}: {abs(det)} times the atoms. Rows give the new vectors "
                "in terms of a, b, c."
            )
        self.apply_matrix_button.setEnabled(det != 0)

    def apply_matrix(self):
        matrix = self.matrix()
        self._run(lambda: builder.matrix_supercell(*self._full(), matrix), "Built the")

    # -- slab ------------------------------------------------------------------

    def _build_slab(self, lay):
        lay.addWidget(_heading("Surface Slab"))
        grid = QGridLayout()
        self.miller = []
        for i, name in enumerate("hkl"):
            spin = _int(1 if name == "l" else 0, -9, 9)
            grid.addWidget(QLabel(f"{name}:"), 0, i * 2)
            grid.addWidget(spin, 0, i * 2 + 1)
            self.miller.append(spin)
        self.slab_layers = _int(3, 1, 30)
        self.slab_vacuum = _double(15.0, 0.0, 200.0, 1.0, 2, " Å")
        grid.addWidget(QLabel("Layers:"), 1, 0)
        grid.addWidget(self.slab_layers, 1, 1)
        grid.addWidget(QLabel("Vacuum:"), 1, 2)
        grid.addWidget(self.slab_vacuum, 1, 3, 1, 3)
        lay.addLayout(grid)
        lay.addWidget(
            _note(
                "Miller indices refer to the current cell (the conventional cell after "
                "Build Prototype or Find Symmetry). The slab is cut from the primitive "
                "cell for the smallest surface cell; layers count repeats of that plane, "
                "c is normal to the surface and the slab is centred. Enlarge the surface "
                "afterwards with the supercell matrix, and shift the atoms first to choose "
                "the termination."
            )
        )
        self.slab_button = QPushButton("Build Slab")
        self.slab_button.clicked.connect(self.build_slab)
        lay.addWidget(self.slab_button)

    def build_slab(self):
        hkl = tuple(spin.value() for spin in self.miller)
        layers, vacuum = self.slab_layers.value(), self.slab_vacuum.value()
        self._run(lambda: builder.slab(*self._full(), hkl, layers, vacuum), "Built the")

    # -- vacuum ----------------------------------------------------------------

    def _build_vacuum(self, lay):
        lay.addWidget(_heading("Vacuum"))
        row = QHBoxLayout()
        self.vacuum_axis = QComboBox()
        self.vacuum_axis.addItems(["a", "b", "c"])
        self.vacuum_axis.setCurrentIndex(2)
        self.vacuum_gap = _double(15.0, 0.0, 200.0, 1.0, 2, " Å")
        self.vacuum_centre = QCheckBox("Centre")
        self.vacuum_centre.setChecked(True)
        row.addWidget(QLabel("Axis:"))
        row.addWidget(self.vacuum_axis)
        row.addWidget(QLabel("Gap:"))
        row.addWidget(self.vacuum_gap)
        row.addWidget(self.vacuum_centre)
        lay.addLayout(row)
        lay.addWidget(
            _note(
                "Sets the cell along one axis so that this gap separates the atoms from "
                "their periodic images, measured normal to the other two vectors. For "
                "slabs, 2D layers and isolated molecules."
            )
        )
        self.vacuum_button = QPushButton("Set Vacuum")
        self.vacuum_button.clicked.connect(self.set_vacuum)
        lay.addWidget(self.vacuum_button)

    def set_vacuum(self):
        axis, gap = self.vacuum_axis.currentIndex(), self.vacuum_gap.value()
        centre = self.vacuum_centre.isChecked()
        self._run(lambda: builder.add_vacuum(*self._full(), axis, gap, centre), "Set")

    # -- common ----------------------------------------------------------------

    def _run(self, make, verb):
        self.panel.apply_structure_builder(make, verb)
