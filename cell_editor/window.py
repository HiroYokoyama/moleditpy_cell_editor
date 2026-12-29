"""Control panel of the Cell Editor plugin.

The panel docks on the right side of the host's main window; all 3D work
happens on the host's main 3D view.  The generated full cell is handed
to the host as its current molecule and the plugin draws only overlay
actors on the host plotter (see :mod:`.render`).  Atoms are dragged on
the host view: an event filter on the host plotter widget forwards
presses on atoms to the panel while the panel is visible, and passes
everything else through to the host untouched.  A drag moves the
asymmetric-unit source atom (a whole multi-atom selection moves
rigidly), updating the host molecule's positions in place; the change
is committed as a single undo entry on release and cancelled with Esc.
"""

from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import QEvent, QObject, QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import builder, cif_io, elements3d, geometry, host, project_state, symmetry
from .build_tab import BuildTab
from .dialogs import DeleteDialog, FitDialog, GroupOperationDialog, GroupPickingDialog
from .model import DragSession, EditorModel
from .render import HostScene

_PICK_PIXEL_THRESHOLD = 24.0
_CLICK_PIXEL_THRESHOLD = 4.0
_SUPERCELL_ATOM_LIMIT = 10000


class _PlotterEventFilter(QObject):
    """Event filter on the host plotter widget forwarding input to the panel.

    Installed only while the panel is visible.  Events the panel handles
    (a press on an atom, the moves and release of a drag, Esc during a
    drag) are consumed, so the host's own interactor style never sees
    them; everything else passes through untouched, leaving the host's
    camera controls and click behaviour intact.  The host's own 3D
    picking dialogs hook the same widget with an event filter the same
    way.
    """

    def __init__(self, panel):
        super().__init__(panel)
        self._panel = panel

    def eventFilter(self, watched, event):
        try:
            event_type = event.type()
            if event_type in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick):
                if event.button() == Qt.MouseButton.LeftButton:
                    return bool(self._panel._press_event(event))
            elif event_type == QEvent.Type.MouseMove:
                return bool(self._panel._move_event(event))
            elif event_type == QEvent.Type.MouseButtonRelease:
                if event.button() == Qt.MouseButton.LeftButton:
                    return bool(self._panel._release_event(event))
            elif event_type == QEvent.Type.KeyPress:
                if event.key() == Qt.Key.Key_Escape:
                    return bool(self._panel._escape_event())
        except Exception:
            return False
        return False


class CellEditorPanel(QWidget):
    _EDIT_TAB_INDEX = 2

    def __init__(self, context=None, parent=None):
        super().__init__(parent)
        self.context = context
        self.model: EditorModel | None = None
        self._source_mol = None
        #: MoleditPy's molecule as the editor last handed it over (host.HostStructure).
        self._host_seen = None
        self._fit_dialog = self._delete_dialog = None
        self._group_pick_dialog = self._group_op_dialog = None
        self.picking_callback = None
        self.show_atom_indices = False
        self._selection_au: list[int] = []
        self._op_highlight: int | None = None
        self._current_display = None
        self._supercell_drawn = False
        self._drawn_elements: list | None = None
        self._edit_selected_idx: int | None = None
        self._drag_session: DragSession | None = None
        self._drag_plane_point: np.ndarray | None = None
        self._drag_plane_normal: np.ndarray | None = None
        self._drag_start: np.ndarray | None = None
        self._drag_press_xy: tuple[float, float] | None = None
        self._drag_atom: int | None = None
        self._drag_moved = False
        self._pending_pick = None
        self._active = False
        self._filter_target = None

        self.setWindowTitle("Cell Editor")
        self._build_ui()
        self.scene = HostScene(context)
        self._filter = _PlotterEventFilter(self)

        mol = None
        if context is not None:
            try:
                mol = context.current_molecule
            except Exception:
                mol = None
        if mol is not None:
            self.set_model(host.model_from_mol(mol), source_mol=mol)
        else:
            self.set_model(EditorModel(name="structure"))

    @property
    def plotter(self):
        return self.scene.plotter

    # ======================================================================
    # UI construction
    # ======================================================================

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.setSpacing(6)
        self.setMinimumWidth(300)

        self.control_tabs = QTabWidget()
        layout.addWidget(self.control_tabs)
        self.main_tab = self._new_tab("Main")
        self.build_tab = BuildTab(self)
        self.control_tabs.addTab(self.build_tab, "Build")
        self.edit_tab = self._new_tab("Edit")
        self.group_tab = self._new_tab("Structure")
        self.view_tab = self._new_tab("View")
        self._build_main_tab()
        self._build_edit_tab()
        self._build_structure_tab()
        self._build_view_tab()
        for tab in (self.main_tab, self.group_tab, self.view_tab):
            tab.layout_.addStretch(1)
        self.control_tabs.currentChanged.connect(self._on_tab_changed)

        self.info_label = QLabel("")
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)

    def _new_tab(self, title: str) -> QWidget:
        """A scrollable tab; widgets go into ``tab.layout_``."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.setSpacing(8)
        tab.layout_ = layout
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(tab)
        self.control_tabs.addTab(scroll, title)
        return tab

    @staticmethod
    def _section(lay, title: str) -> QVBoxLayout:
        """A titled box added to *lay*; returns its layout."""
        box = QGroupBox(title)
        inner = QVBoxLayout(box)
        inner.setSpacing(6)
        lay.addWidget(box)
        return inner

    @staticmethod
    def _button_grid(lay, buttons, columns: int = 2) -> None:
        grid = QGridLayout()
        grid.setSpacing(4)
        for index, button in enumerate(buttons):
            grid.addWidget(button, index // columns, index % columns)
        lay.addLayout(grid)

    @staticmethod
    def _button(text: str, slot, tip: str = "") -> QPushButton:
        button = QPushButton(text)
        button.clicked.connect(slot)
        if tip:
            button.setToolTip(tip)
        return button

    def _build_main_tab(self) -> None:
        lay = self.main_tab.layout_

        files = self._section(lay, "File")
        self.new_button = self._button("New", self.new_empty_structure, "Start an empty cell with the parameters below.")
        self.load_button = self._button("Load...", self.load_file, "Open a CIF, VASP POSCAR/CONTCAR or extended XYZ file.")
        self.save_button = self._button("Save CIF...", self.save_cif_file, "Save the cell with its space group and asymmetric unit.")
        self.export_button = self._button(
            "Export...",
            self.export_file,
            "Write the full cell (P 1) as a VASP POSCAR, Quantum ESPRESSO\n"
            "cards (CELL_PARAMETERS, ATOMIC_SPECIES, ATOMIC_POSITIONS) or extended XYZ.",
        )
        self.undo_button = self._button("Undo", self.undo)
        self.redo_button = self._button("Redo", self.redo)
        self._button_grid(
            files,
            [self.new_button, self.load_button, self.save_button, self.export_button, self.undo_button, self.redo_button],
        )
        self.apply_host_button = self._button(
            "Apply to MoleditPy",
            self.apply_to_host,
            "Commit the current cell to MoleditPy as an undo step.",
        )
        font = self.apply_host_button.font()
        font.setBold(True)
        self.apply_host_button.setFont(font)
        files.addWidget(self.apply_host_button)

        cell = self._section(lay, "Cell")
        grid = QGridLayout()
        self.param_inputs = {}
        params_info = {
            "a": (10.0, 0.1, 1000.0, 0.1, " Å"),
            "alpha": (90.0, 1.0, 179.0, 1.0, "°"),
            "b": (10.0, 0.1, 1000.0, 0.1, " Å"),
            "beta": (90.0, 1.0, 179.0, 1.0, "°"),
            "c": (10.0, 0.1, 1000.0, 0.1, " Å"),
            "gamma": (90.0, 1.0, 179.0, 1.0, "°"),
        }
        greek = {"alpha": "α", "beta": "β", "gamma": "γ"}
        for index, (name, (default, lo, hi, step, suffix)) in enumerate(params_info.items()):
            sb = QDoubleSpinBox()
            sb.setRange(lo, hi)
            sb.setSingleStep(step)
            sb.setDecimals(4 if suffix == " Å" else 3)
            sb.setSuffix(suffix)
            sb.setValue(default)
            row, col = divmod(index, 2)
            grid.addWidget(QLabel(f"{greek.get(name, name)}:"), row, col * 2)
            grid.addWidget(sb, row, col * 2 + 1)
            self.param_inputs[name] = sb
        cell.addLayout(grid)
        for name in ("a", "b", "c"):
            self.param_inputs[name].valueChanged.connect(lambda _v, n=name: self._on_length_changed(n))
        for name in ("alpha", "beta", "gamma"):
            self.param_inputs[name].valueChanged.connect(lambda _v, n=name: self._on_angle_changed(n))
        self.apply_cell_button = self._button(
            "Apply", self.apply_cell_parameters, "Set the cell; atoms keep their Cartesian positions unless they move with the cell."
        )
        self.optimize_button = self._button(
            "Auto-fit", self.optimize_cell_size, "Shrink or grow the cell to the smallest size containing the atoms."
        )
        self.keep_fractional_checkbox = QCheckBox("Move atoms with the cell")
        self.keep_fractional_checkbox.setToolTip(
            "Keep the fractional coordinates when Apply or a space group changes the cell,\n"
            "as for a lattice scan. Off: the atoms keep their Cartesian positions.\n"
            "On by default in every space group but P 1, where atoms would leave\n"
            "their special positions."
        )
        self._keep_fractional_chosen = False
        self.keep_fractional_checkbox.clicked.connect(self._on_keep_fractional_clicked)
        cell.addWidget(self.keep_fractional_checkbox)
        self._button_grid(cell, [self.apply_cell_button, self.optimize_button])
        self.summary_label = QLabel("")
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        cell.addWidget(self.summary_label)

        group = self._section(lay, "Space Group")
        self.group_combo = QComboBox()
        self.group_combo.setEditable(True)
        for info in symmetry.space_groups():
            self.group_combo.addItem(f"{info.number}: {info.symbol}", info.number)
        self.group_combo.setCurrentIndex(0)
        self.group_combo.activated.connect(self._on_group_activated)
        group.addWidget(self.group_combo)
        self.ops_header = QLabel("Symmetry operations: 1")
        group.addWidget(self.ops_header)
        self.ops_list = QListWidget()
        self.ops_list.setMaximumHeight(130)
        self.ops_list.setUniformItemSizes(True)
        self.ops_list.setStyleSheet("QListWidget::item { padding: 0px 2px; }")
        self.ops_list.currentRowChanged.connect(self._on_op_selected)
        group.addWidget(self.ops_list)

    def _build_structure_operations(self, lay) -> None:
        ops = self._section(lay, "Structure Operations")
        self.shift_button = self._button("Shift into Cell", self.shift_into_cell, "Move the centre of mass to the cell centre.")
        self.rotate_into_button = self._button("Rotate into Cell", self.rotate_into_cell, "Search rotations that minimise overflow.")
        self.fit_button = self._button("Fit to Axis...", self.open_fit_dialog)
        self.wrap_button = self._button("Wrap into Cell", self.wrap_atoms)
        self.complete_button = self._button(
            "Complete Molecule",
            self.complete_molecule,
            "Reassemble molecules split by the cell boundary\n"
            "by unwrapping bonded atoms across periodic images.",
        )
        self.delete_button = self._button("Delete Atoms...", self.open_delete_dialog)
        self._button_grid(
            ops,
            [self.shift_button, self.rotate_into_button, self.fit_button, self.wrap_button, self.complete_button, self.delete_button],
        )

        sc = self._section(lay, "Supercell (display)")
        sc_grid = QGridLayout()
        self.supercell_spinboxes = {}
        for i, axis in enumerate(("a", "b", "c")):
            sb = QSpinBox()
            sb.setRange(1, 10)
            sb.setValue(1)
            sb.setMinimumWidth(48)
            sc_grid.addWidget(QLabel(f"n{axis}:"), 0, i * 2)
            sc_grid.addWidget(sb, 0, i * 2 + 1)
            self.supercell_spinboxes[axis] = sb
        sc.addLayout(sc_grid)
        self.supercell_checkbox = QCheckBox("Show supercell")
        self.supercell_checkbox.setChecked(False)
        sc.addWidget(self.supercell_checkbox)
        self.apply_supercell_button = self._button(
            "Apply as New Cell",
            self.apply_supercell_as_cell,
            "Make the tiled structure the new working cell (P 1).",
        )
        self.apply_supercell_button.setEnabled(False)
        sc.addWidget(self.apply_supercell_button)
        self.supercell_checkbox.stateChanged.connect(self._on_supercell_changed)
        for sb in self.supercell_spinboxes.values():
            sb.valueChanged.connect(self._on_supercell_changed)

    def _build_edit_tab(self) -> None:
        lay = self.edit_tab.layout_
        lay.setAlignment(Qt.AlignmentFlag(0))  # let the table grow to the panel height
        mode_row = QHBoxLayout()
        self._coord_mode = QButtonGroup()
        self._coord_xyz_radio = QRadioButton("Cartesian (Å)")
        self._coord_abc_radio = QRadioButton("Fractional (a, b, c)")
        self._coord_abc_radio.setChecked(True)
        self._coord_mode.addButton(self._coord_xyz_radio)
        self._coord_mode.addButton(self._coord_abc_radio)
        mode_row.addWidget(self._coord_xyz_radio)
        mode_row.addWidget(self._coord_abc_radio)
        lay.addLayout(mode_row)
        self._coord_xyz_radio.toggled.connect(self._refresh_atom_table)
        self._coord_abc_radio.toggled.connect(self._refresh_atom_table)

        self._atom_table = QTableWidget(0, 5)
        self._atom_table.setHorizontalHeaderLabels(["#", "Elem", "x/a", "y/b", "z/c"])
        header = self._atom_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        for col in (2, 3, 4):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch)
        self._atom_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._atom_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._atom_table.verticalHeader().setVisible(False)
        self._atom_table.setMinimumHeight(220)
        self._atom_table.setAlternatingRowColors(True)
        self._atom_table.itemSelectionChanged.connect(self._on_table_row_selected)
        lay.addWidget(self._atom_table, 1)  # the table takes the spare height

        atom_btn_row = QGridLayout()
        self._apply_atom_btn = QPushButton("Apply Row")
        self._apply_atom_btn.clicked.connect(self._apply_selected_row)
        self._apply_all_btn = QPushButton("Apply All")
        self._apply_all_btn.clicked.connect(self._apply_all_rows)
        self._add_atom_btn = QPushButton("Add Atom")
        self._add_atom_btn.clicked.connect(self._add_atom_row)
        self._remove_atom_btn = QPushButton("Remove Row")
        self._remove_atom_btn.clicked.connect(self._remove_selected_atom)
        for index, btn in enumerate((self._apply_atom_btn, self._apply_all_btn, self._add_atom_btn, self._remove_atom_btn)):
            atom_btn_row.addWidget(btn, index // 2, index % 2)
        lay.addLayout(atom_btn_row)

        outer = lay
        rep = self._section(outer, "Replace Element")
        rep_row = QHBoxLayout()
        self.replace_from_combo = QComboBox()
        self.replace_from_combo.setToolTip("An element present in the cell.")
        self.replace_to_edit = QLineEdit()
        self.replace_to_edit.setPlaceholderText("e.g. Au")
        self.replace_to_edit.setMaximumWidth(70)
        rep_row.addWidget(self.replace_from_combo, 1)
        rep_row.addWidget(QLabel("→"))
        rep_row.addWidget(self.replace_to_edit)
        self.replace_button = self._button(
            "Replace All",
            self.replace_element,
            "Replace every atom of this element (and its symmetry equivalents);\n"
            "positions and bonds are kept. One undo step.",
        )
        rep_row.addWidget(self.replace_button)
        rep.addLayout(rep_row)
        lay = self._section(outer, "Bonds")
        self._detect_bond_btn = QPushButton("Detect Bonds (auto)")
        self._detect_bond_btn.setToolTip(
            "Auto-detect bonds using distance cutoffs (mult=1.15).\n"
            "Overwrites any existing bond data."
        )
        self._detect_bond_btn.clicked.connect(self.detect_bonds)
        lay.addWidget(self._detect_bond_btn)

        bond_group = QWidget()
        bond_grid = QGridLayout(bond_group)
        bond_grid.setContentsMargins(0, 0, 0, 0)
        bond_grid.addWidget(QLabel("Atom 1:"), 0, 0)
        self._bond_idx1 = QSpinBox()
        self._bond_idx1.setMinimum(0)
        self._bond_idx1.setMaximum(9999)
        bond_grid.addWidget(self._bond_idx1, 0, 1)
        bond_grid.addWidget(QLabel("Atom 2:"), 0, 2)
        self._bond_idx2 = QSpinBox()
        self._bond_idx2.setMinimum(0)
        self._bond_idx2.setMaximum(9999)
        bond_grid.addWidget(self._bond_idx2, 0, 3)
        bond_grid.addWidget(QLabel("Order:"), 1, 0)
        self._bond_order_combo = QComboBox()
        self._bond_order_combo.addItems(["None (remove)", "Single", "Double", "Triple"])
        self._bond_order_combo.setCurrentIndex(1)
        bond_grid.addWidget(self._bond_order_combo, 1, 1, 1, 3)
        lay.addWidget(bond_group)
        self._set_bond_btn = QPushButton("Set Bond")
        self._set_bond_btn.clicked.connect(self._set_bond)
        lay.addWidget(self._set_bond_btn)

    def _build_structure_tab(self) -> None:
        lay = self.group_tab.layout_
        self._build_structure_operations(lay)
        outer = lay
        lay = self._section(outer, "Move One Molecule")
        self.group_control_btn = QPushButton("Pick a Molecule...")
        self.group_control_btn.setToolTip("Click an atom to select its whole molecule, then translate or rotate it.")
        self.group_control_btn.clicked.connect(self.open_group_control)
        lay.addWidget(self.group_control_btn)

        lay = self._section(outer, "Translate All Atoms")
        t_group = QWidget()
        t_layout = QGridLayout(t_group)
        t_layout.setContentsMargins(0, 0, 0, 0)
        self.translate_header_label = QLabel("Shift in cell fractions:")
        t_layout.addWidget(self.translate_header_label, 0, 0, 1, 2)
        self._t_mode = QButtonGroup(t_group)
        self.translate_abc_radio = QRadioButton("Fractional")
        self.translate_xyz_radio = QRadioButton("Cartesian (Å)")
        self.translate_abc_radio.setChecked(True)
        self._t_mode.addButton(self.translate_abc_radio)
        self._t_mode.addButton(self.translate_xyz_radio)
        t_layout.addWidget(self.translate_abc_radio, 1, 0)
        t_layout.addWidget(self.translate_xyz_radio, 1, 1)
        self.translate_labels, self.translate_spinboxes = [], []
        for i in range(3):
            from PySide6.QtWidgets import QDoubleSpinBox

            lbl = QLabel()
            sb = QDoubleSpinBox()
            sb.setRange(-1000.0, 1000.0)
            sb.setSingleStep(0.1)
            sb.setDecimals(3)
            t_layout.addWidget(lbl, i + 2, 0)
            t_layout.addWidget(sb, i + 2, 1)
            self.translate_labels.append(lbl)
            self.translate_spinboxes.append(sb)
        self.translate_xyz_radio.toggled.connect(self._refresh_translate_labels)
        self._refresh_translate_labels()
        apply_t = QPushButton("Apply Translation")
        apply_t.clicked.connect(self.apply_translation)
        t_layout.addWidget(apply_t, 5, 0, 1, 2)
        lay.addWidget(t_group)

        lay = self._section(outer, "Rotate All Atoms")
        r_group = QWidget()
        r_layout = QGridLayout(r_group)
        r_layout.setContentsMargins(0, 0, 0, 0)
        r_layout.addWidget(QLabel("Angles in degrees, about the centroid."), 0, 0, 1, 3)
        self._r_mode = QButtonGroup(r_group)
        self.rotate_abc_radio = QRadioButton("Cell axes")
        self.rotate_xyz_radio = QRadioButton("Cartesian")
        self.rotate_manual_radio = QRadioButton("Two atoms")
        self.rotate_abc_radio.setChecked(True)
        for rb in (self.rotate_abc_radio, self.rotate_xyz_radio, self.rotate_manual_radio):
            self._r_mode.addButton(rb)
        r_layout.addWidget(self.rotate_abc_radio, 1, 0)
        r_layout.addWidget(self.rotate_xyz_radio, 1, 1)
        r_layout.addWidget(self.rotate_manual_radio, 1, 2)
        self.rotate_labels, self.rotate_spinboxes = [], []
        for i in range(3):
            from PySide6.QtWidgets import QDoubleSpinBox

            lbl = QLabel()
            sb = QDoubleSpinBox()
            sb.setRange(-360.0, 360.0)
            sb.setSingleStep(1.0)
            sb.setDecimals(2)
            r_layout.addWidget(lbl, i + 2, 0)
            r_layout.addWidget(sb, i + 2, 1, 1, 2)
            self.rotate_labels.append(lbl)
            self.rotate_spinboxes.append(sb)
        self.manual_input_widget = QWidget()
        m_row = QHBoxLayout(self.manual_input_widget)
        m_row.setContentsMargins(0, 0, 0, 0)
        m_row.addWidget(QLabel("Axis (idx1, idx2):"))
        self.manual_axis_edit = QLineEdit()
        self.manual_axis_edit.setPlaceholderText("e.g., 0, 5")
        m_row.addWidget(self.manual_axis_edit)
        r_layout.addWidget(self.manual_input_widget, 5, 0, 1, 3)
        self.manual_input_widget.setVisible(False)
        for rb in (self.rotate_xyz_radio, self.rotate_manual_radio):
            rb.toggled.connect(self._refresh_rotate_labels)
        self._refresh_rotate_labels()
        apply_r = QPushButton("Apply Rotation")
        apply_r.clicked.connect(self.apply_rotation)
        r_layout.addWidget(apply_r, 6, 0, 1, 3)
        lay.addWidget(r_group)

    def _build_view_tab(self) -> None:
        lay = self.view_tab.layout_
        outer = lay
        lay = self._section(outer, "Display")
        self.toggle_indices_button = QCheckBox("Atom indices")
        self.toggle_indices_button.setChecked(self.show_atom_indices)
        self.toggle_indices_button.toggled.connect(self._set_atom_indices)
        lay.addWidget(self.toggle_indices_button)
        self.show_bonds_checkbox = QCheckBox("Bonds")
        self.show_bonds_checkbox.setChecked(True)
        self.show_bonds_checkbox.setToolTip(
            "Hide the bonds in the 3D view. The editor keeps them; Apply to\n"
            "MoleditPy and closing the panel hand MoleditPy the bonded structure."
        )
        self.show_bonds_checkbox.toggled.connect(self._on_show_bonds)
        lay.addWidget(self.show_bonds_checkbox)
        lay = self._section(outer, "Camera")
        self.reset_camera_button = QPushButton("Reset Camera")
        self.reset_camera_button.clicked.connect(self._reset_camera)
        lay.addWidget(self.reset_camera_button)
        cam_group = QWidget()
        cam_grid = QGridLayout(cam_group)
        self.camera_buttons = {}
        for i, label in enumerate(("a", "b", "c", "a*", "b*", "c*")):
            btn = QPushButton(label)
            btn.clicked.connect(lambda _checked, lbl=label: self.set_camera_along_axis(lbl))
            cam_grid.addWidget(btn, i // 3, i % 3)
            self.camera_buttons[label] = btn
        lay.addWidget(cam_group)

        lay = self._section(outer, "Symmetry Elements")
        self.elements_master = QCheckBox("Show")
        self.elements_master.setChecked(False)
        self.elements_master.stateChanged.connect(self._refresh_elements)
        lay.addWidget(self.elements_master)
        self.elements_planes = QCheckBox("Planes")
        self.elements_planes.setChecked(True)
        self.elements_planes.stateChanged.connect(self._refresh_elements)
        lay.addWidget(self.elements_planes)
        self.elements_axes = QCheckBox("Axes")
        self.elements_axes.setChecked(True)
        self.elements_axes.stateChanged.connect(self._refresh_elements)
        lay.addWidget(self.elements_axes)
        self.elements_centres = QCheckBox("Centres")
        self.elements_centres.setChecked(True)
        self.elements_centres.stateChanged.connect(self._refresh_elements)
        lay.addWidget(self.elements_centres)
        legend = QLabel(
            "Lines: rotation axes (dashed = screw). "
            "Steel-blue: mirror planes. Teal: glide planes. Magenta: inversion centres."
        )
        legend.setWordWrap(True)
        legend.setStyleSheet("color: gray;")
        lay.addWidget(legend)

    # ======================================================================
    # Model lifecycle
    # ======================================================================

    def set_model(self, model: EditorModel, source_mol=None) -> None:
        self._close_dialogs()
        if source_mol is not None:
            host.take_atom_data(model, source_mol)
        self.model = model
        self._drawn_elements = None
        self._source_mol = source_mol
        self._remember_host(source_mol)
        self.picking_callback = None
        self._selection_au = []
        self._op_highlight = None
        self._edit_selected_idx = None
        self._sync_cell_spinboxes()
        self._sync_group_combo()
        self._build_ops_list()
        self._sync_undo_buttons()
        self.apply_supercell_button.setEnabled(self._supercell_active())
        self.redraw()

    def set_active(self, active: bool) -> None:
        """Sync the panel with its visibility in the host window.

        Becoming visible minimizes the host's 2D editor, installs the
        plotter event filter and pushes the structure to the host view, or
        takes the host's molecule when that has changed in the meantime.
        Hiding removes the filter and every
        overlay actor; if a supercell was on display, the unit cell is
        pushed back first so the host is never left holding the tiled
        molecule.
        """
        active = bool(active)
        if active == self._active:
            return
        self._active = active
        if active:
            self._minimize_host_2d_editor()
            self.scene.set_enabled(True)
            self._install_filter()
            if self.model is None:
                mol = None
                if self.context is not None:
                    try:
                        mol = self.context.current_molecule
                    except Exception:
                        mol = None
                if mol is not None:
                    self.set_model(host.model_from_mol(mol), source_mol=mol)
                else:
                    self.set_model(EditorModel(name="structure"))
                return
            self.redraw()
            return
        if self._drag_session is not None:
            session = self._drag_session
            self._drag_session = None
            session.cancel()
            display = self.model.generated()
            self._current_display = display
            self.scene.set_display(display.elements, display.cart, self.model.cell)
            self.scene.write_positions(display.cart)
            self._remember_host(self.scene.current_molecule())
            self._drag_atom = None
            self._drag_moved = False
        self._pending_pick = None
        self._remove_filter()
        self.scene.set_enabled(False)
        if (
            self.model is not None
            and (self._supercell_active() or not self._bonds_shown())
            and not self._host_changed()
        ):
            display = self.model.generated()
            mol = host.mol_from_model(self.model, source_mol=self._source_mol)
            self._source_mol = mol
            self._current_display = display
            self.scene.push_structure(mol, display.elements, display.cart, self.model.cell)
            self._remember_host(mol)
        self.scene.clear_overlays()

    # -- changes made in MoleditPy itself ------------------------------------

    def enterEvent(self, event) -> None:
        # The pointer comes back from the rest of MoleditPy, where the
        # molecule may have been optimized or edited.
        super().enterEvent(event)
        self._sync_from_host()

    def _remember_host(self, mol) -> None:
        """Note the molecule MoleditPy holds now, as the one the editor knows."""
        try:
            self._host_seen = None if mol is None else host.structure_of(mol)
        except Exception:
            self._host_seen = None

    def _host_changed(self) -> bool:
        """True when MoleditPy's molecule is no longer the one the editor handed over."""
        seen = self._host_seen
        mol = self.scene.current_molecule()
        if seen is None or mol is None:
            return False
        try:
            return not host.structure_of(mol).same_as(seen)
        except Exception:
            return False

    def _sync_from_host(self) -> bool:
        """Take over a molecule that was changed in MoleditPy; True if it was."""
        if not self._active or self.model is None or self._drag_session is not None:
            return False
        if self._host_changed():
            self._take_host_structure()
            return True
        # A charge or another property may have been set there on the same
        # structure; the next molecule is copied from the one that has it. A
        # display copy without the bonds is no source.
        mol, source = self.scene.current_molecule(), self._source_mol
        seen = self._host_seen
        if mol is not None and seen is not None:
            data = host.atom_data_of(mol)
            if data != seen.atom_data:
                if not self._supercell_drawn:
                    host.take_atom_data(self.model, mol, seen.atom_data)
                self._host_seen = seen._replace(atom_data=data)
        if None not in (mol, source, self._host_seen) and mol.GetNumBonds() == source.GetNumBonds():
            self._source_mol = mol
        return False

    def _take_host_structure(self) -> None:
        """Replace the editor's structure by MoleditPy's molecule, as one undo step."""
        mol = self.scene.current_molecule()
        seen, model = self._host_seen, self.model
        found = project_state.match_snapshot(mol, model.snapshots())
        if found is None:
            moved = host.cell_from_property(mol) is None and seen.cell is not None and (
                host.structure_of(mol).symbols == seen.symbols
            )
            if moved:  # the same atoms, but the cell record got lost on the way
                mol.SetProp(host.CELL_PROPERTY, host.cell_property_value(seen.cell, model.pbc))
            loaded = host.model_from_mol(mol)
            if not loaded.bonds and not self._bonds_shown():
                # MoleditPy holds the display copy without bonds.
                if model.space_group == 1 and loaded.elements == model.elements:
                    loaded.bonds = list(model.bonds)
                    loaded.orders_unknown = model.orders_unknown
                else:
                    loaded.detect_bonds()
            if loaded.elements == model.elements:
                loaded.name = model.name
            found = loaded.snapshot()
        elif host.cell_from_property(mol) is None:
            mol.SetProp(host.CELL_PROPERTY, host.cell_property_value(found["cell"], found["pbc"]))
        model.push_undo()
        model.restore(found)
        if self._bonds_shown():
            self._source_mol = mol
        with QSignalBlocker(self.supercell_checkbox):
            self.supercell_checkbox.setChecked(False)
        self.apply_supercell_button.setEnabled(False)
        self._remember_host(mol)
        # With a cell the molecule in MoleditPy is already what the editor
        # shows; without one it is centred in a new cell and handed back.
        unmoved = host.cell_from_property(mol) is not None and np.allclose(
            model.generated().cart, host.structure_of(mol).positions, atol=host.POSITION_TOLERANCE
        )
        self._after_restore(push=not unmoved)
        group = "" if model.space_group != 1 else ", in P 1"
        self.info_label.setText(
            f"The molecule was changed in MoleditPy; the editor has loaded it{group}. "
            "Undo brings back the editor's structure."
        )

    def _close_dialogs(self) -> None:
        """Close the dialogs that hold atom numbers of a structure that is gone."""
        for dialog in (self._fit_dialog, self._delete_dialog, self._group_pick_dialog, self._group_op_dialog):
            if dialog is not None and dialog.isVisible():
                dialog.close()
        if self.control_tabs.currentIndex() == self._EDIT_TAB_INDEX:
            self.picking_callback = self._on_edit_atom_picked  # a closing dialog turns picking off

    def _finish_edit(self) -> bool:
        """Show a change of the model and mark the project as modified.

        False when a molecule changed in MoleditPy took the model's place.
        """
        replaced = self._sync_from_host()
        self._sync_undo_buttons()
        if not replaced:
            self.redraw()
        self._mark_modified()
        return not replaced

    def _mark_modified(self) -> None:
        if self.context is not None:
            try:
                self.context.mark_project_modified()
            except Exception:
                pass

    def display_copy(self) -> dict:
        """How MoleditPy's molecule differs from the structure, for the project file."""
        if not self._active:
            return {}
        copy: dict = {} if self._bonds_shown() else {"bonds_hidden": True}
        if self._supercell_drawn:
            copy["shown_supercell"] = list(self._repeats())
        return copy

    def _minimize_host_2d_editor(self) -> None:
        if self.context is None:
            return
        try:
            main_window = self.context.get_main_window()
        except Exception:
            return
        ui_manager = getattr(main_window, "ui_manager", None)
        minimize = getattr(ui_manager, "minimize_2d_panel", None)
        if not callable(minimize):
            return
        try:
            minimize()
        except Exception:
            pass

    def _install_filter(self) -> None:
        if self._filter_target is not None:
            return
        target = self.scene.filter_target()
        if target is None:
            return
        try:
            target.installEventFilter(self._filter)
            self._filter_target = target
        except Exception:
            self._filter_target = None

    def _remove_filter(self) -> None:
        target, self._filter_target = self._filter_target, None
        if target is None:
            return
        try:
            target.removeEventFilter(self._filter)
        except Exception:
            pass

    def forget_structure(self) -> None:
        """Drop the structure (MoleditPy started a new document)."""
        self._close_dialogs()
        self.model = None
        self._source_mol = None
        self._host_seen = None
        self._current_display = None
        self._selection_au = []
        self._edit_selected_idx = None
        self.scene.clear_overlays()
        if self._active:
            self.scene.set_enabled(True)
        self.info_label.setText("")

    def load_from_host(self) -> None:
        if self.context is None:
            return
        mol = self.context.current_molecule
        if mol is None:
            QMessageBox.warning(self, "Cell Editor", "No molecule loaded.")
            return
        self.set_model(host.model_from_mol(mol), source_mol=mol)

    def apply_to_host(self) -> None:
        if self.context is None or self.model is None:
            return
        self._sync_from_host()
        mol = host.mol_from_model(self.model, source_mol=self._source_mol)
        host.share(self.context, mol)
        self._remember_host(mol)
        self._source_mol = mol
        if not self._bonds_shown():
            with QSignalBlocker(self.show_bonds_checkbox):
                self.show_bonds_checkbox.setChecked(True)
        if self._active:
            self.scene.refresh_overlays()
        try:
            self.context.push_undo_checkpoint()
            self.context.mark_project_modified()
            self.context.show_status_message("Cell Editor: structure applied.", 4000)
        except Exception:
            pass
        self.info_label.setText("Applied the full cell to MoleditPy.")

    def _notify_host_changed(self) -> None:
        if self.context is None:
            return
        try:
            self.context.push_undo_checkpoint()
            self.context.mark_project_modified()
        except Exception:
            pass

    # ======================================================================
    # Scene
    # ======================================================================

    def _supercell_active(self) -> bool:
        if not self.supercell_checkbox.isChecked():
            return False
        return any(sb.value() > 1 for sb in self.supercell_spinboxes.values())

    def _repeats(self) -> tuple[int, int, int]:
        return tuple(int(self.supercell_spinboxes[axis].value()) for axis in ("a", "b", "c"))

    def redraw(self, force_reset: bool = False, push: bool = True) -> None:
        # The host owns the camera now; force_reset is accepted for the
        # call sites that used to reframe the plugin's own view and is
        # otherwise ignored.
        if self.model is None:
            return
        if push and self._sync_from_host():
            return  # never write over a molecule changed in MoleditPy
        if self._drawn_elements is not None and len(self._drawn_elements) != len(self.model):
            self._close_dialogs()
        self._drawn_elements = list(self.model.elements)
        display, tiled = self.model.generated(), None
        count = len(display.elements) * int(np.prod(self._repeats()))
        self._supercell_drawn = self._supercell_active() and count <= _SUPERCELL_ATOM_LIMIT
        if self._supercell_drawn:
            tiled = self.model.supercell(self._repeats())
            elements, cart, _bonds = tiled
            self._current_display = None
        else:
            self._current_display = display
            elements, cart = display.elements, display.cart
        if self._supercell_active() and not self._supercell_drawn:
            self.info_label.setText(
                f"The supercell would have {count} atoms, over the {_SUPERCELL_ATOM_LIMIT} atom "
                "limit; the unit cell is shown."
            )
        self.scene.set_labels_enabled(self.show_atom_indices and not self._supercell_drawn)
        if self._active and push:
            if self._supercell_drawn:
                mol = host.mol_from_supercell(self.model, self._repeats(), tiled)
            else:
                mol = host.mol_from_model(self.model, source_mol=self._source_mol)
            self._source_mol = mol
            shown = self._shown(mol)
            self.scene.push_structure(shown, elements, cart, self.model.cell)
            self._remember_host(shown)
        else:
            self.scene.set_display(elements, cart, self.model.cell)
        self._refresh_highlights()
        self._refresh_elements()
        if self.control_tabs.currentIndex() == self._EDIT_TAB_INDEX:
            self._refresh_atom_table()
        self._update_summary()

    def _reset_camera(self) -> None:
        context = self.context
        if context is not None:
            reset = getattr(context, "reset_3d_camera", None)
            if callable(reset):
                try:
                    reset()
                    return
                except Exception:
                    pass
        plotter = self.scene.plotter
        if plotter is not None:
            try:
                plotter.reset_camera()
            except Exception:
                pass

    def _update_summary(self) -> None:
        if self.model is None:
            return
        frac, elements = self.model.full_cell()
        full = len(elements)
        text = f"Asymmetric unit: {len(self.model)} atoms -> full cell: {full} atoms"
        if full:
            info = builder.cell_info(self.model.cell, elements)
            text += (
                f"\n{info['formula']}, Z = {info['z']}, V = {info['volume']:.3f} Å³, "
                f"density {info['density']:.3f} g/cm³"
            )
        self.summary_label.setText(text)
        self._refresh_replace_combo()

    def _refresh_highlights(self) -> None:
        display = self._current_display
        if display is None:
            self.scene.set_selection(())
            return
        if self._op_highlight is not None:
            indices = np.nonzero(display.op_index == self._op_highlight)[0]
        elif self._selection_au:
            indices = np.nonzero(np.isin(display.source, np.array(self._selection_au)))[0]
        else:
            indices = ()
        primary = ()
        edited = self._edit_selected_idx
        if self._op_highlight is None and edited is not None and edited in self._selection_au:
            # The atom itself (first image of its source); the rest are equivalents.
            own = np.nonzero(display.source == edited)[0]
            primary = own[:1]
        self.scene.set_selection(indices, primary)

    def _mark(self, au_indices) -> None:
        self._selection_au = [int(i) for i in au_indices]
        if self._op_highlight is not None:
            self._op_highlight = None
            with QSignalBlocker(self.ops_list):
                self.ops_list.setCurrentRow(-1)
        self._refresh_highlights()

    def _refresh_elements(self) -> None:
        if self.model is None or not hasattr(self, "scene"):
            return
        if not self.elements_master.isChecked() or self._supercell_drawn:
            self.scene.clear_symmetry_elements()
            return
        elements = elements3d.elements_in_cell(self.model.space_group, self.model.hall_number)
        filtered = []
        for element in elements:
            if isinstance(element, elements3d.PlaneElement) and self.elements_planes.isChecked():
                filtered.append(element)
            elif isinstance(element, (elements3d.AxisElement, elements3d.RotoInversionElement)) and self.elements_axes.isChecked():
                filtered.append(element)
            elif isinstance(element, elements3d.CentreElement) and self.elements_centres.isChecked():
                filtered.append(element)
        self.scene.set_symmetry_elements(filtered, self.model.cell)

    # ======================================================================
    # Space group and operations list
    # ======================================================================

    def _sync_group_combo(self) -> None:
        if self.model is None:
            return
        self._sync_keep_fractional()
        for row in range(self.group_combo.count()):
            if self.group_combo.itemData(row) == self.model.space_group:
                with QSignalBlocker(self.group_combo):
                    self.group_combo.setCurrentIndex(row)
                return

    def _build_ops_list(self) -> None:
        if self.model is None:
            return
        ops = symmetry.operations_as_xyz(self.model.space_group, self.model.hall_number)
        with QSignalBlocker(self.ops_list):
            self.ops_list.clear()
            for index, text in enumerate(ops):
                suffix = " (identity)" if index == 0 else ""
                self.ops_list.addItem(f"{index + 1}. {text}{suffix}")
            self.ops_list.setCurrentRow(-1)
        header = f"Symmetry operations: {len(ops)}"
        if self.model.hall_number is not None:
            info = symmetry.info_for(self.model.space_group, self.model.hall_number)
            header += f", in the setting {info.full_symbol}"
        self.ops_header.setText(header)
        self._op_highlight = None

    def _on_group_activated(self, row: int) -> None:
        if self.model is None or row < 0:
            return
        number = self.group_combo.itemData(row)
        if number is None or int(number) == self.model.space_group:
            return
        with self.model.edit():
            self.model.set_space_group(int(number), self._keeps_fractional())
        self._selection_au = []
        self._sync_keep_fractional()
        self._sync_cell_spinboxes()
        self._build_ops_list()
        self._finish_edit()

    def _on_op_selected(self, row: int) -> None:
        self._op_highlight = row if row >= 0 else None
        if row >= 0:
            self._selection_au = []
        self._refresh_highlights()

    def select_generated_atom(self, gen_index: int) -> None:
        display = self._current_display
        if display is None or not 0 <= gen_index < len(display.elements):
            return
        op_index = int(display.op_index[gen_index])
        source = int(display.source[gen_index])
        ops = symmetry.operations_as_xyz(self.model.space_group, self.model.hall_number)
        self.info_label.setText(
            f"Atom {gen_index} ({display.elements[gen_index]}) - generated by operation "
            f"{op_index + 1}: {ops[op_index]} from asymmetric-unit atom {source}."
        )
        with QSignalBlocker(self.ops_list):
            self.ops_list.setCurrentRow(op_index)
        self._op_highlight = op_index
        self._selection_au = []
        self._refresh_highlights()

    # ======================================================================
    # Cell parameter widgets
    # ======================================================================

    def _sync_cell_spinboxes(self) -> None:
        if self.model is None:
            return
        lengths, angles = self.model.cell_parameters()
        values = {
            "a": lengths[0], "b": lengths[1], "c": lengths[2],
            "alpha": angles[0], "beta": angles[1], "gamma": angles[2],
        }
        for name, sb in self.param_inputs.items():
            with QSignalBlocker(sb):
                sb.setValue(float(np.clip(values[name], sb.minimum(), sb.maximum())))
        self._apply_spinbox_constraints()

    def _set_spinbox_values(self, params: dict) -> None:
        for name, sb in self.param_inputs.items():
            if name in params:
                with QSignalBlocker(sb):
                    sb.setValue(float(np.clip(params[name], sb.minimum(), sb.maximum())))

    def _apply_spinbox_constraints(self) -> None:
        if self.model is None:
            return
        rules = symmetry.constraints(self.model.space_group, self.model.hall_number)
        angle_names = ("alpha", "beta", "gamma")
        for i, fixed in enumerate(rules["angle_fixed"]):
            sb = self.param_inputs[angle_names[i]]
            sb.setEnabled(fixed is None)
            if fixed is not None:
                with QSignalBlocker(sb):
                    sb.setValue(fixed)

    def _mirror_equal(self, names, groups, changed: str) -> None:
        index = names.index(changed)
        group = groups[index]
        if sum(1 for g in groups if g == group) < 2:
            return
        value = self.param_inputs[changed].value()
        for name, g in zip(names, groups):
            if g == group and name != changed:
                with QSignalBlocker(self.param_inputs[name]):
                    self.param_inputs[name].setValue(value)

    def _on_length_changed(self, name: str) -> None:
        if self.model is None:
            return
        rules = symmetry.constraints(self.model.space_group, self.model.hall_number)
        self._mirror_equal(("a", "b", "c"), rules["length_groups"], name)

    def _on_angle_changed(self, name: str) -> None:
        if self.model is None:
            return
        rules = symmetry.constraints(self.model.space_group, self.model.hall_number)
        self._mirror_equal(("alpha", "beta", "gamma"), rules["angle_groups"], name)

    def _spinbox_params(self):
        lengths = tuple(self.param_inputs[n].value() for n in ("a", "b", "c"))
        angles = tuple(self.param_inputs[n].value() for n in ("alpha", "beta", "gamma"))
        return lengths, angles

    def apply_cell_parameters(self) -> None:
        if self.model is None:
            return
        try:
            lengths, angles = self._spinbox_params()
            count = len(self.model.generated().elements)
            with self.model.edit():
                self.model.set_cell_parameters(lengths, angles, self._keeps_fractional())
            self._sync_cell_spinboxes()
            if self._finish_edit():
                self._warn_of_changed_count(count)
        except Exception as exc:
            QMessageBox.critical(self, "Cell Error", f"Invalid cell parameters:\n{exc}")

    def _on_keep_fractional_clicked(self, _checked=False) -> None:
        self._keep_fractional_chosen = True

    def _sync_keep_fractional(self) -> None:
        """Default for the space group, until the user clicks the box."""
        if not self._keep_fractional_chosen:
            self.keep_fractional_checkbox.setChecked(self.model.space_group != 1)

    def _keeps_fractional(self) -> bool:
        return self.keep_fractional_checkbox.isChecked()

    def _warn_of_changed_count(self, before: int) -> None:
        """Say when atoms left a special position because the cell changed under them."""
        after = len(self.model.generated().elements)
        if after != before:
            self.info_label.setText(
                f"The full cell now holds {after} atoms instead of {before}: the atoms kept their "
                "Cartesian positions and moved on or off special positions. To strain a crystal, "
                "use Undo and tick \"Move atoms with the cell\" before Apply."
            )

    def optimize_cell_size(self) -> None:
        if self.model is None or len(self.model) == 0:
            return
        try:
            count = len(self.model.generated().elements)
            with self.model.edit():
                params = self.model.autofit()
            self._set_spinbox_values(params)
            if self._finish_edit():
                self._warn_of_changed_count(count)
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"Auto-fit cell failed:\n{exc}")

    # ======================================================================
    # File operations
    # ======================================================================

    def new_empty_structure(self) -> None:
        lengths, angles = self._spinbox_params()
        model = EditorModel(name="structure")
        try:
            model.set_cell_parameters(lengths, angles)
        except ValueError:
            model.cell = np.eye(3) * 10.0
        self.set_model(model)
        self.control_tabs.setCurrentIndex(self._EDIT_TAB_INDEX)

    def load_file(self) -> None:
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Open Structure File", "",
            "Structure files (*.cif *.vasp *.poscar POSCAR* CONTCAR* *.xyz *.extxyz);;"
            "CIF (*.cif);;VASP POSCAR/CONTCAR (*.vasp *.poscar POSCAR* CONTCAR*);;"
            "Extended XYZ (*.xyz *.extxyz);;All Files (*.*)",
        )
        if not file_name:
            return
        try:
            with open(file_name, encoding="utf-8", errors="replace") as handle:
                text = handle.read()
            kind = self._file_kind(file_name, text)
            if kind != "cif":
                structure = builder.read_poscar(text) if kind == "poscar" else builder.read_extxyz(text)
                model = EditorModel(name=os.path.splitext(os.path.basename(file_name))[0])
                model.replace(structure)
                self.set_model(model)
                if "reversed" in structure.note:
                    self.info_label.setText(f"Loaded {structure.note}.")
                return
            names = cif_io.structure_names(text)
            chosen = len(names) - 1
            if len(names) > 1:
                entries = [f"{index + 1}: {name}" for index, name in enumerate(names)]
                entry, ok = QInputDialog.getItem(
                    self, "Open Structure File",
                    f"The file holds {len(names)} structures. Load:", entries, chosen, False,
                )
                if not ok:
                    return
                chosen = entries.index(entry)
            data = cif_io.read_cif(text, chosen)
            cell = geometry.cellpar_to_cell(data["lengths"], data["angles"])
            positions = geometry.fractional_to_cartesian(data["frac"], cell)
            model = EditorModel(
                elements=data["elements"],
                positions=positions,
                cell=cell,
                space_group=data["space_group"],
                name=data["name"],
                hall_number=data["hall_number"],
                atom_data=data["atom_data"],
            )
            model.detect_bonds()
            self.set_model(model)
            self.info_label.setText(data["note"])
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"Failed to load file:\n{exc}")

    @staticmethod
    def _file_kind(file_name: str, text: str) -> str:
        name = os.path.basename(file_name).lower()
        ext = os.path.splitext(name)[1]
        if ext == ".cif":
            return "cif"
        if ext in (".xyz", ".extxyz"):
            return "xyz"
        if ext in (".vasp", ".poscar") or name.startswith(("poscar", "contcar")):
            return "poscar"
        head = text.lstrip()[:2000]
        if "_cell_length_a" in head or head.startswith("data_"):
            return "cif"
        if 'Lattice="' in head:
            return "xyz"
        return "poscar"

    _EXPORT_FORMATS = (
        ("VASP POSCAR (*.vasp)", ".vasp"),
        ("Quantum ESPRESSO cards (*.in)", ".in"),
        ("Extended XYZ (*.xyz)", ".xyz"),
    )

    def export_file(self) -> None:
        if self.model is None or len(self.model) == 0:
            QMessageBox.warning(self, "Cell Editor", "No atoms to export.")
            return
        self._sync_from_host()
        filters = ";;".join(label for label, _ext in self._EXPORT_FORMATS)
        file_name, chosen = QFileDialog.getSaveFileName(self, "Export Full Cell", self.model.name, filters)
        if not file_name:
            return
        ext = dict(self._EXPORT_FORMATS).get(chosen, os.path.splitext(file_name)[1].lower())
        if not os.path.splitext(file_name)[1]:
            file_name += ext
        frac, elements = self.model.full_cell()
        frac = geometry.wrap_fractional(frac)
        try:
            text = self.export_text(ext, frac, elements)
            with open(file_name, "w", encoding="utf-8") as handle:
                handle.write(text)
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"Failed to export:\n{exc}")
            return
        text = f"Exported {len(elements)} atoms to {os.path.basename(file_name)}."
        partial = sum("occupancy" in data for data in self.model.atom_data)
        if partial:
            text += f" {partial} partly occupied site(s) were written as full atoms."
        self.info_label.setText(text)

    def export_text(self, ext: str, frac, elements) -> str:
        cell = self.model.cell
        if ext == ".xyz":
            return builder.write_extxyz(cell, frac, elements, self.model.name, self.model.pbc)
        if ext == ".in":
            return builder.write_qe(cell, frac, elements)
        return builder.write_poscar(cell, frac, elements, self.model.name)

    def apply_structure_builder(self, make, verb: str = "Built") -> bool:
        """Run a builder and load its structure as one undoable step."""
        if self.model is None:
            self.set_model(EditorModel(name="structure"))
        self._sync_from_host()
        try:
            structure = make()
        except Exception as exc:
            QMessageBox.warning(self, "Cell Editor", str(exc))
            return False
        self.model.push_undo()
        kept = self.model.replace(structure)
        self._source_mol = None
        self._after_restore()
        self._notify_host_changed()
        full = len(self.model.full_cell()[1])
        info = symmetry.info_for(self.model.space_group) if self.model.space_group != 1 else None
        group = f"{info.symbol} (No. {info.number})" if info else "P 1"
        self.info_label.setText(
            f"{verb} {structure.note}: {len(self.model)} atoms in the asymmetric unit, "
            f"{full} in the cell, {group}."
            + ("" if kept else " Charges, isotopes and occupancies of the atoms were not kept.")
        )
        return True

    def save_cif_file(self) -> None:
        if self.model is None:
            return
        self._sync_from_host()
        file_name, _ = QFileDialog.getSaveFileName(
            self, "Save as CIF", "",
            "Crystallographic Information File (*.cif)",
        )
        if file_name:
            try:
                with open(file_name, "w", encoding="utf-8") as handle:
                    handle.write(cif_io.write_cif(self.model))
                QMessageBox.information(self, "Success", f"File saved:\n{file_name}")
            except Exception as exc:
                QMessageBox.critical(self, "Error", f"Failed to save file:\n{exc}")

    # ======================================================================
    # Undo / redo
    # ======================================================================

    def _sync_undo_buttons(self) -> None:
        if self.model is None:
            return
        self.undo_button.setEnabled(self.model.can_undo)
        self.redo_button.setEnabled(self.model.can_redo)

    def _push_undo(self) -> None:
        """Undo snapshot for the dialogs, whose atom numbers must still be right."""
        if self._sync_from_host():
            raise ValueError("The molecule was changed in MoleditPy and loaded again. Repeat the step.")
        if self.model is not None:
            self.model.push_undo()
            self._sync_undo_buttons()

    def undo(self) -> None:
        if self.model is not None and self.model.undo():
            self._after_restore()
            self._mark_modified()

    def redo(self) -> None:
        if self.model is not None and self.model.redo():
            self._after_restore()
            self._mark_modified()

    def _after_restore(self, push: bool = True) -> None:
        self._close_dialogs()
        self._selection_au = []
        self._edit_selected_idx = None
        self._sync_cell_spinboxes()
        self._sync_group_combo()
        self._build_ops_list()
        self._sync_undo_buttons()
        self.redraw(push=push)

    # ======================================================================
    # Tabs and supercell
    # ======================================================================

    def _on_tab_changed(self, index: int) -> None:
        if index == self._EDIT_TAB_INDEX:
            self._refresh_atom_table()
            self.picking_callback = self._on_edit_atom_picked
        elif self.picking_callback == self._on_edit_atom_picked:
            self.picking_callback = None

    def _on_supercell_changed(self, _value=None) -> None:
        self.apply_supercell_button.setEnabled(self._supercell_active())
        if self.model is not None:
            self.redraw()

    def apply_supercell_as_cell(self) -> None:
        if self.model is None or not self._supercell_active():
            return
        repeats = self._repeats()
        count = (
            len(self.model.generated().elements)
            * repeats[0] * repeats[1] * repeats[2]
        )
        if count > _SUPERCELL_ATOM_LIMIT:
            self.info_label.setText(
                f"Supercell would have {count} atoms, over the "
                f"{_SUPERCELL_ATOM_LIMIT} atom limit; not applied."
            )
            return
        self.model.push_undo()
        self.model.apply_supercell(repeats)
        self._source_mol = None
        with QSignalBlocker(self.supercell_checkbox):
            self.supercell_checkbox.setChecked(False)
        for sb in self.supercell_spinboxes.values():
            with QSignalBlocker(sb):
                sb.setValue(1)
        self.apply_supercell_button.setEnabled(False)
        self._after_restore()
        self._notify_host_changed()
        self.info_label.setText(
            f"Applied the {repeats[0]}x{repeats[1]}x{repeats[2]} supercell "
            f"as the new cell: {len(self.model)} atoms in P 1."
        )

    def _disable_picking(self) -> None:
        self.picking_callback = None

    # ======================================================================
    # Picking and dragging on the host view
    # ======================================================================

    def _world_to_display(self, point):
        renderer = self.plotter.renderer
        renderer.SetWorldPoint(float(point[0]), float(point[1]), float(point[2]), 1.0)
        renderer.WorldToDisplay()
        disp = renderer.GetDisplayPoint()
        return np.array([disp[0], disp[1]]), disp[2]

    def _display_ray(self, x: float, y: float):
        renderer = self.plotter.renderer
        renderer.SetDisplayPoint(float(x), float(y), 0.0)
        renderer.DisplayToWorld()
        near4 = renderer.GetWorldPoint()
        near = np.array(near4[:3]) / near4[3]
        renderer.SetDisplayPoint(float(x), float(y), 1.0)
        renderer.DisplayToWorld()
        far4 = renderer.GetWorldPoint()
        far = np.array(far4[:3]) / far4[3]
        direction = far - near
        return near, direction / np.linalg.norm(direction)

    def _plane_intersection(self, x: float, y: float):
        origin, direction = self._display_ray(x, y)
        denom = float(direction @ self._drag_plane_normal)
        if abs(denom) < 1e-9:
            return None
        t = float((self._drag_plane_point - origin) @ self._drag_plane_normal) / denom
        return origin + t * direction

    def _pick_display(self, x: float, y: float):
        display = self._current_display
        if display is None or len(display.elements) == 0:
            return None
        projected = np.empty((len(display.elements), 2))
        depths = np.empty(len(display.elements))
        for index, point in enumerate(display.cart):
            projected[index], depths[index] = self._world_to_display(point)
        dists = np.linalg.norm(projected - np.array([x, y]), axis=1)
        best = int(np.argmin(dists))
        if dists[best] > _PICK_PIXEL_THRESHOLD:
            return None
        near = np.nonzero(dists <= dists[best] + 6.0)[0]
        return int(near[np.argmin(depths[near])])

    def _event_xy(self, event):
        pos = event.position()
        plotter = self.scene.plotter
        height = plotter.height() if plotter is not None else 0
        scale = 1.0
        if plotter is not None:
            try:
                scale = float(plotter.devicePixelRatioF())
            except Exception:
                scale = 1.0
        return pos.x() * scale, (height - pos.y()) * scale

    def _press_event(self, event) -> bool:
        self._sync_from_host()
        if self.model is None or self._current_display is None:
            return False
        plotter = self.scene.plotter
        if plotter is None:
            return False
        x, y = self._event_xy(event)
        gen = self._pick_display(x, y)
        if gen is None:
            return False
        if self.picking_callback is not None:
            self._pending_pick = (gen, (x, y))
            return True
        source = int(self._current_display.source[gen])
        if self._selection_au and source in self._selection_au:
            indices = list(self._selection_au)
        else:
            indices = [source]
        camera = plotter.camera
        normal = np.asarray(camera.focal_point, dtype=float) - np.asarray(camera.position, dtype=float)
        if float(np.linalg.norm(normal)) < 1e-12:
            return False
        self._drag_plane_normal = normal / np.linalg.norm(normal)
        self._drag_plane_point = np.array(self._current_display.cart[gen], dtype=float)
        start = self._plane_intersection(x, y)
        if start is None:
            return False
        self._drag_session = DragSession(self.model, indices, int(self._current_display.op_index[gen]))
        self._drag_start = start
        self._drag_press_xy = (x, y)
        self._drag_atom = gen
        self._drag_moved = False
        try:
            plotter.setFocus(Qt.FocusReason.MouseFocusReason)
        except Exception:
            pass
        return True

    def _move_event(self, event) -> bool:
        if self._pending_pick is not None:
            return True
        session = self._drag_session
        if session is None:
            return False
        x, y = self._event_xy(event)
        if not self._drag_moved:
            px, py = self._drag_press_xy
            if (x - px) ** 2 + (y - py) ** 2 <= _CLICK_PIXEL_THRESHOLD ** 2:
                return True
            self._drag_moved = True
        point = self._plane_intersection(x, y)
        if point is None:
            return True
        session.apply_delta(point - self._drag_start)
        display = self.model.generated()
        if len(display.elements) != len(self._current_display.elements):
            return True  # on or off a special position: drawn on release
        moved = np.nonzero(np.isin(display.source, np.array(session.indices)))[0]
        self.scene.update_positions(display.cart, moved)
        return True

    def _release_event(self, event) -> bool:
        if self._pending_pick is not None:
            gen, (px, py) = self._pending_pick
            self._pending_pick = None
            x, y = self._event_xy(event)
            if (x - px) ** 2 + (y - py) ** 2 <= _CLICK_PIXEL_THRESHOLD ** 2:
                self._dispatch_pick(gen)
            return True
        session = self._drag_session
        if session is None:
            return False
        self._drag_session = None
        if self._drag_moved:
            session.commit()
            display = self.model.generated()
            if len(display.elements) != len(self._current_display.elements):
                # The atom reached or left a special position, so the cell
                # holds another number of atoms. The positions in MoleditPy
                # are those of the drag, not a change made there.
                self._remember_host(self.scene.current_molecule())
                self.redraw()
            else:
                self.scene.write_positions(display.cart)
                self._remember_host(self.scene.current_molecule())
            self._current_display = display
            self.scene.set_display(display.elements, display.cart, self.model.cell)
            self.scene.finish_drag()
            self._notify_host_changed()
            self._sync_undo_buttons()
            if self.control_tabs.currentIndex() == self._EDIT_TAB_INDEX:
                self._refresh_atom_table()
        else:
            session.cancel()
            if self._drag_atom is not None:
                self.select_generated_atom(self._drag_atom)
        self._drag_atom = None
        self._drag_moved = False
        return True

    def _escape_event(self) -> bool:
        if self._pending_pick is not None:
            self._pending_pick = None
            return True
        session = self._drag_session
        if session is None:
            return False
        self._drag_session = None
        session.cancel()
        display = self.model.generated()
        self._current_display = display
        self.scene.set_display(display.elements, display.cart, self.model.cell)
        self.scene.write_positions(display.cart)
        self._remember_host(self.scene.current_molecule())
        self.scene.finish_drag()
        self._drag_atom = None
        self._drag_moved = False
        return True

    def _dispatch_pick(self, gen_index: int) -> None:
        display = self._current_display
        if display is None or not 0 <= gen_index < len(display.elements):
            return
        if self.picking_callback is not None:
            self.picking_callback(int(display.source[gen_index]))
        else:
            self.select_generated_atom(gen_index)

    def _on_edit_atom_picked(self, au_index: int) -> None:
        if self.model is None or not 0 <= au_index < len(self.model):
            return
        self._edit_selected_idx = au_index
        if au_index < self._atom_table.rowCount():
            self._atom_table.selectRow(au_index)
        self._bond_idx1.setValue(au_index)
        self._mark([au_index])
        display = self.model.generated()
        count = int(np.count_nonzero(display.source == au_index))
        self.info_label.setText(
            f"Asymmetric-unit atom {au_index} ({self.model.elements[au_index]}) - "
            f"{count} equivalent(s) in the full cell."
        )

    # ======================================================================
    # Structure operations
    # ======================================================================

    def shift_into_cell(self) -> None:
        if self.model is None:
            return
        try:
            with self.model.edit():
                self.model.shift_into_cell()
            self._finish_edit()
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"Failed to shift into cell:\n{exc}")

    def wrap_atoms(self) -> None:
        if self.model is None:
            return
        try:
            with self.model.edit():
                self.model.wrap()
            self._finish_edit()
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"Failed to wrap atoms:\n{exc}")

    def complete_molecule(self) -> None:
        if self.model is None:
            return
        try:
            with self.model.edit():
                self.model.complete_molecule()
            self._finish_edit()
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"Failed to complete molecule:\n{exc}")

    def rotate_into_cell(self) -> None:
        if self.model is None or len(self.model) == 0:
            return
        try:
            candidates = self.model.find_rotation_candidates()
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"Detection failed:\n{exc}")
            return
        if not candidates:
            QMessageBox.warning(
                self, "Rotate into Cell",
                "No atoms found on cell axes or planes.\n"
                "At least 2 atoms on an axis or 3 atoms on a plane are needed.",
            )
            return
        best = max(candidates, key=lambda c: c["count"])
        msg = QMessageBox(self)
        msg.setWindowTitle("Rotate into Cell")
        msg.setText(
            f"Detected {len(candidates)} axis/plane candidate(s).\n"
            f"Best match: {best['name']} with {best['count']} atoms.\n\n"
            "Rotate around this axis/plane to fit inside the cell?"
        )
        auto_btn = msg.addButton("Use Auto-Detected", QMessageBox.ButtonRole.AcceptRole)
        manual_btn = msg.addButton("Manual Select", QMessageBox.ButtonRole.ActionRole)
        msg.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        msg.exec()
        clicked = msg.clickedButton()
        if clicked == auto_btn:
            candidate = best
        elif clicked == manual_btn:
            text, ok = QInputDialog.getText(
                self, "Manual Selection",
                "Enter two atom indices defining the rotation axis (e.g., 0, 1):",
            )
            if not ok or not text.strip():
                return
            try:
                parts = [part.strip() for part in text.split(",")]
                if len(parts) != 2:
                    raise ValueError("Exactly two indices are required.")
                i1, i2 = int(parts[0]), int(parts[1])
                if not (0 <= i1 < len(self.model) and 0 <= i2 < len(self.model)):
                    raise ValueError("Atom indices out of range.")
                candidate = self.model.manual_axis_candidate(i1, i2)
            except Exception as exc:
                QMessageBox.warning(self, "Input Error", f"Invalid indices:\n{exc}")
                return
        else:
            return
        try:
            with self.model.edit():
                angle = self.model.apply_rotation_candidate(candidate)
            self._finish_edit()
            QMessageBox.information(
                self, "Success",
                f"Rotated by {np.degrees(angle):.1f} degrees around {candidate['name']}.",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"Failed to rotate into cell:\n{exc}")

    def open_fit_dialog(self) -> None:
        if self.model is None or len(self.model) == 0:
            return
        self._fit_dialog = FitDialog(
            self.model, self._finish_edit, self._mark, lambda: None,
            self._disable_picking, self._push_undo, self._set_spinbox_values,
            parent=self,
        )
        self.picking_callback = self._fit_dialog.picking_callback
        self._fit_dialog.show()

    def open_delete_dialog(self) -> None:
        if self.model is None or len(self.model) == 0:
            return
        self._delete_dialog = DeleteDialog(
            self.model, self._finish_edit, self._mark, lambda: None,
            self._disable_picking, self._push_undo, parent=self,
        )
        self.picking_callback = self._delete_dialog.picking_callback
        self._delete_dialog.show()

    def open_group_control(self) -> None:
        if self.model is None or len(self.model) == 0:
            return
        self._group_pick_dialog = GroupPickingDialog(
            self.model, self._finish_edit, self._mark, lambda: None,
            self._disable_picking, self._open_group_op_dialog, parent=self,
        )
        self.picking_callback = self._group_pick_dialog.picking_callback
        self._group_pick_dialog.show()

    def _open_group_op_dialog(self, indices) -> None:
        self._group_op_dialog = GroupOperationDialog(
            self.model, indices, self._finish_edit, self._push_undo, parent=self
        )
        self._group_op_dialog.show()

    # ======================================================================
    # Edit tab
    # ======================================================================

    def _refresh_atom_table(self) -> None:
        if self.model is None:
            return
        if self._coord_abc_radio.isChecked():
            positions = self.model.frac_positions
        else:
            positions = self.model.positions
        with QSignalBlocker(self._atom_table):
            self._atom_table.setRowCount(len(self.model))
            for row, (element, pos) in enumerate(zip(self.model.elements, positions)):
                index_item = QTableWidgetItem(str(row))
                index_item.setFlags(index_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self._atom_table.setItem(row, 0, index_item)
                self._atom_table.setItem(row, 1, QTableWidgetItem(element))
                for col, value in enumerate(pos):
                    self._atom_table.setItem(row, col + 2, QTableWidgetItem(f"{0.0 if abs(value) < 5e-7 else value:.6f}"))
        self._bond_idx1.setMaximum(max(0, len(self.model) - 1))
        self._bond_idx2.setMaximum(max(0, len(self.model) - 1))

    def _on_table_row_selected(self) -> None:
        rows = self._atom_table.selectionModel().selectedRows()
        if not rows or self.model is None:
            return
        index = rows[0].row()
        self._edit_selected_idx = index
        self._mark([index])
        display = self.model.generated()
        count = int(np.count_nonzero(display.source == index))
        self.info_label.setText(
            f"Asymmetric-unit atom {index} ({self.model.elements[index]}) - "
            f"{count} equivalent(s) in the full cell."
        )

    def _refresh_replace_combo(self) -> None:
        combo = getattr(self, "replace_from_combo", None)
        if combo is None or self.model is None:
            return
        present = sorted(set(self.model.elements))
        current = combo.currentText()
        with QSignalBlocker(combo):
            combo.clear()
            for element in present:
                count = self.model.elements.count(element)
                combo.addItem(f"{element} ({count})", element)
            if current:
                index = combo.findText(current)
                if index >= 0:
                    combo.setCurrentIndex(index)

    def replace_element(self) -> None:
        if self.model is None or self.replace_from_combo.count() == 0:
            return
        old = self.replace_from_combo.currentData()
        new = self.replace_to_edit.text().strip()
        if not new:
            QMessageBox.warning(self, "Cell Editor", "Enter the new element.")
            return
        if not geometry.is_valid_element(new):
            QMessageBox.warning(self, "Cell Editor", f"Unknown element: {new}")
            return
        new = geometry.normalize_symbol(new)
        if new == old:
            return
        self.model.push_undo()
        count = self.model.replace_element(old, new)
        self._source_mol = None
        self._after_restore()
        self._notify_host_changed()
        full = sum(1 for element in self.model.full_cell()[1] if element == new)
        self.info_label.setText(
            f"Replaced {old} by {new}: {count} atom(s) in the asymmetric unit, {full} in the cell."
        )

    def _table_atom_data(self, row: int):
        element = geometry.normalize_symbol(self._atom_table.item(row, 1).text())
        if not geometry.is_valid_element(element):
            raise ValueError(f"Invalid element symbol: {self._atom_table.item(row, 1).text()}")
        coords = np.array([float(self._atom_table.item(row, col).text()) for col in (2, 3, 4)])
        if self._coord_abc_radio.isChecked():
            cart = geometry.fractional_to_cartesian(coords, self.model.cell)
        else:
            cart = coords
        return element, cart

    def _apply_selected_row(self) -> None:
        if self.model is None or self._edit_selected_idx is None:
            return
        row = self._edit_selected_idx
        if row >= self._atom_table.rowCount():
            return
        try:
            element, cart = self._table_atom_data(row)
            with self.model.edit():
                self.model.set_atom(row, element, cart)
            self._finish_edit()
        except Exception as exc:
            QMessageBox.warning(self, "Input Error", str(exc))

    def _apply_all_rows(self) -> None:
        if self.model is None:
            return
        try:
            updates = [self._table_atom_data(row) for row in range(self._atom_table.rowCount())]
            with self.model.edit():
                for row, (element, cart) in enumerate(updates):
                    self.model.set_atom(row, element, cart)
            self._finish_edit()
        except Exception as exc:
            QMessageBox.warning(self, "Input Error", str(exc))

    def _add_atom_row(self) -> None:
        if self.model is None:
            return
        self.model.push_undo()
        centre = self.model.cell.sum(axis=0) / 2.0
        index = self.model.add_atom("H", centre)
        self._finish_edit()
        self._refresh_atom_table()
        self._atom_table.selectRow(index)

    def _remove_selected_atom(self) -> None:
        if self.model is None or self._edit_selected_idx is None:
            return
        index = self._edit_selected_idx
        self.model.push_undo()
        self.model.remove_atoms([index])
        self._edit_selected_idx = None
        self._mark([])
        self._finish_edit()

    def _set_bond(self) -> None:
        if self.model is None:
            return
        try:
            i1 = self._bond_idx1.value()
            i2 = self._bond_idx2.value()
            order = self._bond_order_combo.currentIndex()
            with self.model.edit():
                self.model.set_bond(i1, i2, order)
            self._finish_edit()
        except Exception as exc:
            QMessageBox.warning(self, "Input Error", str(exc))

    def detect_bonds(self) -> None:
        if self.model is None or len(self.model) == 0:
            return
        reply = QMessageBox.question(
            self, "Detect Bonds",
            "Auto-detect bonds using distance cutoffs?\nThis will overwrite any existing bond data.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self.model.push_undo()
        self.model.detect_bonds()
        self._finish_edit()

    # ======================================================================
    # Whole-structure transforms
    # ======================================================================

    def _refresh_translate_labels(self) -> None:
        if self.translate_xyz_radio.isChecked():
            self.translate_header_label.setText("Shift in Å:")
            axes = ["X", "Y", "Z"]
        else:
            self.translate_header_label.setText("Shift in cell fractions:")
            axes = ["a", "b", "c"]
        for lbl, axis in zip(self.translate_labels, axes):
            lbl.setText(f"{axis}:")

    def apply_translation(self) -> None:
        if self.model is None or len(self.model) == 0:
            return
        try:
            values = [sb.value() for sb in self.translate_spinboxes]
            if self.translate_xyz_radio.isChecked():
                shift = np.array(values)
            else:
                shift = np.array(values) @ self.model.cell
            with self.model.edit():
                self.model.translate(None, shift)
            self._finish_edit()
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"Translation failed:\n{exc}")

    def _refresh_rotate_labels(self) -> None:
        is_xyz = self.rotate_xyz_radio.isChecked()
        is_manual = self.rotate_manual_radio.isChecked()
        self.manual_input_widget.setVisible(is_manual)
        for lbl in self.rotate_labels:
            lbl.setVisible(True)
        for sb in self.rotate_spinboxes:
            sb.setVisible(True)
        if is_xyz:
            axes = ["X", "Y", "Z"]
            for lbl, axis in zip(self.rotate_labels, axes):
                lbl.setText(f"Around {axis}:")
        elif is_manual:
            self.rotate_labels[0].setText("Angle:")
            for widget in (self.rotate_labels[1], self.rotate_spinboxes[1],
                           self.rotate_labels[2], self.rotate_spinboxes[2]):
                widget.setVisible(False)
        else:
            axes = ["a", "b", "c"]
            for lbl, axis in zip(self.rotate_labels, axes):
                lbl.setText(f"Around {axis}:")

    def apply_rotation(self) -> None:
        if self.model is None or len(self.model) == 0:
            return
        try:
            positions = self.model.positions
            centroid = positions.mean(axis=0)
            matrices = []
            if self.rotate_manual_radio.isChecked():
                text = self.manual_axis_edit.text().strip()
                if not text:
                    QMessageBox.warning(self, "Warning", "Please specify two atom indices for the rotation axis.")
                    return
                parts = [part.strip() for part in text.split(",")]
                if len(parts) != 2:
                    raise ValueError("Exactly two indices required.")
                idx1, idx2 = int(parts[0]), int(parts[1])
                if not (0 <= idx1 < len(self.model) and 0 <= idx2 < len(self.model)):
                    raise ValueError("Atom indices out of range.")
                vec = geometry.min_image_cart_offset(
                    self.model.cell, positions[idx1], positions[idx2]
                )
                if float(np.linalg.norm(vec)) < 1e-9:
                    raise ValueError("Selected atoms are at the same position; cannot define a rotation axis.")
                centre = positions[idx1] + vec / 2.0
                matrices.append(
                    (geometry.rotation_matrix(vec, np.radians(self.rotate_spinboxes[0].value())), centre)
                )
            elif self.rotate_xyz_radio.isChecked():
                idx, ok = QInputDialog.getInt(
                    self, "Rotation Center", "Enter atom index to use as rotation center:",
                    0, 0, len(self.model) - 1, 1,
                )
                if not ok:
                    return
                matrices.append(
                    (geometry.euler_xyz_matrix([sb.value() for sb in self.rotate_spinboxes]),
                     positions[idx].copy())
                )
            else:
                for axis_idx, sb in enumerate(self.rotate_spinboxes):
                    if abs(sb.value()) < 0.01:
                        continue
                    vec = self.model.cell[axis_idx]
                    if float(np.linalg.norm(vec)) < 1e-9:
                        raise ValueError(f"Cell vector {'abc'[axis_idx]} has zero length.")
                    on_axis = []
                    direction = vec / np.linalg.norm(vec)
                    for pos in positions:
                        perp = pos - float(pos @ direction) * direction
                        if float(np.linalg.norm(perp)) < 0.001:
                            on_axis.append(pos)
                    centre = (
                        float(np.mean(on_axis, axis=0) @ direction) * direction
                        if on_axis else centroid
                    )
                    matrices.append(
                        (geometry.rotation_matrix(vec, np.radians(sb.value())), centre)
                    )
            with self.model.edit():
                for matrix, centre in matrices:
                    self.model.rotate(None, matrix, centre)
            self._finish_edit()
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"Rotation failed:\n{exc}")

    # ======================================================================
    # View controls
    # ======================================================================

    def toggle_atom_indices(self) -> None:
        self._set_atom_indices(not self.show_atom_indices)

    def _set_atom_indices(self, shown: bool) -> None:
        self.show_atom_indices = bool(shown)
        with QSignalBlocker(self.toggle_indices_button):
            self.toggle_indices_button.setChecked(self.show_atom_indices)
        self.redraw()

    def _bonds_shown(self) -> bool:
        checkbox = getattr(self, "show_bonds_checkbox", None)
        return checkbox is None or checkbox.isChecked()

    def _shown(self, mol):
        """The molecule as displayed: without bonds while they are hidden."""
        return mol if self._bonds_shown() else host.without_bonds(mol)

    def _on_show_bonds(self, _checked=None) -> None:
        if self.model is not None:
            self.redraw()

    def set_camera_along_axis(self, label: str) -> None:
        if self.model is None:
            return
        plotter = self.scene.plotter
        if plotter is None:
            return
        cell = self.model.cell
        a, b, c = cell
        volume = float(np.dot(a, np.cross(b, c)))
        if abs(volume) < 1e-9:
            return
        a_star = np.cross(b, c) / volume
        b_star = np.cross(c, a) / volume
        c_star = np.cross(a, b) / volume
        directions = {
            "a": (a, c), "b": (b, a), "c": (c, b),
            "a*": (a_star, c), "b*": (b_star, a), "c*": (c_star, b),
        }
        if label not in directions:
            return
        vec, up_vec = directions[label]
        if float(np.linalg.norm(vec)) < 1e-9:
            return
        direction = vec / np.linalg.norm(vec)
        up = up_vec / np.linalg.norm(up_vec)
        centre = cell.sum(axis=0) / 2.0
        distance = max(float(np.linalg.norm(a)), float(np.linalg.norm(b)), float(np.linalg.norm(c))) * 3.0
        camera = plotter.camera
        camera.focal_point = centre
        camera.position = centre + direction * distance
        camera.up = up
        plotter.render()
