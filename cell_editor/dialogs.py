"""Modeless dialogs, decoupled from the main window through callbacks.

Each dialog works on the :class:`~cell_editor.model.EditorModel` directly
and reports back through small callables (redraw, mark, picking on/off,
undo snapshot), the same separation the standalone editor used.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from . import geometry


class DeleteDialog(QDialog):
    """Click atoms in the 3D view to choose which ones to delete."""

    def __init__(self, model, redraw_fn, mark_fn, enable_pick_fn, disable_pick_fn,
                 push_undo_fn, parent=None):
        super().__init__(parent)
        self._model = model
        self._redraw = redraw_fn
        self._mark = mark_fn
        self._disable_pick = disable_pick_fn
        self._push_undo = push_undo_fn
        self.selected: set[int] = set()

        self.setWindowTitle("Delete Atoms")
        self.setModal(False)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Click atoms in the 3D view to select them."))
        self._info_label = QLabel("Selected: 0 atoms")
        layout.addWidget(self._info_label)
        row = QHBoxLayout()
        delete_btn = QPushButton("Delete Selected")
        delete_btn.clicked.connect(self._execute)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.close)
        row.addWidget(delete_btn)
        row.addWidget(cancel_btn)
        layout.addLayout(row)
        self.finished.connect(self._on_closed)
        enable_pick_fn()

    def picking_callback(self, idx: int) -> None:
        if idx in self.selected:
            self.selected.discard(idx)
        else:
            self.selected.add(idx)
        self._mark(sorted(self.selected))
        self._info_label.setText(f"Selected: {len(self.selected)} atoms")

    def _execute(self) -> None:
        if not self.selected:
            return
        chosen = sorted(self.selected)
        try:
            self._push_undo()
            self._model.remove_atoms(chosen)
            self._redraw()
            QMessageBox.information(self, "Success", f"Deleted atom(s): {', '.join(map(str, chosen))}")
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"Failed to delete atoms:\n{exc}")
        self.close()

    def _on_closed(self, _result) -> None:
        self._mark([])
        self._disable_pick()


class FitDialog(QDialog):
    """Fit the structure's principal axis onto a cell or Cartesian axis."""

    def __init__(self, model, redraw_fn, mark_fn, enable_pick_fn, disable_pick_fn,
                 push_undo_fn, update_spinboxes_fn, parent=None):
        super().__init__(parent)
        self._model = model
        self._redraw = redraw_fn
        self._mark = mark_fn
        self._disable_pick = disable_pick_fn
        self._push_undo = push_undo_fn
        self._update_spinboxes = update_spinboxes_fn
        self._pick_target = "direction"

        self.setWindowTitle("Fit Molecule to Axis")
        self.resize(450, 420)
        self.setModal(False)
        self._build_ui()
        self.finished.connect(self._on_closed)
        self._set_pick_target("direction")

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            f"Total atoms: {len(self._model)}\n"
            "Pick atoms in the 3D view or enter indices manually."
        ))
        axis_row = QHBoxLayout()
        axis_row.addWidget(QLabel("Target axis:"))
        self._axis_combo = QComboBox()
        self._axis_combo.addItems(["a-axis", "b-axis", "c-axis", "X-axis", "Y-axis", "Z-axis"])
        axis_row.addWidget(self._axis_combo)
        layout.addLayout(axis_row)

        dir_header = QHBoxLayout()
        dir_header.addWidget(QLabel("Atoms defining axis direction:"))
        self._btn_pick_dir = QPushButton("Pick")
        self._btn_pick_dir.setCheckable(True)
        self._btn_pick_dir.clicked.connect(lambda: self._set_pick_target("direction"))
        dir_header.addWidget(self._btn_pick_dir)
        layout.addLayout(dir_header)
        self._dir_input = QTextEdit()
        self._dir_input.setMaximumHeight(55)
        self._dir_input.setPlaceholderText("e.g., 0,1,2,3")
        layout.addWidget(self._dir_input)

        term_header = QHBoxLayout()
        term_header.addWidget(QLabel("Terminal atom indices (optional):"))
        self._btn_pick_term = QPushButton("Pick")
        self._btn_pick_term.setCheckable(True)
        self._btn_pick_term.clicked.connect(lambda: self._set_pick_target("terminal"))
        term_header.addWidget(self._btn_pick_term)
        layout.addLayout(term_header)
        self._term_input = QTextEdit()
        self._term_input.setMaximumHeight(55)
        self._term_input.setPlaceholderText("e.g., 0  or leave empty")
        layout.addWidget(self._term_input)

        pos_row = QHBoxLayout()
        pos_row.addWidget(QLabel("Position along axis (0.0 - 1.0):"))
        self._pos_input = QLineEdit("0.5")
        pos_row.addWidget(self._pos_input)
        layout.addLayout(pos_row)

        self._vdw_check = QCheckBox("Add VdW radius margin at terminals")
        self._vdw_check.setChecked(True)
        layout.addWidget(self._vdw_check)

        btn_row = QHBoxLayout()
        apply_btn = QPushButton("Apply")
        apply_btn.clicked.connect(self._execute)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        btn_row.addWidget(apply_btn)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

    def _set_pick_target(self, target: str) -> None:
        self._pick_target = target
        self._btn_pick_dir.setChecked(target == "direction")
        self._btn_pick_term.setChecked(target == "terminal")
        self._refresh_markers()

    def picking_callback(self, idx: int) -> None:
        widget = self._dir_input if self._pick_target == "direction" else self._term_input
        indices = self._parse_loose(widget.toPlainText())
        if idx in indices:
            indices.remove(idx)
        else:
            indices.append(idx)
        widget.setPlainText(", ".join(map(str, indices)))
        self._refresh_markers()

    @staticmethod
    def _parse_loose(text: str) -> list[int]:
        try:
            return [int(part.strip()) for part in text.split(",") if part.strip()]
        except ValueError:
            return []

    def _refresh_markers(self) -> None:
        chosen = set(self._parse_loose(self._dir_input.toPlainText()))
        chosen.update(self._parse_loose(self._term_input.toPlainText()))
        self._mark(sorted(chosen))

    def _parse_indices(self, text: str) -> list[int]:
        result = []
        for part in text.split(","):
            part = part.strip()
            if not part:
                continue
            idx = int(part)
            if not 0 <= idx < len(self._model):
                raise ValueError(f"Atom index {idx} out of range (0-{len(self._model) - 1})")
            result.append(idx)
        return result

    def _execute(self) -> None:
        try:
            dir_indices = self._parse_indices(self._dir_input.toPlainText().strip())
            term_indices = self._parse_indices(self._term_input.toPlainText().strip())
            position = float(self._pos_input.text())
            if len(dir_indices) < 2:
                raise ValueError("At least 2 direction atoms are required.")
            if not 0.0 <= position <= 1.0:
                raise ValueError("Position must be between 0.0 and 1.0")
            self._push_undo()
            result = self._model.fit_to_axis(
                dir_indices,
                term_indices,
                self._axis_combo.currentText(),
                position,
                self._vdw_check.isChecked(),
            )
            if "cell_params" in result:
                self._update_spinboxes(result["cell_params"])
            self._redraw()
            note = "\n(VdW margin added)" if self._vdw_check.isChecked() else ""
            QMessageBox.information(
                self, "Success", f"Molecule fitted to {self._axis_combo.currentText()}.{note}"
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Input Error", str(exc))
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"Failed to fit molecule:\n{exc}")

    def _on_closed(self, _result) -> None:
        self._mark([])
        self._disable_pick()


class GroupPickingDialog(QDialog):
    """First step of group operations: clicking selects a whole molecule."""

    def __init__(self, model, redraw_fn, mark_fn, enable_pick_fn, disable_pick_fn,
                 open_operation_fn, parent=None):
        super().__init__(parent)
        self._model = model
        self._mark = mark_fn
        self._disable_pick = disable_pick_fn
        self._open_op = open_operation_fn
        self.selected: set[int] = set()

        self.setWindowTitle("Select Group")
        self.setModal(False)
        self.resize(300, 160)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Click atoms in the 3D view.\n(Clicking selects/deselects the whole molecule.)"
        ))
        self._info_label = QLabel("Selected: 0 atoms")
        layout.addWidget(self._info_label)
        row = QHBoxLayout()
        btn_all = QPushButton("Select All")
        btn_all.clicked.connect(self._select_all)
        btn_none = QPushButton("Deselect All")
        btn_none.clicked.connect(self._deselect_all)
        row.addWidget(btn_all)
        row.addWidget(btn_none)
        layout.addLayout(row)
        proceed_btn = QPushButton("Proceed to Operations")
        proceed_btn.clicked.connect(self._proceed)
        layout.addWidget(proceed_btn)
        self.finished.connect(self._on_closed)
        enable_pick_fn()
        self._refresh_display()

    def picking_callback(self, idx: int) -> None:
        component = self._model.connected_component(idx)
        if component.issubset(self.selected):
            self.selected -= component
        else:
            self.selected |= component
        self._refresh_display()

    def _refresh_display(self) -> None:
        self._mark(sorted(self.selected))
        self._info_label.setText(f"Selected: {len(self.selected)} atoms")

    def _select_all(self) -> None:
        self.selected = set(range(len(self._model)))
        self._refresh_display()

    def _deselect_all(self) -> None:
        self.selected.clear()
        self._refresh_display()

    def _proceed(self) -> None:
        if not self.selected:
            return
        indices = sorted(self.selected)
        self.close()
        self._open_op(indices)

    def _on_closed(self, _result) -> None:
        self._mark([])
        self._disable_pick()


class GroupOperationDialog(QDialog):
    """Translate and rotate a pre-selected group of atoms."""

    def __init__(self, model, indices, redraw_fn, push_undo_fn, parent=None):
        super().__init__(parent)
        self._model = model
        self._indices = list(indices)
        self._redraw = redraw_fn
        self._push_undo = push_undo_fn
        self.setWindowTitle("Group Operations")
        self.setModal(False)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"Selected atoms: {len(self._indices)}"))

        layout.addWidget(QLabel("=== Translation ==="))
        t_group = QWidget()
        t_layout = QGridLayout(t_group)
        self._t_mode = QButtonGroup(t_group)
        self._t_abc = QRadioButton("ABC mode")
        self._t_xyz = QRadioButton("XYZ mode")
        self._t_abc.setChecked(True)
        self._t_mode.addButton(self._t_abc)
        self._t_mode.addButton(self._t_xyz)
        t_layout.addWidget(self._t_abc, 0, 0)
        t_layout.addWidget(self._t_xyz, 0, 1)
        self._t_labels, self._t_spins = [], []
        for i in range(3):
            lbl = QLabel()
            sb = QDoubleSpinBox()
            sb.setRange(-1000.0, 1000.0)
            sb.setSingleStep(0.1)
            sb.setDecimals(3)
            t_layout.addWidget(lbl, i + 1, 0)
            t_layout.addWidget(sb, i + 1, 1)
            self._t_labels.append(lbl)
            self._t_spins.append(sb)
        self._t_xyz.toggled.connect(self._refresh_t_labels)
        self._refresh_t_labels()
        apply_t = QPushButton("Apply Translation")
        apply_t.clicked.connect(self._apply_translation)
        t_layout.addWidget(apply_t, 4, 0, 1, 2)
        layout.addWidget(t_group)

        layout.addWidget(QLabel("=== Rotation ==="))
        r_group = QWidget()
        r_layout = QGridLayout(r_group)
        self._r_mode = QButtonGroup(r_group)
        self._r_abc = QRadioButton("ABC mode")
        self._r_xyz = QRadioButton("XYZ mode")
        self._r_manual = QRadioButton("Manual")
        self._r_abc.setChecked(True)
        for rb in (self._r_abc, self._r_xyz, self._r_manual):
            self._r_mode.addButton(rb)
        r_layout.addWidget(self._r_abc, 0, 0)
        r_layout.addWidget(self._r_xyz, 0, 1)
        r_layout.addWidget(self._r_manual, 0, 2)
        self._r_labels, self._r_spins = [], []
        for i in range(3):
            lbl = QLabel()
            sb = QDoubleSpinBox()
            sb.setRange(-360.0, 360.0)
            sb.setSingleStep(1.0)
            sb.setDecimals(2)
            r_layout.addWidget(lbl, i + 1, 0)
            r_layout.addWidget(sb, i + 1, 1, 1, 2)
            self._r_labels.append(lbl)
            self._r_spins.append(sb)
        self._manual_widget = QWidget()
        m_row = QHBoxLayout(self._manual_widget)
        m_row.setContentsMargins(0, 0, 0, 0)
        m_row.addWidget(QLabel("Axis (idx1, idx2):"))
        self._manual_axis_edit = QLineEdit()
        self._manual_axis_edit.setPlaceholderText("e.g., 0, 5")
        m_row.addWidget(self._manual_axis_edit)
        r_layout.addWidget(self._manual_widget, 4, 0, 1, 3)
        self._manual_widget.setVisible(False)
        for rb in (self._r_xyz, self._r_manual):
            rb.toggled.connect(self._refresh_r_labels)
        self._refresh_r_labels()
        apply_r = QPushButton("Apply Rotation")
        apply_r.clicked.connect(self._apply_rotation)
        r_layout.addWidget(apply_r, 5, 0, 1, 3)
        layout.addWidget(r_group)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.close)
        layout.addWidget(close_btn)

    def _refresh_t_labels(self) -> None:
        axes = ["X", "Y", "Z"] if self._t_xyz.isChecked() else ["a", "b", "c"]
        for lbl, axis in zip(self._t_labels, axes):
            lbl.setText(f"{axis}:")

    def _refresh_r_labels(self) -> None:
        is_xyz = self._r_xyz.isChecked()
        is_manual = self._r_manual.isChecked()
        self._manual_widget.setVisible(is_manual)
        for sb in self._r_spins:
            sb.setVisible(True)
            sb.setEnabled(True)
        for lbl in self._r_labels:
            lbl.setVisible(True)
        if is_xyz:
            axes = ["X", "Y", "Z"]
        elif is_manual:
            self._r_labels[0].setText("Angle:")
            for widget in (self._r_labels[1], self._r_spins[1], self._r_labels[2], self._r_spins[2]):
                widget.setVisible(False)
            return
        else:
            axes = ["a", "b", "c"]
        for lbl, axis in zip(self._r_labels, axes):
            lbl.setText(f"Around {axis}:")

    def _apply_translation(self) -> None:
        try:
            values = [sb.value() for sb in self._t_spins]
            if self._t_xyz.isChecked():
                shift = np.array(values)
            else:
                shift = np.array(values) @ self._model.cell
            self._push_undo()
            self._model.translate(self._indices, shift)
            self._redraw()
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"Translation failed:\n{exc}")

    def _apply_rotation(self) -> None:
        try:
            centroid = self._model.positions[np.array(self._indices, dtype=int)].mean(axis=0)
            matrices = []
            if self._r_manual.isChecked():
                text = self._manual_axis_edit.text().strip()
                if not text:
                    QMessageBox.warning(self, "Warning", "Please specify two atom indices.")
                    return
                parts = [part.strip() for part in text.split(",")]
                if len(parts) != 2:
                    raise ValueError("Exactly two indices required.")
                idx1, idx2 = int(parts[0]), int(parts[1])
                if not (0 <= idx1 < len(self._model) and 0 <= idx2 < len(self._model)):
                    raise ValueError("Atom indices out of range.")
                vec = geometry.min_image_cart_offset(
                    self._model.cell,
                    self._model.positions[idx1],
                    self._model.positions[idx2],
                )
                if float(np.linalg.norm(vec)) < 1e-9:
                    raise ValueError("Selected atoms are at the same position; cannot define a rotation axis.")
                matrices.append(geometry.rotation_matrix(vec, np.radians(self._r_spins[0].value())))
            elif self._r_xyz.isChecked():
                matrices.append(geometry.euler_xyz_matrix([sb.value() for sb in self._r_spins]))
            else:
                for axis_idx, sb in enumerate(self._r_spins):
                    if abs(sb.value()) < 0.01:
                        continue
                    vec = self._model.cell[axis_idx]
                    if float(np.linalg.norm(vec)) < 1e-9:
                        raise ValueError(f"Cell vector {'abc'[axis_idx]} has zero length.")
                    matrices.append(geometry.rotation_matrix(vec, np.radians(sb.value())))
            self._push_undo()
            for matrix in matrices:
                self._model.rotate(self._indices, matrix, centroid)
            self._redraw()
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"Rotation failed:\n{exc}")
