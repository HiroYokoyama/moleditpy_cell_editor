"""Cell Editor plugin for MoleditPy.

Docks a crystal cell editor panel on the right side of the main window:
cell parameters, space-group symmetry with an asymmetric-unit model,
symmetry operations and elements, supercell display, and direct atom
dragging.  Editing happens in the host's main 3D view -- the generated
full cell is handed to the host as its current molecule, with the cell
recorded in the ``moleditpy_cell`` property, and the panel only adds
overlay actors on the host plotter.  Opening the panel minimizes the
host's 2D editor so the 3D view gets the room; closing the panel leaves
the layout as it is.  The menu action toggles the panel.
"""

PLUGIN_NAME = "Cell Editor"
PLUGIN_VERSION = "0.6.0"
PLUGIN_AUTHOR = "HiroYokoyama"
PLUGIN_DESCRIPTION = (
    "Edit the current molecule as a crystal: cell parameters, space-group "
    "symmetry, symmetry operations and elements, and direct atom dragging."
)
PLUGIN_LICENSE = "GPL-3.0-or-later"
PLUGIN_TAGS = ["Utility"]
PLUGIN_DEPENDENCIES = ["spglib"]
PLUGIN_SUPPORTED_MOLEDITPY_VERSION = ">=5.0.0, <6.0.0"

_WINDOW_ID = "cell_editor"
_DOCK_OBJECT_NAME = "CellEditorDock"
_PANEL_WIDTH = 380

#: In a saved state: MoleditPy's molecule was only a display copy of the structure.
_DISPLAY_KEYS = ("bonds_hidden", "shown_supercell")

#: A project's saved editor state waiting for the panel (see project_state).
_pending_state = None


def _launch(context):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDockWidget

    from .window import CellEditorPanel

    existing = None
    try:
        existing = context.get_window(_WINDOW_ID)
    except Exception:
        existing = None
    if existing is not None:
        try:
            if existing.isVisible():
                existing.hide()
            else:
                existing.show()
                existing.raise_()
            return existing
        except Exception:
            existing = None

    panel = CellEditorPanel(context=context)
    _adopt_pending(context, panel)
    main_window = None
    try:
        main_window = context.get_main_window()
    except Exception:
        main_window = None
    if main_window is None or not hasattr(main_window, "addDockWidget"):
        try:
            context.register_window(_WINDOW_ID, panel)
        except Exception:
            pass
        panel.show()
        panel.set_active(True)
        return panel

    for dock in main_window.findChildren(QDockWidget, _DOCK_OBJECT_NAME):
        main_window.removeDockWidget(dock)
        dock.deleteLater()
    dock = QDockWidget("Cell Editor", main_window)
    dock.setObjectName(_DOCK_OBJECT_NAME)
    dock.setWidget(panel)
    main_window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
    try:
        main_window.resizeDocks([dock], [_PANEL_WIDTH], Qt.Orientation.Horizontal)
    except Exception:
        pass
    dock.visibilityChanged.connect(panel.set_active)
    try:
        context.register_window(_WINDOW_ID, dock)
    except Exception:
        pass
    dock.show()
    panel.set_active(dock.isVisible())
    return dock


def _panel_of(context):
    """The open CellEditorPanel, if any (the registered window may be its dock)."""
    try:
        window = context.get_window(_WINDOW_ID)
    except Exception:
        return None
    if window is None:
        return None
    inner = getattr(window, "widget", None)
    panel = inner() if callable(inner) else window
    return panel if hasattr(panel, "set_model") else None


def _adopt_pending(context, panel) -> None:
    """Give a new panel the saved model (space group included) when it still fits."""
    global _pending_state
    if _pending_state is None:
        return
    from . import project_state

    try:
        mol = context.current_molecule
    except Exception:
        mol = None
    kind, model = project_state.match(_pending_state, mol)
    _pending_state = None
    if kind == "full":
        panel.set_model(model, source_mol=mol)


def _save_state(context):
    from . import project_state

    panel = _panel_of(context)
    model = getattr(panel, "model", None) if panel is not None else None
    if model is not None and len(model):
        # MoleditPy has stored its molecule before it asks for this state. While
        # that is a display copy (no bonds, or a supercell), say so: the structure
        # itself is put back when the project is opened.
        return {**project_state.state_from_model(model), **panel.display_copy()}
    return _pending_state or {}


def _load_state(context, data) -> None:
    """Keep the record; match it once MoleditPy has restored the molecule.

    Load handlers run before the project's molecule is rebuilt, so the match
    waits for the event loop to finish the load.
    """
    global _pending_state
    _pending_state = data if isinstance(data, dict) and data else None
    if _pending_state is None:
        return
    try:
        from PySide6.QtCore import QTimer

        QTimer.singleShot(0, lambda: _apply_loaded_state(context))
    except Exception:
        _apply_loaded_state(context)


def _apply_loaded_state(context) -> None:
    global _pending_state
    if _pending_state is None:
        return
    from . import host, project_state

    try:
        mol = context.current_molecule
    except Exception:
        mol = None
    kind, model = project_state.match(_pending_state, mol)
    if kind is None:
        _pending_state = None
        return
    if kind == "full" and any(key in _pending_state for key in _DISPLAY_KEYS):
        mol = host.mol_from_model(model)
        context.current_molecule = mol
        _pending_state = {k: v for k, v in _pending_state.items() if k not in _DISPLAY_KEYS}
    try:
        mol.SetProp(host.CELL_PROPERTY, host.cell_property_value(model.cell, model.pbc))
    except Exception:
        pass
    panel = _panel_of(context)
    if kind == "full" and panel is None:
        return  # the panel takes the model, space group included, when opened
    _pending_state = None
    if panel is not None:
        if kind == "full":
            panel.set_model(model, source_mol=mol)
        else:
            panel.set_model(host.model_from_mol(mol), source_mol=mol)


def _reset_state(context) -> None:
    """File > New: forget the saved state and the panel's structure."""
    global _pending_state
    _pending_state = None
    panel = _panel_of(context)
    if panel is not None:
        panel.forget_structure()


def run_plugin(context):
    return _launch(context)


def initialize(context):
    launch = lambda: _launch(context)  # noqa: E731
    try:
        context.add_menu_action("3D Edit/Cell Editor...", launch)
    except Exception:
        pass
    for register, handler in (
        ("register_save_handler", lambda: _save_state(context)),
        ("register_load_handler", lambda data: _load_state(context, data)),
        ("register_document_reset_handler", lambda: _reset_state(context)),
    ):
        hook = getattr(context, register, None)
        if callable(hook):
            try:
                hook(handler)
            except Exception:
                pass
