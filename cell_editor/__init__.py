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
PLUGIN_VERSION = "0.1.1"
PLUGIN_AUTHOR = "HiroYokoyama"
PLUGIN_DESCRIPTION = (
    "Edit the current molecule as a crystal: cell parameters, space-group "
    "symmetry, symmetry operations and elements, and direct atom dragging."
)
PLUGIN_LICENSE = "GPL-3.0-or-later"
PLUGIN_TAGS = ["Structure", "Utility"]
PLUGIN_DEPENDENCIES = ["spglib"]
PLUGIN_SUPPORTED_MOLEDITPY_VERSION = ">=5.0.0, <6.0.0"

_WINDOW_ID = "cell_editor"
_DOCK_OBJECT_NAME = "CellEditorDock"
_PANEL_WIDTH = 380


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


def run_plugin(context):
    return _launch(context)


def initialize(context):
    launch = lambda: _launch(context)  # noqa: E731
    try:
        context.add_menu_action("3D Edit/Cell Editor...", launch)
    except Exception:
        pass
