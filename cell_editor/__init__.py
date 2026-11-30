"""Cell Editor plugin for MoleditPy.

Opens a crystal cell editor for the current molecule: cell parameters,
space-group symmetry with an asymmetric-unit model, symmetry operations
and elements, supercell display, and direct atom dragging in the 3D view.
Applying the editor hands the generated full cell back to the host with
the cell recorded in the ``moleditpy_cell`` property.
"""

PLUGIN_NAME = "Cell Editor"
PLUGIN_VERSION = "0.0.1"
PLUGIN_AUTHOR = "HiroYokoyama"
PLUGIN_DESCRIPTION = (
    "Edit the current molecule as a crystal: cell parameters, space-group "
    "symmetry, symmetry operations and elements, and direct atom dragging."
)
PLUGIN_LICENSE = "GPL-3.0-or-later"
PLUGIN_TAGS = ["Structure", "Utility"]
PLUGIN_DEPENDENCIES = ["spglib"]

_WINDOW_ID = "cell_editor"


def _launch(context):
    from .window import CellEditorWindow

    existing = None
    try:
        existing = context.get_window(_WINDOW_ID)
    except Exception:
        existing = None
    if existing is not None:
        try:
            existing.show()
            existing.raise_()
            existing.activateWindow()
            return existing
        except Exception:
            pass
    parent = None
    try:
        parent = context.get_main_window()
    except Exception:
        parent = None
    window = CellEditorWindow(context=context, parent=parent)
    try:
        context.register_window(_WINDOW_ID, window)
    except Exception:
        pass
    window.show()
    return window


def run_plugin(context):
    return _launch(context)


def initialize(context):
    launch = lambda: _launch(context)  # noqa: E731
    try:
        context.add_menu_action("3D Edit/Cell Editor...", launch)
    except Exception:
        pass
