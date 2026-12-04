"""Constants and workflow styles for the main window."""

from __future__ import annotations

import logging



logger = logging.getLogger("keychain_generator.app")


DEFAULT_TEMPLATE = "Snapmaker U1.3mf"

# Background-removal models for the dropdown: display name -> rembg model name
MODELS = [
    ("ISNet Anime", "isnet-anime"),
    ("ISNet General", "isnet-general-use"),
    ("BiRefNet General", "birefnet-general"),
]
DEFAULT_MODEL = "isnet-anime"
# Dropdown entry for the model-free corner flood fill (REQUIREMENTS §3);
# used both as the combo item data and as State.method for flood states
FLOOD_METHOD = "flood-fill"
FLOOD_LABEL = "Flood Fill (no model)"
DEFAULT_TOLERANCE = 15  # flood-fill tolerance slider (0-100 scale)
DEFAULT_NOZZLES = 4  # printer nozzles / toolheads (Snapmaker U1)
DEFAULT_DETECT_COLORS = DEFAULT_NOZZLES  # colours to autodetect = toolheads
DEFAULT_NOZZLE_MM = 0.40  # nozzle diameter
DEFAULT_HEIGHT_MM = 50.0  # keychain height (width auto from aspect)
DEFAULT_THICKNESS_MM = 1.0  # colour layer thickness (sits on the backing)
DEFAULT_PIECE_TOLERANCE_MM = 0.05  # clearance per side for pieces on extra beds
RING_OD_WIDTH_DIVISOR = 4.0  # default ring OD = keychain width / this
RING_WALL_MM = 2.0  # default ring band per side: ID = OD - 2 * wall
DEFAULT_BACKING_MM = 3.0
MAX_HISTORY = 10  # keep the last 10 actions for undo

# Workflow-stage group borders: grey while incomplete, green once the
# stage's final step is done (REQUIREMENTS §2)
STAGE_STYLE = (
    "QGroupBox { border: 1px solid #8a8a8a; border-radius: 6px;"
    " margin-top: 16px; font-weight: bold; }"
    " QGroupBox::title { subcontrol-origin: margin; left: 10px;"
    " padding: 0 3px; }"
)
STAGE_DONE_STYLE = (
    "QGroupBox { border: 2px solid #2e9e4f; border-radius: 6px;"
    " margin-top: 16px; font-weight: bold; }"
    " QGroupBox::title { subcontrol-origin: margin; left: 10px;"
    " padding: 0 3px; }"
)
STAGE_COLUMN_WIDTH = 300  # control columns are fixed-width and scrollable
