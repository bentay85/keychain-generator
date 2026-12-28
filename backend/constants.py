"""Constants of the app: its models and default settings."""

from __future__ import annotations

import logging

logger = logging.getLogger("keychain_generator.app")


DEFAULT_TEMPLATE = "Snapmaker U1.3mf"

# BiRefNet General Lite in half precision: the same cut-outs as in full
# precision, with half the graphics memory. Files of a model: name, address,
# bytes, sha256. The setup page downloads the same ones (frontend/build.py).
BIREFNET_FP16 = "birefnet-general-lite-fp16"
BIREFNET_FILES = [(
    BIREFNET_FP16 + ".onnx",
    "https://huggingface.co/onnx-community/BiRefNet_lite-ONNX/resolve/"
    "de15b22ba131738a16dff04aab8bdf8dc32e3ac1/onnx/model_fp16.onnx",
    114538221,
    "d39b897ceb16ae654c1731f3dba0cf9b368d9cae74b5a57459b455cc8bfec402",
)]
# Click-to-select (clickselect.py)
SELECT_MODEL = "sam2.1-small-fp16"
_SAM_URL = (
    "https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX/resolve/"
    "e0218acf80c8609ba2c7e53ef9666927653193fa/onnx/"
)
SELECT_FILES = [
    (name, _SAM_URL + name, size, sha256)
    for name, size, sha256 in (
        ("vision_encoder_fp16.onnx", 422501,
         "f236074c31a7ba9d1e00362e8c29cb95bf9dcdd61e208048493902878d9dc4db"),
        ("vision_encoder_fp16.onnx_data", 81182784,
         "557e013522bace72a6b8441f66747f1c4b2a237d1e3c86f84dba86b6d814ec1f"),
        ("prompt_encoder_mask_decoder_fp16.onnx", 229799,
         "b36b0f515864220402b18054e37f236e7ef33486a7716fb45d0df17c64332392"),
        ("prompt_encoder_mask_decoder_fp16.onnx_data", 10454016,
         "33fc89eb7fb87fd638c7232a5bb6f8a1743bd4eee1a4aadca88a141f5b35945f"),
    )
]
# Background-removal models for the dropdown: display name -> model name
MODELS = [
    ("BiRefNet General Lite", BIREFNET_FP16),
]
DEFAULT_MODEL = BIREFNET_FP16
# Dropdown entry for the model-free corner flood fill (REQUIREMENTS §3);
# used both as the combo item data and as State.method for flood states
FLOOD_METHOD = "flood-fill"
# State.method of a cut-out made from the picture's own transparency
ALPHA_METHOD = "image-transparency"
ALPHA_LABEL = "Transparency from image"
EDITED_METHOD = "edited"  # ... made or changed with the brushes
FLOOD_LABEL = "Flood Fill (no model)"
DEFAULT_TOLERANCE = 15  # flood-fill tolerance slider (0-100 scale)
DEFAULT_NOZZLES = 4  # printer nozzles / toolheads (Snapmaker U1)
DEFAULT_DETECT_COLORS = DEFAULT_NOZZLES  # colours to autodetect = toolheads
DEFAULT_NOZZLE_MM = 0.40  # nozzle diameter
DEFAULT_HEIGHT_MM = 70.0  # keychain height (width auto from aspect)
DEFAULT_THICKNESS_MM = 1.0  # colour layer thickness (sits on the backing)
DEFAULT_RAISED_MM = 0.6  # how far a raised colour stands out: three layers
DEFAULT_EDGE = "fillet"  # or "bevel": both edges of the outline
DEFAULT_EDGE_MM = 0.5
# Key ring tab defaults: a fraction of the keychain width within these limits,
# and a hole that leaves a wall
TAB_WIDTH_FRACTION = 0.175
TAB_WIDTH_MM = (5.6, 9.8)
TAB_HOLE_FRACTION = 0.6  # hole diameter / tab width
DEFAULT_TAB_FILLET_MM = 0.5  # where the tab joins the keychain
CRUMB_MM2 = 1.0  # loose parts up to this size are removed without asking
DEFAULT_BACKING_MM = 3.0
MAX_HISTORY = 200  # undo steps; most are only a setting
MAX_HISTORY_BYTES = 1_000_000_000  # ... and what their pictures may take together
MERGE_SECONDS = 1.0  # quick changes of one setting (arrows, a drag) are one undo step
