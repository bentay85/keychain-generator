"""3MF zip package: template surgery, project settings, writing and verification."""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import tempfile
import xml.etree.ElementTree as ET
import io
import zipfile

from PIL import Image

from .export_constants import (
    MODEL_ENTRY,
    PAUSE_ENTRY,
    PAUSE_GCODE,
    PARTS_ENTRY,
    PROJECT_ENTRY,
    SUBMODEL_ENTRY,
    SUBMODEL_RELS_ENTRY,
    _NS_MODEL,
    _NS_P,
    _NS_RELS,
)
from .export_thumbnails import _thumbnail_replacements
from .export_types import KeychainModel, Layers, Printer
from .export_xml import (
    _model_xml,
    _parts_xml,
    _pause_xml,
    _rels_xml,
)

logger = logging.getLogger("keychain_generator.export3mf")


# ---------------- 3MF project zip surgery ----------------
# Layout mirrors what Snapmaker Orca itself writes:
#   - 3D/3dmodel.model: one object with <components> whose
#     <component p:path objectid p:UUID> point into the sub-model file, and
#     one <build><item>
#   - 3D/Objects/<name>.model: the actual volume meshes (objects id 1..N)
#   - 3D/_rels/3dmodel.model.rels: relationships for the sub-model files
#   - Metadata/model_settings.config: the <object> block with one
#     <part subtype="normal_part"> per volume, carrying its extruder
#   - Metadata/custom_gcode_per_layer.xml: the pauses, if there are any


def template_layers(template_path) -> Layers:
    """The layer heights that the template prints with."""
    with zipfile.ZipFile(template_path) as z:
        cfg = json.loads(z.read(PROJECT_ENTRY).decode("utf-8", "surrogateescape"))
    try:
        height = float(cfg["layer_height"])
        first = float(cfg.get("initial_layer_print_height") or height)
        if height <= 0 or first <= 0:
            raise ValueError("no height")
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"the template has no usable layer height ({exc})") from exc
    return Layers(first, height)


def template_printer(template_path) -> Printer:
    """The printer that the template is for. Raises RuntimeError if the file
    does not say."""
    try:
        with zipfile.ZipFile(template_path) as z:
            cfg = json.loads(z.read(PROJECT_ENTRY).decode("utf-8", "surrogateescape"))
        nozzles = cfg["nozzle_diameter"]
        nozzles = [float(n) for n in (nozzles if isinstance(nozzles, list) else [nozzles])]
        corners = [[float(v) for v in corner.split("x")] for corner in cfg["printable_area"]]
        xs, ys = zip(*corners)
        bed = max(xs) - min(xs), max(ys) - min(ys)
        if not nozzles or min(nozzles) <= 0 or min(bed) <= 0:
            raise ValueError("empty")
    except (OSError, zipfile.BadZipFile, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise RuntimeError(
            "This file does not say which printer it is for. Save it in Snapmaker Orca "
            "as a project (.3mf) and use that."
        ) from exc
    # with nozzles of several sizes, the widest one decides what is too thin
    return Printer(str(cfg.get("printer_model") or "Printer"), len(nozzles), max(nozzles), bed)


def _bed_centre(project_txt: str) -> tuple[float, float]:
    """Centre of the printable area defined by the template."""
    try:
        cfg = json.loads(project_txt)
        area = cfg.get("printable_area", [])
        xs, ys = [], []
        for corner in area:
            x, y = corner.split("x")
            xs.append(float(x))
            ys.append(float(y))
        if xs and ys:
            return (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0
    except Exception:
        logger.warning("export3mf: could not parse printable_area, using (135, 136)")
    return 135.0, 136.0  # Snapmaker U1 fallback


# Keys of project_settings.config that hold one entry per FILAMENT slot but
# do not start with "filament_" (temperatures, fan and cooling profile,
# pressure advance, ...). Everything else of the same length is printer /
# per-extruder data (nozzle_diameter, extruder_offset, retraction_*, z_hop,
# wipe, layer-height limits, ...): it belongs to the physical toolheads, so
# it is left exactly as the template has it.
_PER_FILAMENT_KEYS = frozenset(
    {
        "activate_air_filtration",
        "activate_chamber_temp_control",
        "adaptive_pressure_advance",
        "adaptive_pressure_advance_bridges",
        "adaptive_pressure_advance_model",
        "adaptive_pressure_advance_overhangs",
        "additional_cooling_fan_speed",
        "chamber_temperature",
        "close_fan_the_first_x_layers",
        "complete_print_exhaust_fan_speed",
        "cool_plate_temp",
        "cool_plate_temp_initial_layer",
        "default_filament_colour",
        "dont_slow_down_outer_wall",
        "during_print_exhaust_fan_speed",
        "enable_overhang_bridge_fan",
        "enable_pressure_advance",
        "eng_plate_temp",
        "eng_plate_temp_initial_layer",
        "fan_cooling_layer_time",
        "fan_max_speed",
        "fan_min_speed",
        "full_fan_speed_layer",
        "graphic_effect_plate_temp",
        "graphic_effect_plate_temp_initial_layer",
        "hot_plate_temp",
        "hot_plate_temp_initial_layer",
        "idle_temperature",
        "internal_bridge_fan_speed",
        "ironing_fan_speed",
        "nozzle_temperature",
        "nozzle_temperature_initial_layer",
        "nozzle_temperature_range_high",
        "nozzle_temperature_range_low",
        "overhang_fan_speed",
        "overhang_fan_threshold",
        "pellet_flow_coefficient",
        "pressure_advance",
        "reduce_fan_stop_start_freq",
        "required_nozzle_HRC",
        "slow_down_for_layer_cooling",
        "slow_down_layer_time",
        "slow_down_min_speed",
        "supertack_plate_temp",
        "supertack_plate_temp_initial_layer",
        "support_material_interface_fan_speed",
        "temperature_vitrification",
        "textured_cool_plate_temp",
        "textured_cool_plate_temp_initial_layer",
        "textured_plate_temp",
        "textured_plate_temp_initial_layer",
    }
)


def _is_per_filament(key: str) -> bool:
    return key.startswith("filament_") or key in _PER_FILAMENT_KEYS


def _sync_project_filaments(project_txt: str, filaments, toolheads: int = 0) -> tuple[str, int]:
    """Synchronise every per-filament array in project_settings.config.

    Every per-filament array — profile name (filament_settings_id),
    filament_ids, type, temperatures, flows, speeds, retraction, ... —
    must carry one entry per filament slot, not just filament_colour: the
    printer may have more toolheads than the template has slots, and Orca
    otherwise invents a project profile for the extra ones.

    Only per-filament arrays are touched (see _is_per_filament); printer /
    per-extruder arrays keep the template's values and length.

    All per-filament arrays are set to the **first filament's value**
    (the profile the user saved in the template), extended to the slot
    count; filament_colour / filament_multi_colors instead carry the
    colours that are loaded at the start. A printer with one toolhead has
    one filament: the template's others are taken out. Returns (new_text,
    slots).
    """
    cfg = json.loads(project_txt)
    colour = cfg.get("filament_colour")
    if not isinstance(colour, list) or not colour:
        raise RuntimeError("template project settings has no filament_colour entry")
    colours = [f"#{r:02X}{g:02X}{b:02X}" for r, g, b in filaments]
    old_slots = len(colour)
    new_slots = 1 if toolheads == 1 else max(old_slots, len(colours))
    if new_slots > old_slots:
        logger.info(
            "export3mf: extending filament slots from %d to %d",
            old_slots,
            new_slots,
        )
    merged_colours = (colours + colour[len(colours) :])[:new_slots]  # keep template extras
    cfg["filament_colour"] = merged_colours
    if isinstance(cfg.get("filament_multi_colors"), list):
        cfg["filament_multi_colors"] = merged_colours
    if new_slots < old_slots:
        _leave_one_filament(cfg, old_slots)
    synced = 0
    for key, value in cfg.items():
        if key in ("filament_colour", "filament_multi_colors"):
            continue
        if not _is_per_filament(key):
            continue
        if isinstance(value, list) and len(value) == old_slots and value:
            cfg[key] = [copy.deepcopy(value[0]) for _ in range(new_slots)]
            synced += 1
    logger.info(
        "export3mf: synchronised %d per-filament arrays to the first "
        "filament profile across %d slots",
        synced,
        new_slots,
    )
    return json.dumps(cfg, indent=4, ensure_ascii=False), new_slots


def _leave_one_filament(cfg: dict, old_slots: int) -> None:
    """Shorten the settings that hold more than one entry per filament."""
    for key, per_slot in (("flush_volumes_matrix", 1), ("flush_volumes_vector", 2)):
        if isinstance(cfg.get(key), list) and len(cfg[key]) > per_slot:
            cfg[key] = cfg[key][:per_slot]
    # what differs from the system profiles: process, each filament, printer
    for key in ("different_settings_to_system", "inherits_group"):
        value = cfg.get(key)
        if isinstance(value, list) and len(value) == old_slots + 2:
            cfg[key] = [value[0], value[1], value[-1]]


def write_3mf(template_path, out_path, model: KeychainModel, progress_cb=None) -> None:
    """Write the output 3MF from the template, replacing its model, colours
    and thumbnails. progress_cb(done, total=100, stage) may raise
    Cancelled; no partial file is left behind in that case."""

    def _p(done: int, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(done, 100, stage)

    with zipfile.ZipFile(template_path) as zin:
        infos = zin.infolist()
        payload = {info.filename: zin.read(info.filename) for info in infos}
    for entry in (MODEL_ENTRY, PARTS_ENTRY, PROJECT_ENTRY):
        if entry not in payload:
            raise RuntimeError(f"template is missing {entry}")

    project_txt = payload[PROJECT_ENTRY].decode("utf-8", "surrogateescape")
    project_new, slots = _sync_project_filaments(project_txt, model.filaments, model.toolheads)
    json.loads(project_new)  # must still parse
    bed = _bed_centre(project_new)
    model_bytes, submodel_bytes = _model_xml(model, bed)
    replacements = {
        MODEL_ENTRY: model_bytes,
        PARTS_ENTRY: _parts_xml(payload[PARTS_ENTRY], model, slots),
        PROJECT_ENTRY: project_new.encode("utf-8", "surrogateescape"),
    }
    extras = {SUBMODEL_RELS_ENTRY: _rels_xml(), SUBMODEL_ENTRY: submodel_bytes}
    if model.pauses:
        extras[PAUSE_ENTRY] = _pause_xml(model)
    thumbs = _thumbnail_replacements(payload, model)
    replacements.update(thumbs)
    thumb_sizes = {n: Image.open(io.BytesIO(b)).size for n, b in thumbs.items()}

    # Written to a temporary file beside the target and verified first, then
    # moved into place: a failed write/verification never leaves a broken
    # 3MF behind or destroys a previously saved one.
    out_path = os.fspath(out_path)
    fd, tmp_path = tempfile.mkstemp(
        suffix=".3mf.tmp", dir=os.path.dirname(os.path.abspath(out_path))
    )
    os.close(fd)
    try:
        _p(10, "write")
        _write_zip(tmp_path, infos, payload, replacements, extras)
        _p(70, "verify")
        _verify(tmp_path, model, thumb_sizes)
        _p(95, "save")
        os.replace(tmp_path, out_path)
    except BaseException:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise
    logger.info("export3mf: saved %s", out_path)


# files of the second and further plates of a template: the output has one plate
_OTHER_PLATE = re.compile(r"^Metadata/(plate|plate_no_light|top|pick)_(?!1[_.])\d+[_.]")


def _write_zip(path, infos, payload, replacements, extras) -> None:
    # Same entry order and per-entry compression as the template; the new
    # entries go right after 3D/3dmodel.model (as Orca orders them). A model or
    # pauses that the template has of its own are left out.
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zout:

        def write(name: str, data: bytes, like: zipfile.ZipInfo) -> None:
            info = zipfile.ZipInfo(name, date_time=like.date_time)
            info.compress_type = like.compress_type
            info.external_attr = like.external_attr
            zout.writestr(info, data)

        for info in infos:
            name = info.filename
            if name in (SUBMODEL_RELS_ENTRY, PAUSE_ENTRY) or name.startswith("3D/Objects/"):
                continue
            if _OTHER_PLATE.match(name):
                continue
            write(name, replacements.get(name, payload[name]), info)
            if name == MODEL_ENTRY:
                for extra, data in extras.items():
                    write(extra, data, info)


def _verify(out_path, model: KeychainModel, thumb_sizes=None) -> None:
    """Post-write checks: the file says what the model says."""
    n_parts = len(model.parts)
    with zipfile.ZipFile(out_path) as zf:
        names = zf.namelist()
        model_bytes = zf.read(MODEL_ENTRY)
        sub_bytes = zf.read(SUBMODEL_ENTRY)
        rels_bytes = zf.read(SUBMODEL_RELS_ENTRY)
        parts_bytes = zf.read(PARTS_ENTRY)
        project_bytes = zf.read(PROJECT_ENTRY)
        pauses = zf.read(PAUSE_ENTRY) if PAUSE_ENTRY in names else None
        thumb_data = {n: zf.read(n) for n in (thumb_sizes or {})}
    for name, size in (thumb_sizes or {}).items():
        try:
            img = Image.open(io.BytesIO(thumb_data[name]))
            img.verify()
        except Exception as exc:
            raise RuntimeError(f"thumbnail {name} is not a valid PNG: {exc}") from exc
        if img.format != "PNG" or img.size != tuple(size):
            raise RuntimeError(
                f"thumbnail {name} is {img.format} {img.size}, expected PNG {tuple(size)}"
            )
    for blob in (model_bytes, sub_bytes, rels_bytes, parts_bytes):
        ET.fromstring(blob)
    project = json.loads(project_bytes.decode("utf-8", "surrogateescape"))
    want = [f"#{r:02X}{g:02X}{b:02X}" for r, g, b in model.filaments]
    n = len(want)
    got = project["filament_colour"]
    got = got if model.toolheads == 1 else got[:n]
    if got != want:
        raise RuntimeError(f"filament colours not in place: {got} != {want}")
    # the per-filament profile arrays must cover every toolhead
    # and carry the first filament's values
    for key in ("filament_settings_id", "filament_ids", "filament_type"):
        value = project.get(key)
        if not isinstance(value, list) or len(value) < n:
            raise RuntimeError(f"per-filament array {key} shorter than the filaments")
        if value[:n] != [value[0]] * n:
            raise RuntimeError(
                f"per-filament array {key} not synced to the first filament"
            )
    multi = project.get("filament_multi_colors")
    if isinstance(multi, list) and multi[:n] != want:
        raise RuntimeError(
            f"filament_multi_colors not in place: {multi[:n]} != {want}"
        )

    ns = {"m": _NS_MODEL, "p": _NS_P}
    subroot = ET.fromstring(sub_bytes)
    vols = subroot.findall("m:resources/m:object", ns)
    tris = sum(len(o.findall("m:mesh/m:triangles/m:triangle", ns)) for o in vols)
    verts = sum(len(o.findall("m:mesh/m:vertices/m:vertex", ns)) for o in vols)
    if len(vols) != n_parts or tris == 0:
        raise RuntimeError(
            f"sub-model has {len(vols)} objects / {tris} triangles, "
            f"expected {n_parts} parts"
        )

    mroot = ET.fromstring(model_bytes)
    comps = mroot.findall("m:resources/m:object/m:components/m:component", ns)
    if len(comps) != n_parts:
        raise RuntimeError(f"main model has {len(comps)} components")
    for c in comps:
        target = c.get(f"{{{_NS_P}}}path", "").lstrip("/")
        if target not in names:
            raise RuntimeError(f"component path {target!r} missing from zip")
    items = mroot.findall("m:build/m:item", ns)
    if len(items) != 1:
        raise RuntimeError(f"expected one build item, found {len(items)}")

    relroot = ET.fromstring(rels_bytes)
    rels = relroot.findall(
        f"{{{_NS_RELS}}}Relationship"
    )
    if not any(r.get("Target", "").lstrip("/") == SUBMODEL_ENTRY for r in rels):
        raise RuntimeError("sub-model relationship missing")

    proot = ET.fromstring(parts_bytes)
    parts = proot.findall("object/part")
    if len(parts) != n_parts:
        raise RuntimeError(
            f"part settings has {len(parts)} parts, expected {n_parts}"
        )
    extruders = [
        m.get("value")
        for p in parts
        for m in p.findall("metadata")
        if m.get("key") == "extruder"
    ]
    if extruders != [str(p.slot + 1) for p in model.parts]:
        raise RuntimeError(f"wrong extruders: {extruders}")
    if len(proot.findall("plate/model_instance")) != 1:
        raise RuntimeError("one plate model_instance required")
    if len(proot.findall("assemble/assemble_item")) != 1:
        raise RuntimeError("one assemble_item required")
    found = [] if pauses is None else [
        float(e.get("top_z")) for e in ET.fromstring(pauses).findall("plate/layer")
        if e.get("type") == "1" and e.get("gcode") == PAUSE_GCODE
    ]
    if [round(z, 4) for z in found] != [round(p.top_z, 4) for p in model.pauses]:
        raise RuntimeError(f"wrong pauses: {found}")
    for pb in proot.findall("plate"):
        maps = [
            md.get("value", "")
            for md in pb.findall("metadata")
            if md.get("key") == "filament_maps"
        ]
        if not maps or len(maps[0].split()) < n:
            raise RuntimeError(
                "plate filament_maps must cover every filament slot"
            )
    logger.info(
        "export3mf: verified %s: %d entries, %d solids / %d verts / %d triangles, "
        "extruders %s, pauses at %s mm",
        out_path,
        len(names),
        len(vols),
        verts,
        tris,
        extruders,
        found,
    )
