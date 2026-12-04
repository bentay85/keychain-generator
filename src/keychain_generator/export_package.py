"""3MF zip package: template surgery, project settings, writing and verification."""

from __future__ import annotations

import copy
import json
import logging
import os
import tempfile
import xml.etree.ElementTree as ET
import io
import zipfile

from PIL import Image

logger = logging.getLogger("keychain_generator.export3mf")
from .export_constants import (
    MODEL_ENTRY,
    PARTS_ENTRY,
    PROJECT_ENTRY,
    SUBMODEL_ENTRY,
    SUBMODEL_RELS_ENTRY,
    _NS_MODEL,
    _NS_P,
    _NS_RELS,
)
from .export_thumbnails import _thumbnail_replacements
from .export_types import KeychainModel
from .export_xml import (
    _model_xml,
    _parts_xml,
    _rels_xml,
)


# ---------------- 3MF project zip surgery ----------------
# Layout mirrors what Snapmaker Orca itself writes (studied from
# ref/Cubes.3mf and ref/multi plate.3mf, saved by Snapmaker_Orca-2.4.1):
#   - 3D/3dmodel.model: one logical object per bed with <components> whose
#     <component p:path objectid p:UUID> point into the sub-model file;
#     one <build><item> per bed, on a grid whose column count depends on the
#     number of beds (see bed_columns): column * (bed width + gap) to the
#     right, row * (bed depth + gap) down
#   - 3D/Objects/<name>.model: the actual volume meshes (objects id 1..N)
#   - 3D/_rels/3dmodel.model.rels: relationships for the sub-model files
#   - Metadata/model_settings.config: <object> block per bed with
#     <part subtype="normal_part"> carrying per-part <metadata key=
#     "extruder">; one <plate> block per bed (extra plates copy the
#     template plate but drop the thumbnail metadata); <assemble_item> per bed
#   - Volume ids are 1..N; the logical object ids follow (N+1...); part ids
#     run across all objects (as Orca numbers them).


def _bed_info(project_txt: str) -> tuple[float, float, float, float]:
    """Centre, width and depth of the printable area defined by the template."""
    try:
        cfg = json.loads(project_txt)
        area = cfg.get("printable_area", [])
        xs, ys = [], []
        for corner in area:
            x, y = corner.split("x")
            xs.append(float(x))
            ys.append(float(y))
        if xs and ys:
            return (
                (min(xs) + max(xs)) / 2.0,
                (min(ys) + max(ys)) / 2.0,
                max(xs) - min(xs),
                max(ys) - min(ys),
            )
    except Exception:
        logger.warning("export3mf: could not parse printable_area, using (135, 136, 270)")
    return 135.0, 136.0, 270.0, 270.0  # Snapmaker U1 fallback


# Arrays in project_settings.config whose length happens to equal the
# template's filament slot count but are NOT per-filament settings — they
# must never be touched by the per-filament sync below.
_NOT_FILAMENT_ARRAYS = {"printable_area"}


def _sync_project_filaments(project_txt: str, palette) -> tuple[str, int]:
    """Synchronise every per-filament array in project_settings.config.

    Every per-filament array — profile name (filament_settings_id),
    filament_ids, type, temperatures, flows, speeds, retraction, ... —
    must carry one entry per filament slot, not just filament_colour: the
    palette may be longer than the template's slot list (extra colours
    print on their own beds), and Orca then invents a project profile for
    the extra slots (seen on sonic.3mf: colour 5 red showed profile
    "(sonic.3mf)" because only filament_colour had 5 entries).

    All per-filament arrays are set to the **first filament's value**
    (the profile the user saved in the template), extended to the slot
    count; filament_colour / filament_multi_colors instead carry the
    palette colours, so slots beyond the printer's nozzle count still
    resolve to the correct colour. Returns (new_text, slots).
    """
    cfg = json.loads(project_txt)
    colour = cfg.get("filament_colour")
    if not isinstance(colour, list) or not colour:
        raise RuntimeError("template project settings has no filament_colour entry")
    colours = [f"#{r:02X}{g:02X}{b:02X}" for r, g, b in palette]
    old_slots = len(colour)
    new_slots = max(old_slots, len(colours))
    if new_slots > old_slots:
        logger.info(
            "export3mf: extending filament slots from %d to %d",
            old_slots,
            new_slots,
        )
    merged_colours = colours + colour[len(colours) :]  # keep template extras
    cfg["filament_colour"] = merged_colours
    if isinstance(cfg.get("filament_multi_colors"), list):
        cfg["filament_multi_colors"] = merged_colours
    synced = 0
    for key, value in cfg.items():
        if key in ("filament_colour", "filament_multi_colors"):
            continue
        if key in _NOT_FILAMENT_ARRAYS:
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



def write_3mf(template_path, out_path, model: KeychainModel, palette, progress_cb=None) -> None:
    """Write the output 3MF from the template, replacing/adding five entries
    and the colour thumbnails. progress_cb(done, total=100, stage) may raise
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
    project_new, slots = _sync_project_filaments(project_txt, palette)
    json.loads(project_new)  # must still parse
    bx, by, bed_w, bed_h = _bed_info(project_new)
    bed = (bx, by)
    logger.info(
        "export3mf: %d palette color(s) into %d filament slots, bed center "
        "(%.1f, %.1f) width %.1f, %d bed(s)",
        len(palette),
        slots,
        bx,
        by,
        bed_w,
        len(model.pieces),
    )

    model_bytes, submodel_bytes, logical_ids = _model_xml(model, bed, bed_w, bed_h)
    replacements = {
        MODEL_ENTRY: model_bytes,
        PARTS_ENTRY: _parts_xml(payload[PARTS_ENTRY], model, logical_ids, slots),
        PROJECT_ENTRY: project_new.encode("utf-8", "surrogateescape"),
    }
    extras = {SUBMODEL_ENTRY: submodel_bytes, SUBMODEL_RELS_ENTRY: _rels_xml()}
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
        _verify(tmp_path, palette, model.part_count, len(model.pieces), thumb_sizes)
        _p(95, "save")
        os.replace(tmp_path, out_path)
    except BaseException:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise
    logger.info("export3mf: saved %s", out_path)


def _write_zip(path, infos, payload, replacements, extras) -> None:
    # Same entry order and per-entry compression as the template; the two new
    # sub-model entries go right after 3D/3dmodel.model (as Orca orders them).
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in infos:
            data = replacements.get(info.filename, payload[info.filename])
            new_info = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            new_info.compress_type = info.compress_type
            new_info.external_attr = info.external_attr
            zout.writestr(new_info, data)
            if info.filename == MODEL_ENTRY:
                for name in (SUBMODEL_RELS_ENTRY, SUBMODEL_ENTRY):
                    ni = zipfile.ZipInfo(name, date_time=info.date_time)
                    ni.compress_type = info.compress_type
                    ni.external_attr = info.external_attr
                    zout.writestr(ni, extras[name])


def _verify(out_path, palette, n_parts: int, n_beds: int, thumb_sizes=None) -> None:
    """Post-write checks (REQUIREMENTS.md §8 step 11)."""
    with zipfile.ZipFile(out_path) as zf:
        names = zf.namelist()
        model_bytes = zf.read(MODEL_ENTRY)
        sub_bytes = zf.read(SUBMODEL_ENTRY)
        rels_bytes = zf.read(SUBMODEL_RELS_ENTRY)
        parts_bytes = zf.read(PARTS_ENTRY)
        project_bytes = zf.read(PROJECT_ENTRY)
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
    want = [f"#{r:02X}{g:02X}{b:02X}" for r, g, b in palette]
    n = len(want)
    got = project["filament_colour"][:n]
    if got != want:
        raise RuntimeError(f"filament colours not in place: {got} != {want}")
    # profile sync (REQUIREMENTS §8): the per-filament profile arrays must
    # cover every palette slot and carry the first filament's values
    for key in ("filament_settings_id", "filament_ids", "filament_type"):
        value = project.get(key)
        if not isinstance(value, list) or len(value) < n:
            raise RuntimeError(f"per-filament array {key} shorter than the palette")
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
    if len(items) != n_beds:
        raise RuntimeError(f"expected {n_beds} build items, found {len(items)}")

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
    if len(extruders) != n_parts:
        raise RuntimeError("some parts have no extruder assignment")
    # single-part bed objects take their colour from the OBJECT-level
    # extruder (Orca erases the part value on import), so it must carry the
    # part's palette slot, not 0 (REQUIREMENTS §8)
    for obj in proot.findall("object"):
        obj_parts = obj.findall("part")
        if len(obj_parts) != 1:
            continue
        obj_ex = [
            m.get("value")
            for m in obj.findall("metadata")
            if m.get("key") == "extruder"
        ]
        part_ex = [
            m.get("value")
            for m in obj_parts[0].findall("metadata")
            if m.get("key") == "extruder"
        ]
        if part_ex and obj_ex != part_ex:
            raise RuntimeError(
                f"single-part object {obj.get('id')} has object extruder "
                f"{obj_ex}, must match the part extruder {part_ex}"
            )
    if len(proot.findall("plate")) != n_beds:
        raise RuntimeError(
            f"part settings has {len(proot.findall('plate'))} plates, expected {n_beds}"
        )
    if len(proot.findall("plate/model_instance")) != n_beds:
        raise RuntimeError("one plate model_instance per bed required")
    for pb in proot.findall("plate"):
        maps = [
            md.get("value", "")
            for md in pb.findall("metadata")
            if md.get("key") == "filament_maps"
        ]
        if not maps or len(maps[0].split()) < n:
            raise RuntimeError(
                "plate filament_maps must cover every palette slot "
                "(slots beyond the nozzle count need a nozzle mapping)"
            )
    if len(proot.findall("assemble/assemble_item")) != n_beds:
        raise RuntimeError("one assemble_item per bed required")
    logger.info(
        "export3mf: verified %s: %d entries, xml/json parse ok, palette ok, "
        "%d beds, %d volume objects / %d verts / %d triangles, extruders=%s",
        out_path,
        len(names),
        n_beds,
        len(vols),
        verts,
        tris,
        extruders,
    )
