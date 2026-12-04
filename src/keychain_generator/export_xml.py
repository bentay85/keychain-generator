"""XML for the 3MF model, relationships and parts."""

from __future__ import annotations

import copy
import logging
import math
import uuid as uuidlib
import xml.etree.ElementTree as ET


logger = logging.getLogger("keychain_generator.export3mf")
from .export_constants import (
    BED_GAP_MM,
    SUBMODEL_PATH,
    _NS_MODEL,
    _NS_P,
    _NS_RELS,
    _TYPE_MODEL,
)
from .export_types import KeychainModel


def _puid(counter: int) -> str:
    """p:UUID like Orca writes them: an 8-hex counter then a random tail."""
    return f"{counter:08x}-{str(uuidlib.uuid4())[9:]}"


def _placement(bed: tuple[float, float]) -> str:
    """Transform string as Orca writes it (identity rotation, translate to bed)."""
    return f"1 0 0 0 1 0 0 0 1 {bed[0]:.6f} {bed[1]:.6f} 0"


def bed_columns(n_beds: int) -> int:
    """Beds per row in Orca's plate grid: ceil(sqrt(n)), so 1 bed is one
    column, 2-4 beds two columns, 5-9 beds three columns."""
    return math.isqrt(max(1, n_beds) - 1) + 1


def _model_xml(
    model: KeychainModel, bed: tuple[float, float], bed_w: float, bed_h: float
) -> tuple[bytes, bytes, list[str]]:
    """Build 3D/3dmodel.model and the sub-model file (Orca split layout).

    Returns (main_model_bytes, submodel_bytes, logical object ids per piece).
    """
    all_parts = [(pi, part) for pi, pc in enumerate(model.pieces) for part in pc.parts]
    n_vol = len(all_parts)

    M = f"{{{_NS_MODEL}}}"
    P = f"{{{_NS_P}}}"

    # ---- sub-model: the actual meshes, objects id 1..N ----
    sub = ET.Element(
        f"{M}model",
        {
            "unit": "millimeter",
            "{http://www.w3.org/XML/1998/namespace}lang": "en-US",
            "requiredextensions": "p",
        },
    )
    ver = ET.SubElement(sub, f"{M}metadata", {"name": "Snapmaker_Orca:3mfVersion"})
    ver.text = "1"
    sub_res = ET.SubElement(sub, f"{M}resources")
    vol_ids: list[list[str]] = [[] for _ in model.pieces]  # volume ids per piece
    for i, (pi, (_idx, _name, mesh)) in enumerate(all_parts):
        vid = str(1 + i)
        vol_ids[pi].append(vid)
        obj = ET.SubElement(
            sub_res,
            f"{M}object",
            {"id": vid, f"{P}UUID": _puid((1 + i) << 16), "type": "model"},
        )
        meshel = ET.SubElement(obj, f"{M}mesh")
        verts = ET.SubElement(meshel, f"{M}vertices")
        for x, y, z in mesh.vertices:
            ET.SubElement(
                verts,
                f"{M}vertex",
                {"x": f"{x:.6f}", "y": f"{y:.6f}", "z": f"{z:.6f}"},
            )
        tris = ET.SubElement(meshel, f"{M}triangles")
        for a, b, c in mesh.faces:
            ET.SubElement(
                tris,
                f"{M}triangle",
                {"v1": str(a), "v2": str(b), "v3": str(c)},
            )
    ET.SubElement(sub, f"{M}build")

    # ---- main model: one logical object per bed ----
    main = ET.Element(
        f"{M}model",
        {
            "unit": "millimeter",
            "{http://www.w3.org/XML/1998/namespace}lang": "en-US",
            "requiredextensions": "p",
        },
    )
    meta = ET.SubElement(main, f"{M}metadata", {"name": "Application"})
    meta.text = "Keychain Generator"
    ver = ET.SubElement(main, f"{M}metadata", {"name": "Snapmaker_Orca:3mfVersion"})
    ver.text = "1"
    resources = ET.SubElement(main, f"{M}resources")
    logical_ids: list[str] = []
    for pi, pc in enumerate(model.pieces):
        lid = str(n_vol + 1 + pi)
        logical_ids.append(lid)
        obj = ET.SubElement(
            resources,
            f"{M}object",
            {"id": lid, f"{P}UUID": _puid(1 + pi), "type": "model"},
        )
        comps = ET.SubElement(obj, f"{M}components")
        for vid in vol_ids[pi]:
            ET.SubElement(
                comps,
                f"{M}component",
                {
                    f"{P}path": SUBMODEL_PATH,
                    "objectid": vid,
                    f"{P}UUID": _puid(int(vid) << 16),
                    "transform": "1 0 0 0 1 0 0 0 1 0 0 0",
                },
            )
    # build items: beds on a grid in virtual space, filled row by row
    build = ET.SubElement(main, f"{M}build", {f"{P}UUID": str(uuidlib.uuid4())})
    columns = bed_columns(len(logical_ids))
    for pi, lid in enumerate(logical_ids):
        row, col = divmod(pi, columns)
        bx = bed[0] + col * (bed_w + BED_GAP_MM)
        by = bed[1] - row * (bed_h + BED_GAP_MM)
        ET.SubElement(
            build,
            f"{M}item",
            {
                "objectid": lid,
                f"{P}UUID": _puid(n_vol + 1 + pi),
                "transform": _placement((bx, by)),
                "printable": "1",
            },
        )
    return (
        ET.tostring(main, encoding="UTF-8", xml_declaration=True),
        ET.tostring(sub, encoding="UTF-8", xml_declaration=True),
        logical_ids,
    )


def _rels_xml() -> bytes:
    root = ET.Element("Relationships", xmlns=_NS_RELS)
    ET.SubElement(
        root,
        "Relationship",
        {"Target": SUBMODEL_PATH, "Id": "rel-1", "Type": _TYPE_MODEL},
    )
    return ET.tostring(root, encoding="UTF-8", xml_declaration=True)


def _set_plate_filament_maps(plate_el, slots: int) -> None:
    """Give the plate one filament_maps entry per filament slot.

    Slots beyond the printer's nozzle count must still map to a valid
    nozzle so extra-bed colours resolve to the right colour (Orca format
    from ref/multi plate.3mf: mode "Auto For Flush", maps = space-
    separated 1-based nozzle indices; Orca recomputes the mapping for
    that mode, the stored value only keeps the entry count consistent).
    """
    maps_value = " ".join(["1"] * slots)
    for md in plate_el.findall("metadata"):
        if md.get("key") == "filament_maps":
            md.set("value", maps_value)
            return
    ET.SubElement(
        plate_el, "metadata", {"key": "filament_map_mode", "value": "Auto For Flush"}
    )
    ET.SubElement(plate_el, "metadata", {"key": "filament_maps", "value": maps_value})


def _parts_xml(
    template_parts: bytes,
    model: KeychainModel,
    logical_ids: list[str],
    slots: int,
) -> bytes:
    """Rewrite Metadata/model_settings.config (Orca format, per the ref files)."""
    root = ET.fromstring(template_parts)
    plate = root.find("plate")
    assemble = root.find("assemble")
    if plate is None or assemble is None:
        raise RuntimeError("template part settings has no plate/assemble element")

    # the template plate may carry demo instances; start clean
    for mi in plate.findall("model_instance"):
        plate.remove(mi)
    for ai in assemble.findall("assemble_item"):
        assemble.remove(ai)

    # <object> blocks (one per bed) go before the plate blocks; part ids run
    # across all objects (Orca numbering, ref/multi plate.3mf)
    insert_at = 0
    part_id = 0
    for pc, lid in zip(model.pieces, logical_ids):
        obj = ET.Element("object", {"id": lid})
        root.insert(insert_at, obj)
        insert_at += 1
        name = "keychain" if pc.bed == 0 else f"keychain_colour_{pc.parts[0][0] + 1}"
        ET.SubElement(obj, "metadata", {"key": "name", "value": name})
        # Orca's 3MF importer (bbs_3mf.cpp) erases the part-level extruder of
        # objects with exactly ONE volume and uses the object-level extruder
        # instead (0 or beyond the filament count forces filament 1). Extra
        # beds are single-part objects, so the colour must live at object
        # level here — otherwise they always render in filament 1's colour
        # (seen on sonic: plate-2 red shoes showed up blue).
        default_extruder = str(pc.parts[0][0] + 1) if len(pc.parts) == 1 else "0"
        ET.SubElement(obj, "metadata", {"key": "extruder", "value": default_extruder})
        for idx, part_name, _mesh in pc.parts:
            part_id += 1
            part = ET.SubElement(
                obj, "part", {"id": str(part_id), "subtype": "normal_part"}
            )
            ET.SubElement(part, "metadata", {"key": "name", "value": part_name})
            ET.SubElement(
                part,
                "metadata",
                {"key": "matrix", "value": "1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"},
            )
            # Orca full-volume extruder setting: 1-based slot, 0 = auto
            ET.SubElement(
                part, "metadata", {"key": "extruder", "value": str(idx + 1)}
            )
            ET.SubElement(
                part,
                "mesh_stat",
                {
                    "edges_fixed": "0",
                    "degenerate_facets": "0",
                    "facets_removed": "0",
                    "facets_reversed": "0",
                    "backwards_edges": "0",
                },
            )

    # one <plate> block per bed: bed 0 keeps the template plate (its
    # thumbnails are real); extra beds copy it without thumbnail metadata
    plate_blocks = [plate]
    insert_idx = list(root).index(plate) + 1
    for pc in model.pieces[1:]:
        extra = copy.deepcopy(plate)
        for md in extra.findall("metadata"):
            if md.get("key") in (
                "plater_id",
                "thumbnail_file",
                "thumbnail_no_light_file",
                "top_file",
                "pick_file",
            ):
                extra.remove(md)
        ET.SubElement(
            extra, "metadata", {"key": "plater_id", "value": str(pc.bed + 1)}
        )
        plate_blocks.append(extra)
        root.insert(insert_idx, extra)
        insert_idx += 1

    for pc, lid in zip(model.pieces, logical_ids):
        mi = ET.SubElement(plate_blocks[pc.bed], "model_instance")
        ET.SubElement(mi, "metadata", {"key": "object_id", "value": lid})
        ET.SubElement(mi, "metadata", {"key": "instance_id", "value": "0"})
        ET.SubElement(mi, "metadata", {"key": "identify_id", "value": str(1 + pc.bed)})
        ET.SubElement(
            assemble,
            "assemble_item",
            {
                "object_id": lid,
                "instance_id": "0",
                "transform": "1 0 0 0 1 0 0 0 1 0 0 0",
                "offset": "0 0 0",
            },
        )
    for pb in plate_blocks:
        _set_plate_filament_maps(pb, slots)
    return ET.tostring(root, encoding="UTF-8", xml_declaration=True)
