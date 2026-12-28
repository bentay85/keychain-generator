"""XML for the 3MF model, relationships and parts."""

from __future__ import annotations

import logging
import uuid as uuidlib
import xml.etree.ElementTree as ET


from .export_constants import (
    PAUSE_GCODE,
    SUBMODEL_PATH,
    _NS_MODEL,
    _NS_P,
    _NS_RELS,
    _TYPE_MODEL,
)
from .export_types import KeychainModel

logger = logging.getLogger("keychain_generator.export3mf")


def _puid(counter: int) -> str:
    """p:UUID like Orca writes them: an 8-hex counter then a random tail."""
    return f"{counter:08x}-{str(uuidlib.uuid4())[9:]}"


def _placement(bed: tuple[float, float]) -> str:
    """Transform string as Orca writes it (identity rotation, translate to bed)."""
    return f"1 0 0 0 1 0 0 0 1 {bed[0]:.6f} {bed[1]:.6f} 0"


def _vertices_markup(vertices) -> str:
    """<vertex .../> elements for an (n, 3) array, formatted in one pass."""
    return "".join(
        [f'<vertex x="{x:.6f}" y="{y:.6f}" z="{z:.6f}" />' for x, y, z in vertices.tolist()]
    )


def _triangles_markup(faces) -> str:
    """<triangle .../> elements for an (n, 3) integer array."""
    return "".join(
        [f'<triangle v1="{a}" v2="{b}" v3="{c}" />' for a, b, c in faces.tolist()]
    )


def _model_xml(model: KeychainModel, bed: tuple[float, float]) -> tuple[bytes, bytes]:
    """3D/3dmodel.model and the sub-model file (Orca split layout): the
    volumes have the ids 1..N, the object that they form has N + 1."""
    n_vol = len(model.parts)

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
    mesh_markup: dict[str, str] = {}
    for i, part in enumerate(model.parts):
        vid = str(1 + i)
        obj = ET.SubElement(
            sub_res,
            f"{M}object",
            {"id": vid, f"{P}UUID": _puid((1 + i) << 16), "type": "model"},
        )
        # One ElementTree element per vertex / triangle is slow and heavy for
        # big meshes: leave a text placeholder and splice the mesh markup in
        # as one pre-formatted string after serialising.
        meshel = ET.SubElement(obj, f"{M}mesh")
        verts = ET.SubElement(meshel, f"{M}vertices")
        verts.text = f"@@VERTICES_{i}@@"
        tris = ET.SubElement(meshel, f"{M}triangles")
        tris.text = f"@@TRIANGLES_{i}@@"
        mesh_markup[f"@@VERTICES_{i}@@"] = _vertices_markup(part.mesh.vertices)
        mesh_markup[f"@@TRIANGLES_{i}@@"] = _triangles_markup(part.mesh.faces)
    ET.SubElement(sub, f"{M}build")

    # ---- main model: one object made of all volumes ----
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
    lid = str(n_vol + 1)
    obj = ET.SubElement(
        resources, f"{M}object", {"id": lid, f"{P}UUID": _puid(1), "type": "model"}
    )
    comps = ET.SubElement(obj, f"{M}components")
    for vid in range(1, n_vol + 1):
        ET.SubElement(
            comps,
            f"{M}component",
            {
                f"{P}path": SUBMODEL_PATH,
                "objectid": str(vid),
                f"{P}UUID": _puid(vid << 16),
                "transform": "1 0 0 0 1 0 0 0 1 0 0 0",
            },
        )
    build = ET.SubElement(main, f"{M}build", {f"{P}UUID": str(uuidlib.uuid4())})
    ET.SubElement(
        build,
        f"{M}item",
        {
            "objectid": lid,
            f"{P}UUID": _puid(n_vol + 1),
            "transform": _placement(bed),
            "printable": "1",
        },
    )
    sub_xml = ET.tostring(sub, encoding="UTF-8", xml_declaration=True).decode("utf-8")
    for placeholder, markup in mesh_markup.items():
        sub_xml = sub_xml.replace(placeholder, markup)
    return (
        ET.tostring(main, encoding="UTF-8", xml_declaration=True),
        sub_xml.encode("utf-8"),
    )


def _pause_xml(model: KeychainModel) -> bytes:
    """Metadata/custom_gcode_per_layer.xml, as Orca writes it for a pause:
    type 1 is a pause, top_z the top of the first layer after it."""
    root = ET.Element("custom_gcodes_per_layer")
    plate = ET.SubElement(root, "plate")
    ET.SubElement(plate, "plate_info", {"id": "1"})
    for pause in model.pauses:
        ET.SubElement(
            plate,
            "layer",
            {
                "top_z": f"{pause.top_z:.6f}",
                "type": "1",
                "extruder": "1",
                "color": "",
                "extra": "",
                "gcode": PAUSE_GCODE,
            },
        )
    several = len({part.slot for part in model.parts}) > 1
    ET.SubElement(plate, "mode", {"value": "MultiExtruder" if several else "SingleExtruder"})
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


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
    nozzle so their colours resolve (Orca format: mode "Auto For Flush", maps = space-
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


def _parts_xml(template_parts: bytes, model: KeychainModel, slots: int) -> bytes:
    """Rewrite Metadata/model_settings.config (Orca format, as Orca writes it)."""
    root = ET.fromstring(template_parts)
    plate = root.find("plate")
    assemble = root.find("assemble")
    if plate is None or assemble is None:
        raise RuntimeError("template part settings has no plate/assemble element")

    # the template may have more plates, and objects of its own; start clean
    for other in root.findall("plate")[1:]:
        root.remove(other)
    for old in root.findall("object"):
        root.remove(old)
    for mi in plate.findall("model_instance"):
        plate.remove(mi)
    for ai in assemble.findall("assemble_item"):
        assemble.remove(ai)

    lid = str(len(model.parts) + 1)
    obj = ET.Element("object", {"id": lid})
    root.insert(0, obj)
    ET.SubElement(obj, "metadata", {"key": "name", "value": "keychain"})
    # Orca's 3MF importer (bbs_3mf.cpp) erases the part-level extruder of
    # objects with exactly ONE volume and uses the object-level one instead
    # (0 or beyond the filament count forces filament 1).
    whole = str(model.parts[0].slot + 1) if len(model.parts) == 1 else "0"
    ET.SubElement(obj, "metadata", {"key": "extruder", "value": whole})
    for part_id, item in enumerate(model.parts, 1):
        part = ET.SubElement(obj, "part", {"id": str(part_id), "subtype": "normal_part"})
        ET.SubElement(part, "metadata", {"key": "name", "value": item.name})
        ET.SubElement(
            part, "metadata", {"key": "matrix", "value": "1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"}
        )
        # Orca full-volume extruder setting: 1-based slot, 0 = auto
        ET.SubElement(part, "metadata", {"key": "extruder", "value": str(item.slot + 1)})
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

    mi = ET.SubElement(plate, "model_instance")
    ET.SubElement(mi, "metadata", {"key": "object_id", "value": lid})
    ET.SubElement(mi, "metadata", {"key": "instance_id", "value": "0"})
    ET.SubElement(mi, "metadata", {"key": "identify_id", "value": "1"})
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
    _set_plate_filament_maps(plate, slots)
    return ET.tostring(root, encoding="UTF-8", xml_declaration=True)
