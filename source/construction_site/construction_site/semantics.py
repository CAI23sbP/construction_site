"""Semantic class labels for the construction block (for semantic segmentation cameras).

Labels are put on group / item prims; Replicator propagates a label to all descendant meshes.
Call :func:`label_scene` once after the scene (and people) are spawned::

    from construction_site.semantics import label_scene
    counts = label_scene()   # {class: n_prims}
"""

from __future__ import annotations

import re
from collections import Counter

import omni.usd

try:  # Isaac Sim >= 4.2 ships the schema as a top-level module
    import Semantics
except ModuleNotFoundError:
    from pxr import Semantics

SITE = "/World/envs/env_0/ConstructionSite"
JACKAL = "/World/envs/env_0/Jackal"
CHARACTERS = "/World/Characters"
OUTER_GROUND = "/World/ground"

# item-name prefix (numbers stripped) -> class, per site group; "*" is the fallback for the whole group
GROUP_RULES: dict[str, dict[str, str]] = {
    "Terrain": {"*": "ground"},
    "Street": {
        "Sidewalk": "sidewalk", "SidewalkSouth": "sidewalk", "utility_pole": "pole", "Wires": "pole", "*": "road",
    },
    "SiteFence": {"*": "fence"},
    "Villa": {"Scaffolding": "scaffolding", "Hoist": "equipment", "*": "building_construction"},
    "TowerCrane": {"*": "crane"},
    "Vehicles": {"small_truck": "truck", "mixer_truck": "construction_vehicle", "*": "car"},
    "Neighbourhood": {"tree": "vegetation", "rubble": "rubble", "water_barrier": "barrier", "*": "building"},
    "Yards": {
        "site_office": "site_facility", "toilet": "site_facility", "water_tank": "site_facility",
        "small_truck": "truck", "cone": "barrier", "drum": "barrier",
        "fire_extinguisher_stand": "equipment", "wheelbarrow": "equipment", "notice_board": "sign",
        "*": "material",
    },
    "SiteWorks": {
        "excavator_20t": "construction_vehicle", "dump_truck": "construction_vehicle",
        "safety_sign": "sign", "tree": "vegetation", "rubble": "rubble", "old_slab": "rubble",
        "old_slab_piece": "rubble", "timber_stack": "material", "rebar_bundle": "material",
        "rebar_cages": "material", "*": "equipment",
    },
}

# fixed, Cityscapes-like colours per class (RGBA) for the segmentation camera
CLASS_COLORS: dict[str, tuple[int, int, int, int]] = {
    "ground": (152, 120, 80, 255),
    "road": (128, 64, 128, 255),
    "sidewalk": (244, 35, 232, 255),
    "building": (70, 70, 70, 255),
    "building_construction": (190, 110, 60, 255),
    "scaffolding": (0, 200, 255, 255),
    "crane": (255, 200, 0, 255),
    "fence": (190, 153, 153, 255),
    "pole": (153, 153, 153, 255),
    "sign": (220, 220, 0, 255),
    "barrier": (255, 120, 0, 255),
    "vegetation": (107, 142, 35, 255),
    "car": (0, 0, 142, 255),
    "truck": (0, 60, 100, 255),
    "construction_vehicle": (0, 120, 70, 255),
    "material": (150, 80, 220, 255),
    "equipment": (100, 255, 180, 255),
    "site_facility": (0, 80, 160, 255),
    "rubble": (120, 100, 90, 255),
    "person": (220, 20, 60, 255),
    "hard_hat": (0, 255, 0, 255),
    "robot": (255, 255, 255, 255),
}


def _set_class(prim, label: str):
    sem = Semantics.SemanticsAPI.Apply(prim, "Semantics")
    sem.CreateSemanticTypeAttr().Set("class")
    sem.CreateSemanticDataAttr().Set(label)


def label_scene(stage=None) -> Counter:
    stage = stage or omni.usd.get_context().get_stage()
    counts: Counter = Counter()

    def put(prim, label):
        if prim.IsValid():
            _set_class(prim, label)
            counts[label] += 1

    site = stage.GetPrimAtPath(SITE)
    for group in site.GetChildren() if site.IsValid() else []:
        rules = GROUP_RULES.get(re.sub(r"_\d+$", "", group.GetName()))
        if rules is None:  # Looks etc.
            continue
        for item in group.GetChildren():
            put(item, rules.get(re.sub(r"_\d+$", "", item.GetName()), rules["*"]))
    put(stage.GetPrimAtPath(OUTER_GROUND), "ground")
    put(stage.GetPrimAtPath(JACKAL), "robot")
    # people: label each mesh (not the character root) so a helmet is its own class rather than "person,hard_hat"
    from pxr import Usd, UsdGeom

    chars = stage.GetPrimAtPath(CHARACTERS)
    for c in chars.GetChildren() if chars.IsValid() else []:
        if c.GetName() == "Biped_Setup":
            continue
        for m in Usd.PrimRange(c):
            if not m.IsA(UsdGeom.Mesh):
                continue
            if "hardhat" in m.GetName().lower():
                if UsdGeom.Imageable(m).ComputeVisibility() != UsdGeom.Tokens.invisible:
                    put(m, "hard_hat")
            else:
                put(m, "person")
    return counts
