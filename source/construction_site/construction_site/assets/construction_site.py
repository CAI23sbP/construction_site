"""30 m x 30 m redevelopment-area construction site with a 5-storey villa under construction.

Site frame: centred at the root prim, +x east, +y north, street level z = 0. Top view::

    y=+15 +--------------------------------------------------------------+
          |a | demolished lot: soil mounds, rubble, old slab, trees    excavator+pit |
          |l |============================ site fence ======================|  lot  |
          |l | office    |  scaffolding (S+E) + dust netting       | material yard |
          |e | container | +-------------------------------+       | euroform, ply |
          |y | toilet    | |  5F villa (piloti 1F parking) |       | props, pipes  |
          |  | hoist ->  | +-------------------------------+       | jumbo bags    |
          |  | rebar     |  front yard: 1-ton truck, sand, cones    |  dirt-lot     |
          |  |===========fence=============|  gate  |=============|  parking      |
    y=-7  |  |  sidewalk (pavers, poles, hydrant, crosswalk ramp, driveway)        |
          |  |  main road: 2 lanes, centre line, parking bays, mixer truck         |
    y=-15 +--------------------------------------------------------------+
        x=-15                                                          x=+15

Wheeled-robot notes: all ground-level areas are connected. The sidewalk (curb 15 cm) has lowered
sections at the crosswalk and the gate driveway; the villa's piloti floor has an edge ramp; the
scaffolding has no low ledgers so robots can drive under it.
"""

from __future__ import annotations

import math

import isaacsim.core.utils.prims as prim_utils
import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, Vt

import isaaclab.sim as sim_utils
from isaaclab.sim import schemas
from isaaclab.sim.spawners.spawner_cfg import SpawnerCfg
from isaaclab.sim.utils import bind_physics_material, clone
from isaaclab.utils import configclass

from . import props, terrain
from .builder import SiteBuilder
from .villa import build_villa

ROAD_TOP = 0.05
WALK_TOP = 0.20
WALK_Y0, WALK_Y1 = -9.0, -6.8  # sidewalk band
ALLEY_X1 = -10.9
GATE = (2.8, 8.2)  # gate opening on the south fence (x range)
CROSSWALK = (-9.6, -6.4)


# ---------------------------------------------------------------------------
# Terrain
# ---------------------------------------------------------------------------


def _build_terrain(b: SiteBuilder, resolution: float):
    points, normals, colors, faces = terrain.build_mesh(resolution)
    path = f"{b.root}/Terrain"
    prim_utils.create_prim(path, "Xform")
    mesh_prim = prim_utils.create_prim(f"{path}/mesh", "Mesh")
    mesh = UsdGeom.Mesh(mesh_prim)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces) // 3, 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.astype(np.int32)))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([points.min(0), points.max(0)])))
    color_pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex
    )
    color_pv.Set(Vt.Vec3fArray.FromNumpy(colors))
    schemas.define_collision_properties(f"{path}/mesh", sim_utils.CollisionPropertiesCfg())
    UsdPhysics.MeshCollisionAPI.Apply(mesh_prim).CreateApproximationAttr(UsdPhysics.Tokens.none)
    bind_physics_material(f"{path}/mesh", b.physics_material)


# ---------------------------------------------------------------------------
# Street: road, alley, sidewalk, markings, poles
# ---------------------------------------------------------------------------


def _line(b, g, x0, x1, y0, y1, material="line_white"):
    b.box(g, "marking", (x1 - x0, y1 - y0, 0.004), ((x0 + x1) / 2, (y0 + y1) / 2, ROAD_TOP + 0.002), material,
          collide=False)


def _build_street(b: SiteBuilder):
    g = b.group("Street")
    # asphalt: main road (south) and alley (west)
    b.box(g, "road", (30.0, 15.0 + WALK_Y0, ROAD_TOP), (0.0, (-15.0 + WALK_Y0) / 2, ROAD_TOP / 2), "asphalt")
    b.box(g, "alley", (ALLEY_X1 + 15.0, 15.0 - WALK_Y0, ROAD_TOP),
          ((-15.0 + ALLEY_X1) / 2, (WALK_Y0 + 15.0) / 2, ROAD_TOP / 2), "asphalt")
    b.box(g, "patch", (3.2, 1.4, 0.004), (8.0, -13.4, ROAD_TOP + 0.002), "asphalt_patch", collide=False)
    b.box(g, "patch", (1.6, 5.0, 0.004), (-13.2, 6.0, ROAD_TOP + 0.002), "asphalt_patch", collide=False)

    # markings: double yellow centre line, edge line, parking bays, crosswalk, stop line
    for y in (-12.08, -11.88):
        _line(b, g, -15.0, CROSSWALK[0] - 1.0, y - 0.05, y + 0.05, "line_yellow")
        _line(b, g, CROSSWALK[1] + 1.0, 15.0, y - 0.05, y + 0.05, "line_yellow")
    _line(b, g, -15.0, 15.0, -14.85, -14.75)
    _line(b, g, -9.5, 14.5, -13.06, -12.96)
    for x in (-9.5, -3.5, 2.5, 8.5, 14.5):
        _line(b, g, x - 0.05, x + 0.05, -14.75, -13.0)
    for k in range(6):
        y = -14.6 + 0.95 * k + 0.225
        _line(b, g, CROSSWALK[0], CROSSWALK[1], y - 0.225, y + 0.225)
    _line(b, g, CROSSWALK[1] + 0.6, CROSSWALK[1] + 0.9, -12.0, -9.0)
    # alley: white edge lines + transverse slow-down bars
    for x in (-14.75, -11.15):
        _line(b, g, x - 0.05, x + 0.05, WALK_Y0, 15.0)
    for y in (-4.0, 6.0):
        _line(b, g, -14.3, -11.6, y - 0.2, y + 0.2)
    for x, y in ((3.0, -12.8), (-12.9, 4.0)):
        b.cyl(g, "manhole", 0.35, 0.01, (x, y, ROAD_TOP + 0.002), "manhole", collide=False)

    # sidewalk: curb + pavers, lowered (with ramps) at the crosswalk and the gate driveway
    walk = b.group("Sidewalk", parent=g)
    lowered = [CROSSWALK, (GATE[0] - 0.2, GATE[1] + 0.2)]
    ramp_len = 0.7
    edges = [ALLEY_X1]
    for lx0, lx1 in lowered:
        edges += [lx0 - ramp_len, lx1 + ramp_len]
    edges.append(15.0)
    raised = list(zip(edges[0::2], edges[1::2]))
    curb_y = WALK_Y0 + 0.075
    pave_y0 = WALK_Y0 + 0.15
    for x0, x1 in raised:
        b.box(walk, "curb", (x1 - x0, 0.15, WALK_TOP + 0.02), ((x0 + x1) / 2, curb_y, (WALK_TOP + 0.02) / 2), "curb")
        b.box(walk, "pavers", (x1 - x0, WALK_Y1 - pave_y0, WALK_TOP),
              ((x0 + x1) / 2, (pave_y0 + WALK_Y1) / 2, WALK_TOP / 2), "paver")
        # grey paver border along the fence line
        b.box(walk, "border", (x1 - x0, 0.3, 0.004), ((x0 + x1) / 2, WALK_Y1 - 0.15, WALK_TOP + 0.002),
              "paver_gray", collide=False)
    for lx0, lx1 in lowered:
        cx = (lx0 + lx1) / 2
        b.box(walk, "lowered", (lx1 - lx0, WALK_Y1 - WALK_Y0, ROAD_TOP + 0.02),
              (cx, (WALK_Y0 + WALK_Y1) / 2, (ROAD_TOP + 0.02) / 2), "curb")
        for xa, xb in ((lx0 - ramp_len, lx0), (lx1 + ramp_len, lx1)):
            b.ramp(walk, "walk_ramp", (xb, (WALK_Y0 + WALK_Y1) / 2, ROAD_TOP + 0.02),
                   (xa, (WALK_Y0 + WALK_Y1) / 2, WALK_TOP), WALK_Y1 - WALK_Y0, "paver_gray")
    # tactile paving at the crosswalk
    b.box(walk, "tactile", (CROSSWALK[1] - CROSSWALK[0], 0.6, 0.01),
          ((CROSSWALK[0] + CROSSWALK[1]) / 2, WALK_Y0 + 0.5, ROAD_TOP + 0.025), "tactile", collide=False)
    for x in (CROSSWALK[0] - 0.3, CROSSWALK[1] + 0.3):
        props.bollard(b, (x, WALK_Y0 + 0.35, WALK_TOP), parent=walk)
    props.fire_hydrant(b, (-3.5, WALK_Y0 + 0.45, WALK_TOP), parent=walk)
    for x in (-2.0, 12.6):
        b.box(walk, "tree_grate", (1.0, 1.0, 0.01), (x, WALK_Y0 + 0.75, WALK_TOP + 0.005), "steel_dark",
              collide=False)
        props.tree(b, (x, WALK_Y0 + 0.75, WALK_TOP), height=5.0, crown=1.3, parent=walk)

    # utility poles + overhead wires
    pole_pts = []
    for x, tr in ((-10.4, False), (1.2, True), (12.0, False)):
        pole_pts.append(props.utility_pole(b, (x, WALK_Y0 + 0.35, WALK_TOP), yaw=0.0, parent=g, transformer=tr))
    alley_pole = props.utility_pole(b, (-11.35, 5.0, ROAD_TOP), yaw=-math.pi / 2, parent=g)
    wires = b.group("Wires", parent=g)
    for a, c in zip(pole_pts[:-1], pole_pts[1:]):
        for p0, p1 in zip(a, c):
            props.wire(b, p0, p1, parent=wires)
    for p0, p1 in zip(pole_pts[0], alley_pole):
        props.wire(b, p0, p1, parent=wires)
    for p in pole_pts[-1]:
        props.wire(b, p, (15.0, p[1], p[2] - 0.2), parent=wires, segments=2)
    for p in pole_pts[0]:
        props.wire(b, p, (-15.0, p[1], p[2] - 0.2), parent=wires, segments=3)
    for p in alley_pole:
        props.wire(b, p, (p[0], 15.0, p[2] - 0.2), parent=wires, segments=3)


def _build_vehicles(b: SiteBuilder):
    g = b.group("Vehicles")
    # roadside parking bays (south edge, facing east)
    for x, kind, paint in ((-6.5, "sedan", "paint_white"), (-0.5, "suv", "paint_black"),
                           (5.5, "hatch", "paint_silver"), (11.5, "sedan", "paint_gray")):
        props.car(b, (x, -13.9, ROAD_TOP), 0.0, paint, kind, parent=g)
    # alley parking along the west edge (facing south)
    props.car(b, (-14.0, -2.5, ROAD_TOP), -math.pi / 2, "paint_navy", "sedan", parent=g)
    props.car(b, (-14.0, 4.0, ROAD_TOP), -math.pi / 2, "paint_white", "suv", parent=g)
    props.small_truck(b, (-14.0, 10.5, ROAD_TOP), -math.pi / 2, parent=g, load=False)
    # informal parking on the demolished lot by the street
    props.car(b, (11.7, -4.5, 0.0), math.pi / 2, "paint_gray", "suv", parent=g)
    props.car(b, (14.0, -4.6, 0.0), math.pi / 2 + 0.05, "paint_white", "sedan", parent=g)
    # ready-mix truck waiting at the kerb in front of the gate (west-bound lane)
    props.mixer_truck(b, (5.6, -10.55, ROAD_TOP), math.pi, parent=g)


# ---------------------------------------------------------------------------
# Site fence, yards and surrounding lots
# ---------------------------------------------------------------------------


def _fence_run(b, g, p0, p1, gaps=(), height=2.4, panel=2.0, inward=(0.0, 1.0)):
    """EGI-style temporary fence following the terrain, with gaps (ranges along the run)."""
    (x0, y0), (x1, y1) = p0, p1
    length = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    yaw = math.atan2(uy, ux)
    n = max(1, round(length / panel))
    seg = length / n
    for i in range(n):
        a0, a1 = i * seg, (i + 1) * seg
        if any(a0 < g1 and a1 > g0 for g0, g1 in gaps):
            continue
        am = (a0 + a1) / 2
        cx, cy = x0 + ux * am, y0 + uy * am
        zs = [terrain.height_at(x0 + ux * a, y0 + uy * a) for a in (a0, am, a1)]
        zb, zt = min(zs) - 0.1, max(zs) + height
        b.box(g, "panel", (seg - 0.02, 0.03, zt - zb - 0.4), (cx, cy, zb + 0.4 + (zt - zb - 0.4) / 2), "fence_panel",
              yaw=yaw)
        b.box(g, "band", (seg - 0.02, 0.035, 0.5), (cx, cy, zb + 0.25), "fence_band", yaw=yaw)
        b.box(g, "cap", (seg - 0.02, 0.06, 0.06), (cx, cy, zt + 0.03), "fence_band", yaw=yaw, collide=False)
    for i in range(n + 1):
        a = i * seg
        if any(g0 < a < g1 for g0, g1 in gaps):
            continue
        px, py = x0 + ux * a + inward[0] * 0.06, y0 + uy * a + inward[1] * 0.06
        z = terrain.height_at(px, py)
        b.box(g, "post", (0.06, 0.06, height + 0.3), (px, py, z - 0.15 + (height + 0.3) / 2), "fence_post")
        if i % 2 == 1:
            q = (px + inward[0] * 1.0, py + inward[1] * 1.0)
            b.segment(g, "stay", (px, py, z + 1.6), (q[0], q[1], terrain.height_at(*q)), 0.024, "fence_post",
                      collide=False)


def _build_fence(b: SiteBuilder):
    g = b.group("SiteFence")
    sx0, sx1, sy0, sy1 = terrain.SITE
    _fence_run(b, g, (sx0, sy0), (sx1, sy0), gaps=[(GATE[0] - sx0, GATE[1] - sx0)], inward=(0.0, 1.0))
    _fence_run(b, g, (sx0, sy0), (sx0, sy1), inward=(1.0, 0.0))
    _fence_run(b, g, (sx0, sy1), (sx1, sy1), inward=(0.0, -1.0))
    _fence_run(b, g, (sx1, sy0), (sx1, sy1), inward=(-1.0, 0.0))
    # gate posts + sliding gate leaves parked behind the fence
    for x in GATE:
        b.box(g, "gate_post", (0.2, 0.2, 2.8), (x, sy0, 1.4), "fence_post")
    b.box(g, "gate_leaf", (2.6, 0.04, 2.0), (GATE[1] + 1.5, sy0 + 0.25, 1.05), "steel_pipe")
    # street-facing banners
    for cx in (-6.0, -1.0):
        b.box(g, "banner", (4.0, 0.01, 1.2), (cx, sy0 - 0.03, 1.5), "sign_green", collide=False)
        b.box(g, "banner_text", (3.4, 0.01, 0.3), (cx, sy0 - 0.04, 1.6), "safety_white", collide=False)


def _build_yards(b: SiteBuilder, dynamic: bool):
    g = b.group("Yards")
    # west: site office, toilet, water tank, brick/block pallets by the hoist, rebar on the front strip
    props.site_office(b, (-9.4, 6.6, 0.0), -math.pi / 2, parent=g)
    props.portable_toilet(b, (-10.1, 2.7, 0.0), 0.0, parent=g)
    props.water_tank(b, (-10.1, 1.2, 0.0), parent=g)
    for x, y in ((-8.3, -1.0), (-9.6, -1.0)):
        props.brick_pallet(b, (x, y, 0.0), 0.0, parent=g)
    for y in (4.3, 5.6):
        props.block_pallet(b, (-7.5, y, 0.0), 0.0, parent=g)
    for x in (-10.1, -9.0):
        props.pipe_bundle(b, (x, -4.3, 0.0), math.pi / 2, parent=g, length=4.2, rows=3, radius=0.016,
                          material="rebar", name="rebar_bundle")
    props.pipe_bundle(b, (-7.8, -4.3, 0.0), math.pi / 2, parent=g, length=3.0, rows=2, radius=0.05,
                      material="steel_dark", name="steel_pipe_bundle")

    # east material yard
    for i, x in enumerate((7.3, 8.3, 9.3)):
        props.euroform_stack(b, (x, 8.8, 0.0), math.pi / 2, parent=g, panels=8 + 2 * i)
    props.plywood_stack(b, (8.3, 6.5, 0.0), math.pi / 2, parent=g)
    # stacks pushed east so a ~1.2 m walkway (x ~ 6.4-7.6) runs north-south along the scaffolding
    props.timber_stack(b, (8.0, 3.9, 0.0), math.pi / 2, parent=g)
    props.shoring_props_bundle(b, (8.9, 3.9, 0.0), math.pi / 2, parent=g)
    props.pipe_bundle(b, (9.7, 3.9, 0.0), math.pi / 2, parent=g, length=3.0, rows=3, radius=0.024)
    for x, fill in ((7.85, "sand"), (9.25, "gravel")):
        props.jumbo_bag(b, (x, 0.9, 0.0), 0.1 * x, parent=g, fill=fill)
    props.jumbo_bag(b, (9.5, -0.3, 0.0), 0.3, parent=g, fill="concrete_old")
    for x in (7.75, 8.95):
        props.cement_pallet(b, (x, -1.7, 0.0), 0.0, parent=g)

    # front yard
    props.small_truck(b, (-1.0, -4.9, 0.0), 0.0, parent=g)
    props.sand_pile(b, (-6.4, -5.3, 0.0), radius=1.2, height=0.8, parent=g)
    # wheelbarrows parked beside the truck, keeping the lane under the south scaffolding clear
    props.wheelbarrow(b, (-4.4, -5.0, 0.0), math.pi / 2, parent=g)
    props.wheelbarrow(b, (2.25, -5.0, 0.0), math.pi / 2, parent=g)
    props.notice_board(b, (1.3, -6.3, 0.0), 0.0, parent=g)
    props.jumbo_bag(b, (9.4, -5.8, 0.0), 0.2, parent=g, fill="concrete_old")
    props.jumbo_bag(b, (9.4, -4.7, 0.0), -0.1, parent=g, fill="brick")
    for x, y in ((3.3, -6.1), (7.7, -6.1), (5.5, -3.4), (-3.0, -6.2)):
        props.traffic_cone(b, (x, y, 0.0), parent=g, dynamic=dynamic)
    for x, y in ((-5.0, -6.3), (-4.4, -6.3)):
        props.drum(b, (x, y, 0.0), parent=g, dynamic=dynamic)


def _build_lots(b: SiteBuilder):
    """Demolished neighbourhood around the site: rubble, old slabs/walls, trees, excavator."""
    g = b.group("DemolishedLots")
    props.rubble_heap(b, (-2.2, 12.6, 0.0), radius=1.8, count=45, seed=1, parent=g)
    props.rubble_heap(b, (12.9, 8.0, 0.0), radius=1.4, count=30, seed=2, parent=g)
    props.rubble_heap(b, (-9.0, 13.6, 0.0), radius=1.0, count=18, seed=3, parent=g)
    # remains of an old house by the street: broken block walls
    old = b.group("old_house", pos=(12.6, -1.3, 0.0), parent=g, on_ground=True)
    rng = np.random.default_rng(5)
    for i in range(8):
        h = float(rng.uniform(0.3, 1.3))
        b.box(old, "old_wall", (0.5, 0.2, h), (-1.8 + 0.5 * i, -0.4, h / 2 - 0.1), "concrete_old")
    for j in range(5):
        h = float(rng.uniform(0.2, 1.0))
        b.box(old, "old_wall", (0.2, 0.5, h), (2.1, 0.5 * j, h / 2 - 0.1), "block")
    slab_z = terrain.height_at(-8.0, 11.9, radius=1.5)
    b.box(g, "old_slab", (3.4, 2.4, 0.15), (-8.0, 11.9, slab_z + 0.02), "concrete_old", yaw=0.08)
    b.box(g, "old_slab_piece", (1.5, 1.0, 0.12), (-6.6, 11.2, slab_z + 0.15), "concrete_old", yaw=0.5, pitch=0.2)
    for x, y, h in ((14.0, 14.0, 5.5), (-10.0, 14.2, 4.5), (14.2, 11.0, 4.0)):
        props.tree(b, (x, y, 0.0), height=h, crown=1.3, parent=g)
    props.excavator(b, (7.6, 12.1, 0.0), math.pi, parent=g)


# ---------------------------------------------------------------------------
# Spawner
# ---------------------------------------------------------------------------


@clone
def spawn_construction_site(
    prim_path: str,
    cfg: ConstructionSiteCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn the 30 m x 30 m villa construction site under ``prim_path``."""
    if prim_utils.is_prim_path_valid(prim_path):
        raise ValueError(f"A prim already exists at path: '{prim_path}'.")
    prim_utils.create_prim(prim_path, prim_type="Xform", translation=translation, orientation=orientation)

    b = SiteBuilder(prim_path, ground_height=terrain.height_at)
    _build_terrain(b, cfg.terrain_resolution)
    _build_street(b)
    _build_fence(b)
    build_villa(b)
    _build_yards(b, cfg.dynamic_clutter)
    _build_lots(b)
    if cfg.with_vehicles:
        _build_vehicles(b)
    return prim_utils.get_prim_at_path(prim_path)


@configclass
class ConstructionSiteCfg(SpawnerCfg):
    """Spawner config for the procedural villa construction site (usable in ``AssetBaseCfg.spawn``)."""

    func = spawn_construction_site

    terrain_resolution: float = 0.2
    """Grid spacing [m] of the terrain height-field mesh."""

    with_vehicles: bool = True
    """Spawn parked cars, the ready-mix truck and the alley truck."""

    dynamic_clutter: bool = False
    """Make traffic cones and drums dynamic rigid bodies instead of static colliders."""
