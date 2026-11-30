"""50 m x 50 m redevelopment block with a 5-storey villa under construction and a working tower crane.

Site frame: centred at the root prim, +x east, +y north, street level z = 0. Top view::

    y=+25 +----------------------------------------------------------------------------+
          | half-demolished |a| old house |  vacant lot (mounds)   |   corner lot       |
    y=19.5|  house plot     |l|=============== site fence ====================|========|
          |                 |l| office | stockpile  rubble  pit+excavator dump | rebar  | old   |
          |  old house      |e| toilet |  +------------------------+  material| yard   | house |
          |  shop house     |y| hoist  |  | 5F villa + scaffolding |  yard    | TOWER  | vacant|
          |  old house      | |        |  +------------------------+          | CRANE  | lot   |
          |                 | | rebar  |  front yard: 1t truck, Jackal | wheel wash      | dirt  |
    y=-6.8|-----------------| |===fence========| gate 1 |=========| gate 2 |===| parking|
          |  sidewalk (pavers, poles, hydrant, crosswalk, lowered driveways)              |
          |  main road: 2 lanes, centre line, parking bays, ready-mix truck              |
    y=-15 |  sidewalk                                                                    |
          |  shops / old houses across the street (one demolished)                       |
    y=-25 +----------------------------------------------------------------------------+
        x=-25        x=-15  x=-10.9                                        x=19        x=25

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

from . import buildings, props, terrain, vehicles
from .builder import SiteBuilder
from .crane import build_tower_crane
from .villa import FLOOR_H, build_villa, level

ROAD_TOP = 0.05
WALK_TOP = 0.20
WALK_Y0, WALK_Y1 = -9.0, -6.8  # sidewalk band
ALLEY_X1 = -10.9
HALF = terrain.HALF
GATE = (2.8, 8.2)  # light-vehicle / pedestrian gate on the south fence (x range)
GATE2 = (11.8, 16.8)  # heavy-vehicle gate with wheel wash
CROSSWALK = (-9.6, -6.4)
SOUTH_WALK = (-17.6, -15.0)  # sidewalk across the street (y range)
CRANE_POS = (13.6, 4.4)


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
# Street: road, alley, sidewalks, markings, poles
# ---------------------------------------------------------------------------


def _line(b, g, x0, x1, y0, y1, material="line_white"):
    b.box(g, "marking", (x1 - x0, y1 - y0, 0.004), ((x0 + x1) / 2, (y0 + y1) / 2, ROAD_TOP + 0.002), material,
          collide=False)


def _sidewalk_band(b, g, x0, x1, y_curb, y_back, lowered=(), ramp_len=0.7, trees=(), curb_side=-1):
    """Raised paver sidewalk between y_curb (kerb at the road) and y_back, with lowered crossings."""
    ylo, yhi = min(y_curb, y_back), max(y_curb, y_back)
    edges = [x0]
    for lx0, lx1 in lowered:
        edges += [lx0 - ramp_len, lx1 + ramp_len]
    edges.append(x1)
    curb_y = y_curb - curb_side * 0.075
    pave0 = y_curb - curb_side * 0.15
    for xa, xb in zip(edges[0::2], edges[1::2]):
        b.box(g, "curb", (xb - xa, 0.15, WALK_TOP + 0.02), ((xa + xb) / 2, curb_y, (WALK_TOP + 0.02) / 2), "curb")
        b.box(g, "pavers", (xb - xa, abs(y_back - pave0), WALK_TOP), ((xa + xb) / 2, (pave0 + y_back) / 2,
                                                                       WALK_TOP / 2), "paver")
        b.box(g, "border", (xb - xa, 0.3, 0.004), ((xa + xb) / 2, y_back + curb_side * 0.15, WALK_TOP + 0.002),
              "paver_gray", collide=False)
    for lx0, lx1 in lowered:
        cx = (lx0 + lx1) / 2
        b.box(g, "lowered", (lx1 - lx0, yhi - ylo, ROAD_TOP + 0.02), (cx, (ylo + yhi) / 2, (ROAD_TOP + 0.02) / 2),
              "curb")
        for xa, xb in ((lx0 - ramp_len, lx0), (lx1 + ramp_len, lx1)):
            b.ramp(g, "walk_ramp", (xb, (ylo + yhi) / 2, ROAD_TOP + 0.02), (xa, (ylo + yhi) / 2, WALK_TOP),
                   yhi - ylo, "paver_gray")
    for x in trees:
        y = y_curb - curb_side * 0.75
        b.box(g, "tree_grate", (1.0, 1.0, 0.01), (x, y, WALK_TOP + 0.005), "steel_dark", collide=False)
        props.tree(b, (x, y, WALK_TOP), height=5.0, crown=1.3, parent=g)


def _build_street(b: SiteBuilder):
    g = b.group("Street")
    # asphalt: main road (south) and alley (west)
    b.box(g, "road", (2 * HALF, SOUTH_WALK[1] * -1 + WALK_Y0, ROAD_TOP), (0.0, (SOUTH_WALK[1] + WALK_Y0) / 2,
                                                                          ROAD_TOP / 2), "asphalt")
    b.box(g, "alley", (ALLEY_X1 + 15.0, HALF - WALK_Y0, ROAD_TOP),
          ((-15.0 + ALLEY_X1) / 2, (WALK_Y0 + HALF) / 2, ROAD_TOP / 2), "asphalt")
    b.box(g, "patch", (3.2, 1.4, 0.004), (8.0, -13.4, ROAD_TOP + 0.002), "asphalt_patch", collide=False)
    b.box(g, "patch", (1.6, 5.0, 0.004), (-13.2, 6.0, ROAD_TOP + 0.002), "asphalt_patch", collide=False)
    b.box(g, "patch", (4.5, 1.1, 0.004), (-19.0, -10.2, ROAD_TOP + 0.002), "asphalt_patch", collide=False)

    # markings: double yellow centre line, edge line, parking bays (south side), crosswalk, stop line
    for y in (-12.08, -11.88):
        _line(b, g, -HALF, CROSSWALK[0] - 1.0, y - 0.05, y + 0.05, "line_yellow")
        _line(b, g, CROSSWALK[1] + 1.0, HALF, y - 0.05, y + 0.05, "line_yellow")
    _line(b, g, -HALF, HALF, -14.85, -14.75)
    for xa, xb in ((-24.0, -12.0), (-5.0, 25.0)):
        _line(b, g, xa, xb, -13.06, -12.96)
    for x in (-24.0, -18.0, -12.0, -5.0, 1.0, 7.0, 13.0, 19.0):
        _line(b, g, x - 0.05, x + 0.05, -14.75, -13.0)
    for k in range(6):
        y = -14.6 + 0.95 * k + 0.225
        _line(b, g, CROSSWALK[0], CROSSWALK[1], y - 0.225, y + 0.225)
    _line(b, g, CROSSWALK[1] + 0.6, CROSSWALK[1] + 0.9, -12.0, -9.0)
    _line(b, g, CROSSWALK[0] - 0.9, CROSSWALK[0] - 0.6, -15.0, -12.0)
    # alley: white edge lines + transverse slow-down bars
    for x in (-14.75, -11.15):
        _line(b, g, x - 0.05, x + 0.05, WALK_Y0, HALF)
    for y in (-4.0, 6.0, 16.0):
        _line(b, g, -14.3, -11.6, y - 0.2, y + 0.2)
    for x, y in ((3.0, -12.8), (-12.9, 4.0), (18.5, -10.4), (-12.9, 19.0)):
        b.cyl(g, "manhole", 0.35, 0.01, (x, y, ROAD_TOP + 0.002), "manhole", collide=False)

    # north sidewalk (site side): west of the alley mouth and from the alley to the east edge
    walk = b.group("Sidewalk", parent=g)
    _sidewalk_band(b, walk, -HALF, -15.0, WALK_Y0, WALK_Y1, trees=(-20.0,))
    _sidewalk_band(b, walk, ALLEY_X1, HALF, WALK_Y0, WALK_Y1,
                   lowered=[CROSSWALK, (GATE[0] - 0.2, GATE[1] + 0.2), (GATE2[0] - 0.2, GATE2[1] + 0.2)],
                   trees=(-2.0, 21.5))
    # south sidewalk (across the street)
    south = b.group("SidewalkSouth", parent=g)
    _sidewalk_band(b, south, -HALF, HALF, SOUTH_WALK[1], SOUTH_WALK[0], lowered=[CROSSWALK], curb_side=1,
                   trees=(-13.0, 6.5, 17.5))
    # tactile paving + bollards at the crosswalk (both sides)
    for yt in (WALK_Y0 + 0.5, SOUTH_WALK[1] - 0.5):
        b.box(walk, "tactile", (CROSSWALK[1] - CROSSWALK[0], 0.6, 0.01),
              ((CROSSWALK[0] + CROSSWALK[1]) / 2, yt, ROAD_TOP + 0.025), "tactile", collide=False)
    for x in (CROSSWALK[0] - 0.3, CROSSWALK[1] + 0.3):
        props.bollard(b, (x, WALK_Y0 + 0.35, WALK_TOP), parent=walk)
        props.bollard(b, (x, SOUTH_WALK[1] - 0.35, WALK_TOP), parent=south)
    props.fire_hydrant(b, (-3.5, WALK_Y0 + 0.45, WALK_TOP), parent=walk)
    props.fire_hydrant(b, (14.0, SOUTH_WALK[1] - 0.45, WALK_TOP), parent=south)

    # utility poles + overhead wires (north side of the road, alley)
    pole_pts = []
    for x, tr in ((-21.5, False), (-10.4, False), (1.2, True), (12.0, False), (22.6, True)):
        pole_pts.append(props.utility_pole(b, (x, WALK_Y0 + 0.35, WALK_TOP), yaw=0.0, parent=g, transformer=tr))
    alley_poles = [props.utility_pole(b, (-11.35, y, ROAD_TOP), yaw=-math.pi / 2, parent=g) for y in (5.0, 17.0)]
    wires = b.group("Wires", parent=g)
    for a, c in zip(pole_pts[:-1], pole_pts[1:]):
        for p0, p1 in zip(a, c):
            props.wire(b, p0, p1, parent=wires)
    for p0, p1 in zip(pole_pts[1], alley_poles[0]):
        props.wire(b, p0, p1, parent=wires)
    for p0, p1 in zip(alley_poles[0], alley_poles[1]):
        props.wire(b, p0, p1, parent=wires)
    for p in pole_pts[-1]:
        props.wire(b, p, (HALF, p[1], p[2] - 0.2), parent=wires, segments=2)
    for p in pole_pts[0]:
        props.wire(b, p, (-HALF, p[1], p[2] - 0.2), parent=wires, segments=2)
    for p in alley_poles[1]:
        props.wire(b, p, (p[0], HALF, p[2] - 0.2), parent=wires, segments=3)


def _build_vehicles(b: SiteBuilder):
    g = b.group("Vehicles")
    # roadside parking bays (south edge, facing east)
    for x, kind, paint in ((-21.0, "sedan", "paint_white"), (-15.0, "suv", "paint_gray"),
                           (-2.0, "suv", "paint_black"), (4.0, "hatch", "paint_silver"),
                           (16.0, "sedan", "paint_gray"), (22.0, "sedan", "paint_navy")):
        vehicles.car(b, (x, -13.9, ROAD_TOP), 0.0, paint, kind, parent=g)
    # alley parking along the west edge (facing south)
    vehicles.car(b, (-14.0, -2.5, ROAD_TOP), -math.pi / 2, "paint_navy", "sedan", parent=g)
    vehicles.car(b, (-14.0, 4.0, ROAD_TOP), -math.pi / 2, "paint_white", "suv", parent=g)
    vehicles.small_truck(b, (-14.0, 10.5, ROAD_TOP), -math.pi / 2, parent=g, load=False)
    vehicles.car(b, (-14.0, 21.0, ROAD_TOP), -math.pi / 2, "paint_blue", "hatch", parent=g)
    # informal parking on the dirt lot east of the site
    vehicles.car(b, (21.0, -3.8, 0.0), math.pi / 2, "paint_gray", "suv", parent=g)
    vehicles.car(b, (23.4, -3.9, 0.0), math.pi / 2 + 0.05, "paint_white", "sedan", parent=g)
    # ready-mix truck waiting at the kerb in front of the heavy-vehicle gate (west-bound lane)
    vehicles.mixer_truck(b, (14.6, -10.55, ROAD_TOP), math.pi, parent=g)


# ---------------------------------------------------------------------------
# Site fence, yards, crane and site works
# ---------------------------------------------------------------------------


def _fence_run(b, g, p0, p1, gaps=(), height=2.4, panel=2.0, inward=(0.0, 1.0)):
    """EGI temporary fence following the terrain, with gaps (ranges along the run)."""
    (x0, y0), (x1, y1) = p0, p1
    length = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    yaw = math.atan2(uy, ux)
    n = max(1, round(length / panel))
    seg = length / n
    with b.batches(g, "fence") as m, b.batches(g, "fence_detail", collide=False) as d:
        for i in range(n):
            a0, a1 = i * seg, (i + 1) * seg
            if any(a0 < g1 and a1 > g0 for g0, g1 in gaps):
                continue
            am = (a0 + a1) / 2
            cx, cy = x0 + ux * am, y0 + uy * am
            zs = [terrain.height_at(x0 + ux * a, y0 + uy * a) for a in (a0, am, a1)]
            zb, zt = min(zs) - 0.1, max(zs) + height
            ph = zt - zb - 0.4
            m["fence_panel"].box((seg - 0.02, 0.03, ph), (cx, cy, zb + 0.4 + ph / 2), yaw=yaw)
            m["fence_band"].box((seg - 0.02, 0.035, 0.5), (cx, cy, zb + 0.25), yaw=yaw)
            # EGI panel ribs (horizontal corrugation, both faces) + top cap
            for k in range(1, int(ph / 0.25)):
                z = zb + 0.4 + k * 0.25
                for side in (-1, 1):
                    d["fence_panel"].box((seg - 0.06, 0.012, 0.05),
                                         (cx - uy * side * 0.018, cy + ux * side * 0.018, z), yaw=yaw)
            d["fence_band"].box((seg - 0.02, 0.06, 0.06), (cx, cy, zt + 0.03), yaw=yaw)
        for i in range(n + 1):
            a = i * seg
            if any(g0 < a < g1 for g0, g1 in gaps):
                continue
            px, py = x0 + ux * a + inward[0] * 0.06, y0 + uy * a + inward[1] * 0.06
            z = terrain.height_at(px, py)
            m["fence_post"].box((0.06, 0.06, height + 0.3), (px, py, z - 0.15 + (height + 0.3) / 2))
            if i % 2 == 1:
                q = (px + inward[0] * 1.0, py + inward[1] * 1.0)
                d["fence_post"].segment((px, py, z + 1.6), (q[0], q[1], terrain.height_at(*q)), 0.024)
                d["concrete_dark"].box((0.3, 0.3, 0.2), (q[0], q[1], terrain.height_at(*q) + 0.05))


def _build_fence(b: SiteBuilder):
    g = b.group("SiteFence")
    sx0, sx1, sy0, sy1 = terrain.SITE
    _fence_run(b, g, (sx0, sy0), (sx1, sy0), gaps=[(GATE[0] - sx0, GATE[1] - sx0), (GATE2[0] - sx0, GATE2[1] - sx0)],
               inward=(0.0, 1.0))
    _fence_run(b, g, (sx0, sy0), (sx0, sy1), inward=(1.0, 0.0))
    _fence_run(b, g, (sx0, sy1), (sx1, sy1), inward=(0.0, -1.0))
    _fence_run(b, g, (sx1, sy0), (sx1, sy1), inward=(-1.0, 0.0))
    # gate posts + sliding gate leaves parked behind the fence
    with b.batches(g, "gates") as m:
        for x in GATE + GATE2:
            m["fence_post"].box((0.2, 0.2, 2.8), (x, sy0, 1.4))
            m["safety_yellow"].box((0.21, 0.21, 0.3), (x, sy0, 2.65))
        for x0 in (GATE[1] + 0.2, GATE2[1] + 0.2):
            for k in range(6):  # sliding mesh leaf: frame + vertical bars
                m["steel_pipe"].box((0.03, 0.03, 1.9), (x0 + 0.1 + k * 0.5, sy0 + 0.25, 1.05))
            for z in (0.12, 1.0, 1.98):
                m["steel_pipe"].box((2.6, 0.04, 0.05), (x0 + 1.35, sy0 + 0.25, z))
    # street-facing banners
    for cx in (-6.0, -1.0, 9.9):
        b.box(g, "banner", (4.0, 0.01, 1.2), (cx, sy0 - 0.03, 1.5), "sign_green", collide=False)
        b.box(g, "banner_text", (3.4, 0.01, 0.3), (cx, sy0 - 0.04, 1.6), "safety_white", collide=False)


def _build_yards(b: SiteBuilder, dynamic: bool):
    g = b.group("Yards")
    # west: site office, toilet, water tank, brick/block pallets by the hoist, rebar on the front strip
    props.site_office(b, (-9.4, 6.6, 0.0), -math.pi / 2, parent=g)
    props.portable_toilet(b, (-10.1, 2.7, 0.0), 0.0, parent=g)
    props.water_tank(b, (-10.1, 1.2, 0.0), parent=g)
    props.fire_extinguisher_stand(b, (-6.75, 9.4, 0.0), -math.pi / 2, parent=g)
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
    for x, fill in ((7.97, "sand"), (9.42, "gravel")):
        props.jumbo_bag(b, (x, 0.9, 0.0), 0.1 * x, parent=g, fill=fill)
    props.jumbo_bag(b, (9.5, -0.3, 0.0), 0.3, parent=g, fill="concrete_old")
    for x in (7.75, 8.95):
        props.cement_pallet(b, (x, -1.7, 0.0), 0.0, parent=g)

    # front yard
    vehicles.small_truck(b, (-1.0, -4.9, 0.0), 0.0, parent=g)
    props.sand_pile(b, (-6.4, -5.3, 0.0), radius=1.2, height=0.8, parent=g)
    # wheelbarrows parked beside the truck, keeping the lane under the south scaffolding clear
    props.wheelbarrow(b, (-4.4, -5.0, 0.0), math.pi / 2, parent=g)
    props.wheelbarrow(b, (2.25, -5.0, 0.0), math.pi / 2, parent=g)
    props.notice_board(b, (1.3, -6.3, 0.0), 0.0, parent=g)
    props.jumbo_bag(b, (9.4, -5.8, 0.0), 0.2, parent=g, fill="concrete_old")
    props.jumbo_bag(b, (9.4, -4.7, 0.0), -0.1, parent=g, fill="brick")
    for x, y in ((3.3, -6.1), (7.7, -6.1), (5.5, -3.4), (-3.0, -6.2), (17.2, -5.6)):
        props.traffic_cone(b, (x, y, 0.0), parent=g, dynamic=dynamic)
    for x, y in ((-5.0, -6.3), (-4.4, -6.3)):
        props.drum(b, (x, y, 0.0), parent=g, dynamic=dynamic)


def _build_site_works(b: SiteBuilder):
    """East zone (heavy gate, wheel wash, tower crane, rebar yard) and north zone (earthworks)."""
    g = b.group("SiteWorks")
    # heavy-vehicle gate: wheel wash, safety boards, fire extinguisher
    props.wheel_wash(b, (sum(GATE2) / 2 - 0.2, -3.55, 0.0), math.pi / 2, parent=g)  # 6 m long, along y
    props.safety_sign_board(b, (10.6, -5.9, 0.0), 0.0, parent=g, kind=0)
    props.fire_extinguisher_stand(b, (17.9, -6.3, 0.0), math.pi, parent=g)
    # tower crane: picks rebar bundles in the rebar yard and lands them on the 5F slab
    build_tower_crane(b, (CRANE_POS[0], CRANE_POS[1], terrain.height_at(*CRANE_POS)), 0.0,
                      cycle={"pick": (15.0, 12.2, 0.55), "place": (-1.5, 2.6, level(5) + 0.35)})
    props.generator(b, (11.0, 0.6, 0.0), 0.0, parent=g)
    props.distribution_board(b, (11.0, 8.4, 0.0), -math.pi / 2, parent=g)
    props.concrete_bucket(b, (17.7, 5.0, 0.0), parent=g)
    props.gas_cylinder_cage(b, (18.2, 1.2, 0.0), -math.pi / 2, parent=g)
    props.skip_bin(b, (17.7, 8.0, 0.0), math.pi / 2, parent=g)
    # rebar processing yard (pick point of the crane at ~(15, 12.2) is kept free on timber dunnage)
    props.rebar_bending_table(b, (14.9, 10.0, 0.0), 0.0, parent=g)
    for x in (13.2, 14.0, 16.0, 16.8):
        props.timber_stack(b, (x, 12.2, 0.0), 0.0, parent=g, layers=1, count=1, length=2.0)
    for x in (12.9, 14.4, 15.9, 17.4):
        props.pipe_bundle(b, (x, 14.4, 0.0), math.pi / 2, parent=g, length=3.0, rows=3, radius=0.016,
                          material="rebar", name="rebar_bundle")
    props.rebar_cage_stack(b, (17.8, 11.6, 0.0), math.pi / 2, parent=g)
    props.safety_sign_board(b, (12.0, 16.6, 0.0), 0.0, parent=g, kind=2)

    # north zone: earthworks, excavator loading a dump truck, rubble, old slab
    props.rubble_heap(b, (-2.2, 12.6, 0.0), radius=1.8, count=45, seed=1, parent=g)
    props.rubble_heap(b, (-9.0, 13.6, 0.0), radius=1.0, count=18, seed=3, parent=g)
    slab_z = terrain.height_at(-8.0, 11.9, radius=1.5)
    b.box(g, "old_slab", (3.4, 2.4, 0.15), (-8.0, 11.9, slab_z + 0.02), "concrete_old", yaw=0.08)
    b.box(g, "old_slab_piece", (1.5, 1.0, 0.12), (-6.6, 11.2, slab_z + 0.15), "concrete_old", yaw=0.5, pitch=0.2)
    props.tree(b, (-10.0, 14.2, 0.0), height=4.5, crown=1.3, parent=g)
    vehicles.excavator(b, (6.9, 12.1, 0.0), math.pi, parent=g, size="20t")
    vehicles.dump_truck(b, (8.0, 16.6, 0.0), math.pi, parent=g, load=True)
    props.skip_bin(b, (-7.4, 17.6, 0.0), 0.0, parent=g)
    props.safety_sign_board(b, (1.5, 10.4, 0.0), 0.0, parent=g, kind=1)


def _build_neighbourhood(b: SiteBuilder):
    """Old houses / shops of the redevelopment block around the site (front faces the street or alley)."""
    g = b.group("Neighbourhood")
    S, E, W, N = math.pi, math.pi / 2, -math.pi / 2, 0.0  # yaw so that the front (local -y) faces +y/+x/-x/-y
    # across the main road (fronts face north, toward the road)
    buildings.shop_building(b, (-19.5, -21.3, 0.0), S, width=10.0, depth=7.0, floors=3, parent=g)
    buildings.old_house(b, (-8.5, -21.3, 0.0), S, width=9.0, depth=7.0, floors=2, style=0, parent=g)
    buildings.demolished_house(b, (1.5, -21.3, 0.0), S, width=9.0, depth=7.0, seed=4, parent=g)
    buildings.shop_building(b, (12.0, -21.3, 0.0), S, width=10.0, depth=7.0, floors=2, parent=g)
    buildings.old_house(b, (21.5, -21.3, 0.0), S, width=6.5, depth=7.0, floors=3, style=1, parent=g)
    # west of the alley (fronts face east, toward the alley)
    buildings.old_house(b, (-20.0, -2.5, 0.0), E, width=8.0, depth=7.0, floors=2, style=1, parent=g)
    buildings.shop_building(b, (-20.0, 7.0, 0.0), E, width=8.0, depth=7.0, floors=2, parent=g)
    buildings.demolished_house(b, (-20.0, 18.0, 0.0), E, width=9.0, depth=7.0, seed=7, parent=g)
    # north of the site (fronts face north, away from the site)
    buildings.old_house(b, (-4.0, 22.4, 0.0), S, width=8.0, depth=5.0, floors=2, style=2, parent=g)
    # east of the site (fronts face east)
    buildings.old_house(b, (22.2, 12.7, 0.0), E, width=7.0, depth=5.4, floors=2, style=0, parent=g)
    # vacant lots: rubble, trees, an abandoned water tank
    props.rubble_heap(b, (9.5, 22.5, 0.0), radius=1.6, count=30, seed=11, parent=g)
    props.rubble_heap(b, (22.0, 21.5, 0.0), radius=1.4, count=30, seed=2, parent=g)
    props.rubble_heap(b, (21.5, 5.5, 0.0), radius=1.2, count=20, seed=12, parent=g)
    for x, y, h in ((15.5, 23.0, 5.5), (18.0, 21.6, 4.0), (23.6, 18.2, 4.8), (4.0, 23.6, 4.2), (-23.5, 12.8, 5.0),
                    (23.8, 1.0, 4.2)):
        props.tree(b, (x, y, 0.0), height=h, crown=1.3, parent=g)
    props.water_barrier(b, (19.6, 0.0, 0.0), math.pi / 2, parent=g)
    props.water_barrier(b, (19.6, -1.3, 0.0), math.pi / 2, color="safety_white", parent=g)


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
    """Spawn the 50 m x 50 m villa construction block under ``prim_path``."""
    if prim_utils.is_prim_path_valid(prim_path):
        raise ValueError(f"A prim already exists at path: '{prim_path}'.")
    prim_utils.create_prim(prim_path, prim_type="Xform", translation=translation, orientation=orientation)

    b = SiteBuilder(prim_path, ground_height=terrain.height_at)
    _build_terrain(b, cfg.terrain_resolution)
    _build_street(b)
    _build_fence(b)
    build_villa(b)
    _build_yards(b, cfg.dynamic_clutter)
    _build_site_works(b)
    if cfg.with_neighbourhood:
        _build_neighbourhood(b)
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

    with_neighbourhood: bool = True
    """Spawn the old houses / shops around the site."""

    dynamic_clutter: bool = False
    """Make traffic cones and drums dynamic rigid bodies instead of static colliders."""
