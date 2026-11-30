"""Flat-top tower crane (generic, after Potain MDT / Liebherr EC-B style photos) with a continuous work cycle.

Static parts (foundation, lattice mast, climbing ladder, platforms) collide; the slewing part is visual only.
Moving prims (all plain Xforms, no physics) are animated by :class:`TowerCraneAnimator`:

    <root>/Slew                      rotateZ  -> slewing angle
    <root>/Slew/Trolley              translate x -> trolley radius
    <root>/Slew/Trolley/Swing        rotateXY -> pendulum sway of ropes + hook (driven by slew/trolley accel.)
    <root>/Slew/Trolley/Swing/Ropes  scale z  -> rope length
    <root>/Slew/Trolley/Swing/Hook   translate z -> hook block + rebar-bundle load

Frame: crane base centre at the group origin, ground z = 0, jib along local +x at slew angle 0.
"""

from __future__ import annotations

import math

import isaacsim.core.utils.prims as prim_utils
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom

from .builder import SiteBuilder

CRANE_ATTR = "construction_site:tower_crane"

# main dimensions [m]
FOUND = 4.6  # foundation block (square)
FOUND_TOP = 0.35
MAST_A = 1.6  # mast section width (chord centre to centre)
MAST_TOP = 24.0  # top of the mast / slewing ring bottom
SECTION = 2.8  # mast section height
SLEW_H = 1.1  # slewing unit height
JIB_LEN = 25.0
JIB_W, JIB_H = 1.15, 1.25  # triangular jib section (bottom chord spacing, height)
CJIB_LEN = 8.5
TROLLEY_DROP = 0.55  # trolley sheave below the jib bottom chord
LOAD_BELOW_HOOK = 3.7  # hook-block origin -> bottom of the hanging load


def _jib_z0():
    return MAST_TOP + SLEW_H


# ---------------------------------------------------------------------------
# geometry helpers (all into MeshBatches)
# ---------------------------------------------------------------------------


def _mast(m, z0, z1):
    """Square lattice mast with K/zig-zag bracing, horizontal frames per section."""
    a = MAST_A / 2
    corners = [(-a, -a), (a, -a), (a, a), (-a, a)]
    for cx, cy in corners:
        m["crane_yellow"].box((0.13, 0.13, z1 - z0), (cx, cy, (z0 + z1) / 2))
    n = max(1, round((z1 - z0) / SECTION))
    h = (z1 - z0) / n
    for k in range(n + 1):
        z = z0 + k * h
        for i in range(4):
            p, q = corners[i], corners[(i + 1) % 4]
            m["crane_yellow"].beam((p[0], p[1], z), (q[0], q[1], z), 0.08, 0.08)
    for k in range(n):
        za, zb = z0 + k * h, z0 + (k + 1) * h
        zm = (za + zb) / 2
        for i in range(4):
            p, q = corners[i], corners[(i + 1) % 4]
            # zig-zag diagonals (two per section per face)
            m["crane_yellow"].segment((p[0], p[1], za), (q[0], q[1], zm), 0.035, segments=6)
            m["crane_yellow"].segment((q[0], q[1], zm), (p[0], p[1], zb), 0.035, segments=6)
    return n, h


def _ladder(m, x, y, z0, z1, width=0.42, along="y"):
    dx, dy = (0.0, width / 2) if along == "y" else (width / 2, 0.0)
    for s in (-1, 1):
        m["crane_grey"].box((0.04, 0.04, z1 - z0), (x + s * dx, y + s * dy, (z0 + z1) / 2))
    z = z0 + 0.3
    while z < z1:
        m["crane_grey"].segment((x - dx, y - dy, z), (x + dx, y + dy, z), 0.012, segments=5, caps=False)
        z += 0.3


def _triangular_truss(m, x0, x1, w0, w1, h0, h1, mat="crane_yellow", panel=1.25):
    """Jib: two bottom chords (y = +-w/2, z = 0) and one top chord (y = 0, z = h), tapering along x."""
    n = max(1, round(abs(x1 - x0) / panel))
    xs = np.linspace(x0, x1, n + 1)

    def geo(x):
        t = (x - x0) / (x1 - x0)
        return w0 + (w1 - w0) * t, h0 + (h1 - h0) * t

    for side in (-1, 1):
        wa, _ = geo(x0)
        wb, _ = geo(x1)
        m[mat].beam((x0, side * wa / 2, 0.0), (x1, side * wb / 2, 0.0), 0.12, 0.12)
    _, ha = geo(x0)
    _, hb = geo(x1)
    m[mat].segment((x0, 0.0, ha), (x1, 0.0, hb), 0.06, segments=8)
    for i, x in enumerate(xs):
        w, h = geo(x)
        m[mat].segment((x, -w / 2, 0.0), (x, w / 2, 0.0), 0.03, segments=6)  # bottom transom
        if i < n:
            xn = xs[i + 1]
            wn, hn = geo(xn)
            xm = (x + xn) / 2
            wm, hm = geo(xm)
            for side in (-1, 1):
                # W-bracing on the two inclined faces
                m[mat].segment((x, side * w / 2, 0.0), (xm, 0.0, hm), 0.03, segments=6)
                m[mat].segment((xm, 0.0, hm), (xn, side * wn / 2, 0.0), 0.03, segments=6)
            # bottom plan diagonal
            m[mat].segment((x, -w / 2, 0.0), (xn, wn / 2, 0.0), 0.022, segments=5)


def _railing(m, p0, p1, z, h=1.0, mat="crane_yellow"):
    m[mat].segment((p0[0], p0[1], z + h), (p1[0], p1[1], z + h), 0.022, segments=6)
    m[mat].segment((p0[0], p0[1], z + h / 2), (p1[0], p1[1], z + h / 2), 0.016, segments=6)
    length = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    n = max(1, round(length / 1.5))
    for i in range(n + 1):
        t = i / n
        x, y = p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t
        m[mat].segment((x, y, z), (x, y, z + h), 0.02, segments=6)


def _xf(path):
    """Plain Xform without the default translate/orient/scale ops (so we can add our own animated ops)."""
    return UsdGeom.Xformable(UsdGeom.Xform.Define(prim_utils.get_current_stage(), path).GetPrim())


def _set_translate(xf, v):
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*v))


# ---------------------------------------------------------------------------
# builder
# ---------------------------------------------------------------------------


def build_tower_crane(b: SiteBuilder, pos, yaw=0.0, parent=None, cycle: dict | None = None) -> str:
    """Build the crane at ``pos`` (site frame). ``cycle`` = pick/place points for the animator (site frame):
    ``{"pick": (x, y, z_load), "place": (x, y, z_load)}`` in the *parent* frame, z_load = height of the
    bottom of the hanging load -- stored on the root prim."""
    root = b.group("TowerCrane", pos=pos, yaw=yaw, parent=parent, on_ground=False)
    stage = prim_utils.get_current_stage()

    # ---- static: foundation + mast (colliding) ---------------------------------------------
    with b.batches(root, "base") as m:
        m["concrete"].box((FOUND, FOUND, FOUND_TOP + 0.4), (0.0, 0.0, (FOUND_TOP - 0.4) / 2))
        # fixing angles / anchor plates
        a = MAST_A / 2
        for cx, cy in ((-a, -a), (a, -a), (a, a), (-a, a)):
            m["crane_grey"].box((0.45, 0.45, 0.06), (cx, cy, FOUND_TOP + 0.03))
            m["crane_yellow"].box((0.26, 0.26, 0.55), (cx, cy, FOUND_TOP + 0.3))
    with b.batches(root, "mast") as m:
        _mast(m, FOUND_TOP + 0.55, MAST_TOP)
    with b.batches(root, "mast_detail", collide=False) as m:
        _ladder(m, 0.0, MAST_A / 2 - 0.25, FOUND_TOP + 0.6, MAST_TOP, along="x")
        # rest platforms every ~9 m
        for z in np.arange(FOUND_TOP + 9.0, MAST_TOP - 2.0, 9.0):
            m["crane_grating"].box((MAST_A - 0.2, MAST_A - 0.2, 0.05), (0.0, 0.0, z))
        # base access ladder cage + warning plates
        for s in (-1, 1):
            m["safety_yellow"].box((0.02, 0.9, 0.6), (s * (MAST_A / 2 + 0.08), 0.0, 1.6))
        # site safety fence around the crane base (pipe barricade)
        r = FOUND / 2 + 0.6
        pts = [(-r, -r), (r, -r), (r, r), (-r, r), (-r, -r)]
        for p0, p1 in zip(pts[:-1], pts[1:]):
            _railing(m, p0, p1, 0.0, h=1.2, mat="safety_yellow")
    # cable from the mast top down to the base (power) - visual
    with b.batches(root, "cable", collide=False) as m:
        m["rubber"].segment((MAST_A / 2 + 0.05, 0.3, MAST_TOP), (MAST_A / 2 + 0.05, 0.3, 1.0), 0.02, segments=5)

    # ---- slewing part ---------------------------------------------------------------------
    slew = f"{root}/Slew"
    slew_op = _xf(slew).AddRotateZOp(UsdGeom.XformOp.PrecisionDouble)
    slew_op.Set(0.0)
    z_s, z_j = MAST_TOP, _jib_z0()
    with b.batches(slew, "slew_unit", collide=False) as m:
        # slewing ring + turntable
        m["crane_grey"].cyl(1.0, 0.35, (0.0, 0.0, z_s + 0.18), segments=28)
        m["crane_yellow"].box((2.2, 2.0, SLEW_H - 0.35), (0.0, 0.0, z_s + 0.35 + (SLEW_H - 0.35) / 2))
        # slewing motors
        for s in (-1, 1):
            m["crane_grey"].cyl(0.16, 0.7, (s * 0.85, 0.85, z_s + 0.65), segments=12)
        # operator cab (side of the slewing unit, looking along the jib)
        cab_c = (0.9, -1.55, z_s + 0.1 + 1.1)
        m["crane_white"].box((1.7, 1.25, 2.1), cab_c)
        m["crane_yellow"].box((1.8, 1.35, 0.12), (cab_c[0], cab_c[1], cab_c[2] + 1.1))
        m["crane_grey"].box((1.8, 1.35, 0.15), (cab_c[0], cab_c[1], cab_c[2] - 1.1))
        # cab walkway
        m["crane_grating"].box((2.6, 0.7, 0.05), (0.0, -2.55, z_s + 0.05))
        _railing(m, (-1.3, -2.9), (1.3, -2.9), z_s + 0.05, h=1.0)
    with b.batches(slew, "cab_glass", collide=False) as m:
        g = m["glass"]
        g.box((0.04, 1.05, 1.5), (cab_c[0] + 0.86, cab_c[1], cab_c[2] + 0.15))  # front
        g.box((1.3, 0.04, 1.2), (cab_c[0], cab_c[1] - 0.63, cab_c[2] + 0.3))  # outer side
        g.box((0.9, 0.9, 0.04), (cab_c[0] + 0.3, cab_c[1], cab_c[2] - 1.04))  # floor window
    jib_root = f"{slew}/JibAssembly"
    _set_translate(_xf(jib_root), (0.0, 0.0, z_j))
    with b.batches(jib_root, "jib", collide=False) as m:
        # jib (flat-top: no tower head / tie bars), tapering tip
        _triangular_truss(m, 0.6, JIB_LEN, JIB_W, 0.8, JIB_H, 0.75)
        m["crane_red"].box((0.5, 0.9, 0.8), (JIB_LEN, 0.0, 0.4))
        # jib foot / pivot
        m["crane_yellow"].box((1.4, JIB_W + 0.3, JIB_H + 0.2), (0.0, 0.0, JIB_H / 2))
        # counter-jib: two side girders + cross members + walkway + railings
        for s in (-1, 1):
            m["crane_yellow"].box((CJIB_LEN, 0.18, 0.45), (-CJIB_LEN / 2 - 0.4, s * 0.85, 0.22))
        for x in np.linspace(-0.6, -CJIB_LEN - 0.4, 7):
            m["crane_yellow"].box((0.12, 1.7, 0.12), (x, 0.0, 0.05))
        m["crane_grating"].box((CJIB_LEN, 1.7, 0.04), (-CJIB_LEN / 2 - 0.4, 0.0, 0.47))
        for s in (-1, 1):
            _railing(m, (-0.8, s * 1.0), (-CJIB_LEN - 0.2, s * 1.0), 0.47, h=1.0)
        # winch (drum + motor + gearbox) and electrical cabinet on the counter-jib
        m["crane_grey"].cyl(0.42, 1.2, (-3.0, 0.0, 0.95), axis="Y", segments=20)
        m["steel_dark"].box((0.7, 0.6, 0.6), (-3.0, 0.95, 0.85))
        m["crane_white"].box((1.2, 0.6, 1.4), (-4.9, -0.45, 1.2))
        # walkway along the jib bottom (narrow grating) for the first panels
        m["crane_grating"].box((6.0, 0.45, 0.04), (3.6, 0.0, 0.08))
        # aircraft warning lights + anemometer
        m["crane_red"].sphere(0.12, (JIB_LEN - 0.2, 0.0, 0.95))
        m["crane_red"].sphere(0.12, (-CJIB_LEN - 0.3, 0.0, 1.6))
        m["crane_grey"].segment((-1.2, 0.0, JIB_H), (-1.2, 0.0, JIB_H + 1.4), 0.03)
        m["crane_grey"].cyl(0.18, 0.05, (-1.2, 0.0, JIB_H + 1.42), segments=10)
    with b.batches(jib_root, "counterweight", collide=False) as m:
        for i in range(4):
            x = -CJIB_LEN + 0.15 + i * 0.42
            m["concrete"].box((0.38, 2.0, 2.0), (x, 0.0, -0.45))
        m["crane_red"].box((1.8, 2.04, 0.25), (-CJIB_LEN + 0.78, 0.0, 0.62))

    # ---- trolley + ropes + hook ---------------------------------------------------------
    trolley = f"{slew}/Trolley"
    tr_op = _xf(trolley).AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    tr_op.Set(Gf.Vec3d(8.0, 0.0, z_j))
    with b.batches(trolley, "trolley", collide=False) as m:
        m["crane_yellow"].box((1.3, JIB_W + 0.25, 0.18), (0.0, 0.0, -0.12))
        for sx in (-0.5, 0.5):
            for sy in (-1, 1):
                m["crane_grey"].cyl(0.1, 0.06, (sx, sy * (JIB_W / 2), 0.02), axis="Y", segments=10)
        for sx in (-0.35, 0.35):
            m["crane_grey"].cyl(0.2, 0.08, (sx, 0.0, -TROLLEY_DROP + 0.25), axis="Y", segments=14)
    swing = f"{trolley}/Swing"
    sw_t = _xf(swing)
    sw_t.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(0.0, 0.0, -TROLLEY_DROP))
    sw_op = sw_t.AddRotateXYZOp(UsdGeom.XformOp.PrecisionDouble)
    sw_op.Set(Gf.Vec3d(0.0, 0.0, 0.0))
    ropes = f"{swing}/Ropes"
    rope_op = _xf(ropes).AddScaleOp(UsdGeom.XformOp.PrecisionDouble)
    rope_op.Set(Gf.Vec3d(1.0, 1.0, 10.0))
    with b.batches(ropes, "rope", collide=False) as m:  # unit-length ropes hanging down (scaled in z)
        for sx in (-0.35, 0.35):
            for sy in (-0.12, 0.12):
                m["steel_dark"].cyl(0.011, 1.0, (sx, sy, -0.5), segments=6, caps=False)
    hook = f"{swing}/Hook"
    hook_op = _xf(hook).AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    hook_op.Set(Gf.Vec3d(0.0, 0.0, -10.0))
    with b.batches(hook, "hook", collide=False) as m:
        # bottom block with two sheaves, side plates, hook
        m["crane_yellow"].box((0.95, 0.18, 0.55), (0.0, 0.0, -0.25))
        for sx in (-0.35, 0.35):
            m["crane_grey"].cyl(0.22, 0.12, (sx, 0.0, -0.05), axis="Y", segments=14)
        m["crane_red"].box((0.5, 0.2, 0.18), (0.0, 0.0, -0.62))
        m["steel_dark"].cyl(0.06, 0.35, (0.0, 0.0, -0.85), segments=10)
        m["steel_dark"].frustum(0.12, 0.05, 0.3, (0.0, 0.0, -1.15), axis="X", segments=10)
        # 4-leg sling + rebar bundle load (12 m bars would be too long; 6 m bundle)
        load_z = -3.6
        for sx in (-2.2, 2.2):
            for sy in (-0.25, 0.25):
                m["safety_yellow"].segment((0.0, 0.0, -1.2), (sx, sy, load_z + 0.15), 0.015, segments=5)
        for j in range(5):
            for k in range(3):
                m["rebar"].cyl(0.02, 6.0, (0.0, -0.12 + 0.06 * k + 0.03 * (j % 2), load_z + 0.05 * j), axis="X",
                               segments=6)
        for sx in (-2.2, 2.2):
            m["steel_dark"].box((0.06, 0.3, 0.3), (sx, 0.0, load_z + 0.1))

    # record cycle info for the animator
    rp_ = stage.GetPrimAtPath(root)
    rp_.CreateAttribute(CRANE_ATTR, Sdf.ValueTypeNames.Bool).Set(True)
    if cycle:
        for key in ("pick", "place"):
            rp_.CreateAttribute(f"construction_site:crane_{key}", Sdf.ValueTypeNames.Double3).Set(
                Gf.Vec3d(*cycle[key]))
    rp_.CreateAttribute("construction_site:crane_yaw", Sdf.ValueTypeNames.Double).Set(float(yaw))
    return root


# ---------------------------------------------------------------------------
# animation
# ---------------------------------------------------------------------------


def _smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * t * (t * (6 * t - 15) + 10)  # smootherstep


class _Cycle:
    """Keyframed work cycle in crane coordinates (slew deg, radius m, hook height above ground m)."""

    def __init__(self, pick, place, lift=17.5):
        # lift: travel height of the load bottom (clears the 5F works / scaffold top at ~15.8 m)
        pa, pr, ph = pick
        qa, qr, qh = place
        # continuous motion: every segment overlaps hoist / slew / trolley moves
        self.keys = [
            # time, slew, radius, height
            (0.0, pa, pr, ph),
            (3.0, pa, pr, ph + 0.4),  # take up slack
            (11.0, pa + 0.25 * (qa - pa), pr + 0.2 * (qr - pr), lift),
            (27.0, qa, qr, lift - 1.0),
            (34.0, qa, qr, qh + 0.6),
            (38.0, qa, qr + 0.4, qh),  # set down / adjust
            (41.0, qa, qr + 0.4, qh + 0.8),
            (48.0, qa + 0.3 * (pa - qa), qr + 0.4 + 0.3 * (pr - qr), lift),
            (63.0, pa, pr, lift - 2.0),
            (70.0, pa, pr, ph + 0.5),
            (72.0, pa, pr, ph),
        ]
        self.period = self.keys[-1][0]

    def __call__(self, t):
        t = t % self.period
        for (t0, *a), (t1, *b) in zip(self.keys[:-1], self.keys[1:]):
            if t0 <= t <= t1:
                s = _smooth((t - t0) / (t1 - t0))
                return tuple(x + (y - x) * s for x, y in zip(a, b))
        return tuple(self.keys[-1][1:])


class TowerCraneAnimator:
    """Finds every tower crane on the stage and drives its work cycle (call :meth:`update` every frame)."""

    def __init__(self, stage=None, time_offset: float = 0.0, lift: float = 17.5):
        self.lift = lift
        import omni.usd

        self.stage = stage or omni.usd.get_context().get_stage()
        self.cranes = []
        for prim in self.stage.Traverse():
            attr = prim.GetAttribute(CRANE_ATTR)
            if attr and attr.Get():
                self.cranes.append(self._setup(prim))
        self.t = time_offset

    def _setup(self, prim):
        path = prim.GetPath().pathString
        world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        base = world.ExtractTranslation()
        yaw = math.degrees(prim.GetAttribute("construction_site:crane_yaw").Get() or 0.0)
        root_inv = world.GetInverse()

        def polar(attr_name, default):
            a = prim.GetAttribute(attr_name)
            if not a or a.Get() is None:
                return default
            p = Gf.Vec3d(*a.Get())
            # pick/place are given in the crane's parent frame
            parent_world = UsdGeom.Xformable(prim.GetParent()).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            pw = parent_world.Transform(Gf.Vec3d(p[0], p[1], 0.0))
            loc = root_inv.Transform(pw)
            ang = math.degrees(math.atan2(loc[1], loc[0]))
            r = min(max(math.hypot(loc[0], loc[1]), 3.0), JIB_LEN - 1.0)
            return (ang, r, p[2])

        pick = polar("construction_site:crane_pick", (-60.0, 12.0, 1.0))
        place = polar("construction_site:crane_place", (150.0, 14.0, 13.0))
        # slew the short way round
        d = (place[0] - pick[0] + 180.0) % 360.0 - 180.0
        place = (pick[0] + d, place[1], place[2])

        def op(p, kind):
            for o in UsdGeom.Xformable(self.stage.GetPrimAtPath(p)).GetOrderedXformOps():
                if o.GetOpType() == kind:
                    return o
            raise RuntimeError(f"missing xform op on {p}")

        T = UsdGeom.XformOp
        c = {
            "cycle": _Cycle(pick, place, self.lift),
            "slew": op(f"{path}/Slew", T.TypeRotateZ),
            "trolley": op(f"{path}/Slew/Trolley", T.TypeTranslate),
            "swing": op(f"{path}/Slew/Trolley/Swing", T.TypeRotateXYZ),
            "ropes": op(f"{path}/Slew/Trolley/Swing/Ropes", T.TypeScale),
            "hook": op(f"{path}/Slew/Trolley/Swing/Hook", T.TypeTranslate),
            "z_jib": _jib_z0(),
            "base_z": base[2] - (UsdGeom.Xformable(prim.GetParent()).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()).ExtractTranslation()[2]),
            # pendulum state: angles (rad) about radial / tangential axes and their rates
            "phi": np.zeros(2), "dphi": np.zeros(2), "prev": None,
        }
        self._apply(c, 0.0, 0.0)
        return c

    def _apply(self, c, t, dt):
        ang, r, h = c["cycle"](t)
        rope = max(c["z_jib"] - TROLLEY_DROP - (h - c["base_z"] + LOAD_BELOW_HOOK), 1.0)
        # pendulum driven by trolley (radial) and slew (tangential) accelerations
        if dt > 0:
            a_cur = np.array([r, math.radians(ang) * r])
            if c["prev"] is not None:
                p_prev, v_prev = c["prev"]
                v = (a_cur - p_prev) / dt
                acc = (v - v_prev) / dt
                c["prev"] = (a_cur, v)
            else:
                acc = np.zeros(2)
                c["prev"] = (a_cur, np.zeros(2))
            L = rope + LOAD_BELOW_HOOK * 0.6
            w2 = 9.81 / L
            for _ in range(2):  # 2 sub-steps
                h_dt = dt / 2
                ddphi = -w2 * np.sin(c["phi"]) - np.clip(acc, -3, 3) / L * np.cos(c["phi"]) - 0.25 * c["dphi"]
                c["dphi"] += ddphi * h_dt
                c["phi"] += c["dphi"] * h_dt
            c["phi"] = np.clip(c["phi"], -0.12, 0.12)
        c["slew"].Set(float(ang))
        c["trolley"].Set(Gf.Vec3d(float(r), 0.0, c["z_jib"]))
        # radial sway = rotation about local y, tangential sway = rotation about local x
        c["swing"].Set(Gf.Vec3d(math.degrees(c["phi"][1]), math.degrees(-c["phi"][0]), 0.0))
        c["ropes"].Set(Gf.Vec3d(1.0, 1.0, float(rope)))
        c["hook"].Set(Gf.Vec3d(0.0, 0.0, -float(rope)))

    def update(self, dt: float):
        self.t += dt
        for c in self.cranes:
            self._apply(c, self.t, dt)


# ---------------------------------------------------------------------------
# preview
# ---------------------------------------------------------------------------


def preview(b: SiteBuilder, parent):
    build_tower_crane(b, (0.0, 0.0, 0.0), 0.0, parent=parent,
                      cycle={"pick": (8.0, 9.0, 1.0), "place": (-12.0, 2.0, 12.0)})
    return [((32.0, -30.0, 18.0), (4.0, 0.0, 16.0)), ((6.0, -9.0, 4.0), (0.0, 0.0, 3.0)),
            ((10.0, -8.0, 27.0), (0.0, 0.0, 25.0)), ((-14.0, 10.0, 30.0), (-4.0, 0.0, 25.0))]
