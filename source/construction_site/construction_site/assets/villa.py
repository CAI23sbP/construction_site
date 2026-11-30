"""Five-storey RC villa under construction (piloti parking on 1F, frame topped out to 5F).

Footprint x in [-6, 5], y in [-1, 8] (site frame), front (+ parking) faces south (-y).

State of works (bottom-up, as on a real Korean 빌라 신축 site):
    1F  piloti: chamfered columns with striped guards, granite-clad stair/elevator core with entrance
        canopy and mailboxes, parking bays + wheel stops, ceiling lights, edge ramps (south + east)
    2F  finished: red-brick skin (running bond, soldier courses over the windows) on S/E, painted N/W,
        white PVC double sliding windows with granite sills, French-balcony railing
    3F  brick skin done, window frames set but not glazed, raw concrete N/W
    4F  concrete block infill between the RC columns, precast lintels, EPS insulation boards and the
        first brick courses (racked back) on the south-west
    5F  RC core walls in euroform with walers/ties and starter bars, columns cast (west) / in euroform /
        rebar cages (east), steel props + runners + joists + plywood deck (west half), two-layer slab
        rebar mats with beam stirrups and lap bars at the construction joint, parapet starter bars,
        safety guard rails (N + W), staged materials
Outside: system scaffolding (standards with rosettes, base jacks + sole plates, ledgers, transoms, steel
planks, toe boards, guard rails, diagonal braces, wall ties, internal ladders) with dust netting and a blank
safety banner on the S + E faces; material hoist (lattice mast with ties, cage, landings) on the W face.

Almost all geometry is batched per material (one USD mesh per material and group).
"""

from __future__ import annotations

import math

import numpy as np

from .builder import SiteBuilder
from .buildings import BRICK, Face, box_faces, chamfered_rect, ops, prism, window

X0, X1, Y0, Y1 = -6.0, 5.0, -1.0, 8.0
COLS_X = (-5.8, -2.4, 1.2, 4.8)
COLS_Y = (-0.8, 3.6, 7.8)
FLOOR_H = 2.9
SLAB_T = 0.2
GROUND_TOP = 0.05
CORE = (-6.0, -2.6, 4.4, 8.0)  # stair + elevator core (x0, x1, y0, y1)

BRICK_D = 0.045  # brick skin face in front of the structural face (covers the 25 mm column offset)
TONES = (("brick_facade", 0.55), ("brick", 0.22), ("bld_brick_dark", 0.13), ("bld_brick_light", 0.10))
# openings, b.wall style (centre from the X0 / Y0 end, width, sill, head)
WIN_S = [(2.1, 1.8, 0.9, 2.2), (5.6, 2.2, 0.15, 2.3), (9.0, 1.5, 0.9, 2.2)]
WIN_E = [(2.2, 1.2, 0.9, 2.1), (6.6, 1.2, 0.9, 2.1)]
WIN_N = [(2.0, 0.8, 1.2, 2.1), (4.9, 0.9, 1.2, 2.1), (8.0, 0.9, 1.2, 2.1)]
WIN_W = [(2.4, 1.2, 0.9, 2.1)]
WIN_W_LANDING = [(2.8, 1.4, 0.0, 2.1)]  # temporary hoist landing opening (3F, 4F)
HOIST_LANDING = (-6.72, -6.0, 1.0, 2.7)  # x0, x1, y0, y1


def level(k: int) -> float:
    """Top-of-slab height of floor k (1 = ground floor)."""
    return GROUND_TOP + (k - 1) * FLOOR_H


def _in_core(x, y, margin=0.0):
    return CORE[0] - margin <= x <= CORE[1] + margin and CORE[2] - margin <= y <= CORE[3] + margin


def _shift(face: Face, d: float) -> Face:
    o = face.o + face.n * d
    return Face((o[0], o[1]), (face.u[0], face.u[1]), face.L)


def _faces():
    """S, E, N, W exterior faces of the footprint (N runs from X1 to X0, W from Y1 to Y0)."""
    return box_faces(X0, X1, Y0, Y1)


def _face_ops(face, specs, z0, reverse=False):
    if reverse:
        specs = [(face.L - c, w, s, h) for c, w, s, h in specs]
    return ops(specs, z0)


def _bwall(mb, start, end, z0, height, thickness, openings=()):
    """``SiteBuilder.wall`` into a mesh batch (axis-aligned, openings as (centre, width, sill, head))."""
    (x0, y0), (x1, y1) = start, end
    along_x = abs(x1 - x0) >= abs(y1 - y0)
    total = abs(x1 - x0) if along_x else abs(y1 - y0)
    sign = 1.0 if (x1 - x0 if along_x else y1 - y0) >= 0 else -1.0

    def place(a0, a1, zb, zt):
        if a1 - a0 < 1e-3 or zt - zb < 1e-3:
            return
        c = (a0 + a1) / 2 * sign
        pos = (x0 + c, y0, z0 + (zb + zt) / 2) if along_x else (x0, y0 + c, z0 + (zb + zt) / 2)
        size = (a1 - a0, thickness, zt - zb) if along_x else (thickness, a1 - a0, zt - zb)
        mb.box(size, pos)

    cursor = 0.0
    for c, w, sill, head in sorted(openings):
        a0, a1 = c - w / 2, c + w / 2
        place(cursor, a0, 0.0, height)
        place(a0, a1, 0.0, sill)
        place(a0, a1, head, height)
        cursor = a1
    place(cursor, total, 0.0, height)


def _ramp(mb, p_low, p_high, width, thickness=0.12):
    """``SiteBuilder.ramp`` into a mesh batch: plate whose top surface runs from p_low to p_high."""
    length, yaw, pitch = SiteBuilder._orient(p_low, p_high)
    slope = -pitch
    n = (-math.sin(slope) * math.cos(yaw), -math.sin(slope) * math.sin(yaw), math.cos(slope))
    mid = tuple((a + c) / 2 - nn * thickness / 2 for a, c, nn in zip(p_low, p_high, n))
    mb.box((length, width, thickness), mid, yaw=yaw, pitch=pitch)


def _columns(mb, z0, h):
    for x in COLS_X:
        for y in COLS_Y:
            prism(mb, chamfered_rect(x, y, 0.45, 0.45, 0.03), z0, z0 + h)


def _slab_with_beams(m, k):
    top = level(k)
    cx, cy = (X0 + X1) / 2, (Y0 + Y1) / 2
    C = m["concrete"]
    C.box((X1 - X0 + 0.06, Y1 - Y0 + 0.06, SLAB_T), (cx, cy, top - SLAB_T / 2))
    for y in COLS_Y:
        C.box((X1 - X0, 0.35, 0.35), (cx, y, top - SLAB_T - 0.175))
    for x in COLS_X:
        C.box((0.35, Y1 - Y0, 0.35), (x, cy, top - SLAB_T - 0.175))


def _core(mb, z0, h, outer=False, door_n=True, canopy=None):
    cx0, cx1, cy0, cy1 = CORE
    t = 0.2
    _bwall(mb, (cx0, cy0 + t / 2), (cx1, cy0 + t / 2), z0, h, t, openings=[(2.3, 1.1, 0.0, 2.1)])
    _bwall(mb, (cx1 - t / 2, cy0), (cx1 - t / 2, cy1), z0, h, t)
    _bwall(mb, (cx0, 6.2), (cx0 + 1.8, 6.2), z0, h, t)  # elevator shaft partition
    if outer:
        _bwall(mb, (cx0 + t / 2, cy0), (cx0 + t / 2, cy1), z0, h, t)
        _bwall(mb, (cx0, cy1 - t / 2), (cx1, cy1 - t / 2), z0, h, t,
               openings=[(2.5, 1.2, 0.0, 2.2)] if door_n else ())
    if canopy is not None:
        canopy.box((1.8, 1.0, 0.12), (cx0 + 2.3, cy0 - 0.5, z0 + 2.4))


def _core_faces():
    """S, E, N, W exterior faces of the core box."""
    return box_faces(*CORE)


# ---------------------------------------------------------------------------
# 1F piloti
# ---------------------------------------------------------------------------


def _ground_floor(m, v, rng):
    cx, cy = (X0 + X1) / 2, (Y0 + Y1) / 2
    C = m["concrete"]
    C.box((X1 - X0 + 0.4, Y1 - Y0 + 0.4, 0.15), (cx, cy, GROUND_TOP - 0.075))
    # chamfer ramps along the open (south) side and the east side so wheeled robots roll straight in
    _ramp(C, (cx, Y0 - 0.2 - 0.45, 0.0), (cx, Y0 - 0.2, GROUND_TOP), X1 - X0 + 0.4)
    _ramp(C, (X1 + 0.2 + 0.45, 2.0, 0.0), (X1 + 0.2, 2.0, GROUND_TOP), 4.0)
    h = FLOOR_H - SLAB_T
    _columns(C, GROUND_TOP, h)
    # yellow/black column guards (visual, 5 mm proud)
    for x in COLS_X:
        for y in COLS_Y:
            if _in_core(x, y):
                continue
            for i in range(8):
                v["safety_yellow" if i % 2 == 0 else "paint_black"].box(
                    (0.462, 0.462, 0.125), (x, y, GROUND_TOP + 0.1 + 0.125 * (i + 0.5)))
    _core(C, GROUND_TOP, h, outer=True, canopy=m["concrete_dark"])
    cx0, cx1, cy0, cy1 = CORE
    z0 = GROUND_TOP
    cs, ce, cn, cw = _core_faces()
    # granite cladding on the core faces seen from the parking, paint on the others
    gr = ((v["bld_granite"], 0.55), (v["bld_granite_b"], 0.45))
    door_s = ops([(2.3, 1.1, 0.0, 2.1)], z0)
    door_n = ops([(cn.L - 2.5, 1.2, 0.0, 2.2)], z0)
    for face, opn in ((cs, door_s), (ce, [])):
        face.clad(gr, v["bld_grout"], opn, z0, z0 + h, -0.01, face.L + 0.01, d=0.0, unit=(0.6, 0.4), joint=0.005,
                  bond=0.0, rng=rng)
    for face, opn in ((cn, door_n), (cw, [])):
        face.quads(v["bld_paint_white"], face.solid(opn, z0, z0 + h, 0.0, face.L), 0.03)
    # entrance: aluminium door frame, open glass leaf, mailboxes, canopy light
    A = v["bld_alu_dark"]
    a0, a1, _, zh = door_s[0]
    cs.box(A, a0 - 0.06, a1 + 0.06, zh, zh + 0.06, 0.02, -0.08)
    cs.box(A, a0 - 0.06, a0, z0, zh, 0.02, -0.08)
    cs.box(A, a1, a1 + 0.06, z0, zh, 0.02, -0.08)
    cs.box(v["glass"], a0 + 0.02, a0 + 0.05, z0 + 0.02, zh - 0.03, -0.25, -1.2)
    cs.box(A, a0 + 0.01, a0 + 0.06, z0 + 0.02, zh - 0.03, -1.15, -1.25)
    cs.box(v["bld_alu"], 0.25, 1.15, z0 + 1.0, z0 + 1.55, 0.006, 0.16)
    cs.quads(v["steel_dark"], [(0.3 + 0.22 * i, 0.47 + 0.22 * i, z0 + 1.1 + 0.18 * j, z0 + 1.12 + 0.18 * j)
                               for i in range(4) for j in range(3)], 0.162)
    v["bld_lamp"].box((0.3, 0.3, 0.02), (cx0 + 2.3, cy0 - 0.5, z0 + 2.33))
    an0, an1, _, znh = door_n[0]
    cn.box(A, an0 - 0.06, an1 + 0.06, znh, znh + 0.06, 0.04, -0.08)
    cn.box(A, an0 - 0.06, an0, z0, znh, 0.04, -0.08)
    cn.box(A, an1, an1 + 0.06, z0, znh, 0.04, -0.08)
    v["safety_red"].cyl(0.08, 0.5, (cx1 + 0.1, cy0 + 0.5, z0 + 0.3), segments=12)  # fire extinguisher
    v["safety_red"].box((0.3, 0.02, 0.4), (cx1 + 0.012, cy0 + 1.2, z0 + 1.3), yaw=math.pi / 2)  # hydrant box
    # ceiling lights between the beams
    for x in (-4.1, -0.6, 3.0):
        for y in (1.4, 5.7):
            if not _in_core(x, y, 0.3):
                v["bld_lamp"].box((1.2, 0.12, 0.04), (x, y, level(2) - SLAB_T - 0.02))
    # fascia band at the 2F slab: granite (S/E), painted (N/W)
    for i, face in enumerate(_faces()):
        mat = "bld_granite" if i < 2 else "bld_paint_white"
        face.box(v[mat], -0.06, face.L + 0.06, level(2) - SLAB_T - 0.35, level(2) - SLAB_T, 0.06, -0.25)
    # parking bays, wheel stops, drain grating
    L = v["line_white"]
    for x in (-2.4, 0.1, 2.6, 4.9):
        L.box((0.1, 4.6, 0.005), (x, 1.3, GROUND_TOP + 0.003))
    L.box((7.3, 0.1, 0.005), (1.25, 3.6, GROUND_TOP + 0.003))
    for k in range(6):  # no-parking hatch in front of the core
        v["line_yellow"].box((0.08, 1.2, 0.005), (-4.0 + 0.25 * k, 4.0, GROUND_TOP + 0.003), yaw=0.6)
    for x in (-1.15, 1.35, 3.75):
        m["concrete_dark"].box((0.9, 0.15, 0.1), (x, 3.2, GROUND_TOP + 0.05))
        for dx in (-0.3, 0.0, 0.3):
            v["safety_yellow"].box((0.14, 0.152, 0.03), (x + dx, 3.2, GROUND_TOP + 0.06))
    v["steel_dark"].box((X1 - X0 - 0.6, 0.2, 0.004), (cx, Y0 + 0.25, GROUND_TOP + 0.002))
    for k in range(int((X1 - X0 - 0.6) / 0.1)):
        v["concrete_dark"].box((0.012, 0.18, 0.002), (X0 + 0.35 + 0.1 * k, Y0 + 0.25, GROUND_TOP + 0.005))


# ---------------------------------------------------------------------------
# 2F - 4F facades
# ---------------------------------------------------------------------------


def _soldiers(face, tones, mortar, zone, rng, d):
    """Soldier course (세워쌓기) quads over a window head zone (a0, a1, z0, z1)."""
    a0, a1, z0, z1 = zone
    face.quads(mortar, [zone], d + 0.002)
    s = np.arange(a0, a1 - 0.03, 0.067)
    rects = np.stack([s, np.minimum(s + 0.057, a1), np.full(len(s), z0 + 0.005), np.full(len(s), z1 - 0.005)], 1)
    w = np.array([t[1] for t in tones])
    idx = rng.choice(len(tones), size=len(rects), p=w / w.sum())
    for i, (mb, _) in enumerate(tones):
        face.quads(mb, rects[idx == i], d + 0.008)


def _railing(face, v, a0, a1, zb, zt, d=0.06):
    """French-balcony railing in front of a tall window."""
    A = v["bld_alu_dark"]
    face.box(A, a0, a1, zt - 0.05, zt, d, d + 0.06)
    face.box(A, a0, a1, zb, zb + 0.04, d + 0.01, d + 0.05)
    for a in np.arange(a0 + 0.06, a1 - 0.03, 0.11):
        face.box(A, a - 0.008, a + 0.008, zb + 0.04, zt - 0.05, d + 0.022, d + 0.038)
    for a in (a0 + 0.02, a1 - 0.02):
        face.box(A, a - 0.02, a + 0.02, zt - 0.06, zt - 0.02, 0.0, d)
        face.box(A, a - 0.02, a + 0.02, zb, zb + 0.04, 0.0, d)


def _facade_floor(m, v, k, rng):
    z0, zt = level(k), level(k + 1) - SLAB_T
    t = 0.2
    S, E, N, W = _faces()
    o = {
        "S": _face_ops(S, WIN_S, z0),
        "E": _face_ops(E, WIN_E, z0),
        "N": _face_ops(N, WIN_N, z0, reverse=True),
        "W": _face_ops(W, WIN_W if k == 2 else WIN_W_LANDING, z0, reverse=True),
    }
    tones = [(v[n_], w_) for n_, w_ in TONES]
    if k in (2, 3):
        glazed = k == 2
        for key, face in (("S", S), ("E", E)):
            opn = o[key]
            face.wall(m["brick_facade"], opn, z0, zt, BRICK_D, -t, -BRICK_D, face.L + BRICK_D)
            heads = [(a0 - 0.1, a1 + 0.1, zh, zh + 0.2) for a0, a1, _, zh in opn]
            face.clad(tones, v["mortar"], opn + heads, z0 - SLAB_T, zt, -BRICK_D - 0.01, face.L + BRICK_D + 0.01,
                      d=BRICK_D, rng=rng, course0=level(2) - SLAB_T)
            fb = _shift(face, BRICK_D)
            for zone in heads:
                _soldiers(fb, tones, v["mortar"], zone, rng, 0.0)
            for op in opn:
                tall = op[2] - z0 < 0.5
                window(fb, v, op, frame="bld_pvc_white", glass="glass" if glazed else None,
                       sill=None if tall else "bld_granite", recess=0.13, kind="slide" if glazed else "frame",
                       curtain=("bld_curtain" if (glazed and rng.random() < 0.4) else None),
                       curtain_frac=float(rng.uniform(0.3, 0.6)))
                if tall:
                    fb.box(v["bld_granite"], op[0] - 0.02, op[1] + 0.02, op[2] - 0.03, op[2], 0.03, -0.13)
                    _railing(fb, v, op[0] + 0.03, op[1] - 0.03, op[2] + 0.05, z0 + 1.2)
        for key, face in (("N", N), ("W", W)):
            opn = o[key]
            if glazed:
                face.wall(m["bld_paint_white"], opn, z0, zt, 0.03, -t)
                fp = _shift(face, 0.03)
                fp.quads(v["bld_paint_white"], [(0.0, face.L, z0 - SLAB_T, z0)], 0.004)
                for op in opn:
                    window(fp, v, op, frame="bld_pvc_white", glass="glass", sill="bld_granite", recess=0.1)
            else:
                face.wall(m["concrete"], opn, z0, zt, 0.0, -t)
    else:  # 4F: block infill between the columns, lintels, insulation + first brick courses
        btones = ((v["block"], 0.6), (v["bld_block_light"], 0.4))
        for key, face in (("S", S), ("E", E), ("N", N), ("W", W)):
            opn = o[key]
            face.wall(m["block"], opn, z0, zt, 0.0, -0.19)
            lint = [(a0 - 0.15, a1 + 0.15, zh, zh + 0.19) for a0, a1, _, zh in opn]
            face.clad(btones, v["bld_mortar_grey"], opn + lint, z0, zt, 0.0, face.L, d=0.0, unit=(0.4, 0.2),
                      joint=0.01, rng=rng)
            for zone in lint:
                face.box(v["concrete"], zone[0], zone[1], zone[2], zone[3], 0.012, -0.19)
        # EPS boards on the south-west part, brick skin started from the slab edge, racked back
        ins = [r for r in S.solid(o["S"], z0 - SLAB_T, zt, -BRICK_D, 4.4)]
        for r in ins:
            S.box(v["bld_insulation"], r[0], r[1], r[2], r[3], 0.0, 0.04)
        S.quads(v["bld_grout"], [(a - 0.004, a + 0.004, z0 - SLAB_T, zt) for a in np.arange(0.9, 4.4, 0.9)
                                 if not any(oa0 < a < oa1 for oa0, oa1, _, _ in o["S"])], 0.041)
        S.quads(v["bld_grout"], [(r[0], r[1], z - 0.004, z + 0.004) for r in ins
                                 for z in np.arange(z0 - SLAB_T + 0.6, zt, 0.6) if r[2] < z < r[3]], 0.041)
        for j in range(12):
            zc = z0 - SLAB_T + j * BRICK[1]
            S.clad(tones, v["mortar"], [], zc, zc + BRICK[1], -BRICK_D - 0.01, 3.2 - 0.1 * j, d=BRICK_D, rng=rng,
                   course0=z0 - SLAB_T)
            S.box(m["brick_facade"], -BRICK_D, 3.2 - 0.1 * j, zc, zc + BRICK[1], BRICK_D, 0.041)
    _ac_sleeves(v, k)


def _ac_sleeves(v, k):
    """PVC sleeves for the future AC pipes (one per flat, east face)."""
    E = _faces()[1]
    E.seg(v["bld_pvc_grey"], 4.4, -0.1, level(k) + 0.3, 4.4, BRICK_D + 0.03 if k < 4 else 0.03, level(k) + 0.3,
          0.04, segments=10)


# ---------------------------------------------------------------------------
# 5F works
# ---------------------------------------------------------------------------


def _column_form(m, v, x, y, z0, zt):
    """Column boxed in euroform: coated plywood faces, steel frame ribs, column clamps."""
    prism(m["concrete"], chamfered_rect(x, y, 0.45, 0.45, 0.03), z0, zt)
    for f in box_faces(x - 0.225, x + 0.225, y - 0.225, y + 0.225):
        rows = [(z0, z0 + 1.2), (z0 + 1.2, z0 + 2.4), (z0 + 2.4, zt)]
        for zb, ztop in rows:
            f.box(v["bld_form_face"], -0.012, f.L + 0.012, zb + 0.002, ztop - 0.002, 0.0, 0.012)
            for z_ in (zb + 0.002, ztop - 0.042):
                f.box(v["euroform"], -0.012, f.L + 0.012, z_, z_ + 0.04, 0.012, 0.075)
            f.box(v["euroform"], -0.012, 0.028, zb, ztop, 0.012, 0.075)
            f.box(v["euroform"], f.L - 0.028, f.L + 0.012, zb, ztop, 0.012, 0.075)
        for z in (z0 + 0.3, z0 + 0.9, z0 + 1.5, z0 + 2.1):
            f.box(v["steel_dark"], -0.16, f.L + 0.16, z - 0.04, z + 0.04, 0.075, 0.12)


def _column_cage(v, x, y, z0, zt):
    """Column rebar cage (12 main bars, hoops @150) waiting for its forms, lap length above the deck."""
    R = v["rebar"]
    pts = set()
    for p in (-0.175, -0.058, 0.058, 0.175):
        pts |= {(p, -0.175), (p, 0.175), (-0.175, p), (0.175, p)}
    for dx, dy in sorted(pts):
        R.segment((x + dx, y + dy, z0 - 0.02), (x + dx, y + dy, zt + 0.9), 0.011, segments=6)
    s = 0.19
    corners = [(-s, -s), (s, -s), (s, s), (-s, s)]
    for zz in np.arange(z0 + 0.1, zt + 0.2, 0.15):
        for i in range(4):
            (ax, ay), (bx, by) = corners[i - 1], corners[i]
            R.segment((x + ax, y + ay, zz), (x + bx, y + by, zz), 0.005, segments=4, caps=False)
        R.segment((x - s, y + 0.06, zz + 0.02), (x - s + 0.12, y + 0.06, zz + 0.02), 0.004, segments=4)
    v["concrete_dark"].box((0.5, 0.5, 0.03), (x, y, z0 + 0.015))  # kicker


def _core_forms(v, z0, zt, door):
    """Euroform panels (600 x 1200) with walers and form ties on the outside of the RC core walls."""
    for fi, f in enumerate(_core_faces()):
        opn = door if fi == 0 else []
        ncol = int(round(f.L / 0.6))
        pw = f.L / ncol
        for i in range(ncol):
            pa0, pa1 = i * pw, (i + 1) * pw
            for zb in (z0, z0 + 1.2, z0 + 2.4):
                ztop = min(zb + 1.2, zt)
                if any(pa1 > o0 and pa0 < o1 and ztop > ob and zb < ot for o0, o1, ob, ot in opn):
                    continue
                f.box(v["bld_form_face"], pa0 + 0.002, pa1 - 0.002, zb + 0.002, ztop - 0.002, 0.0, 0.012)
                f.box(v["euroform"], pa0, pa1, zb, zb + 0.035, 0.012, 0.065)
                f.box(v["euroform"], pa0, pa1, ztop - 0.035, ztop, 0.012, 0.065)
                f.box(v["euroform"], pa0, pa0 + 0.035, zb, ztop, 0.012, 0.065)
                f.box(v["euroform"], pa1 - 0.035, pa1, zb, ztop, 0.012, 0.065)
        for z in (z0 + 0.35, z0 + 1.35, z0 + 2.35):
            segs = [(-0.1, f.L + 0.1)]
            for o0, o1, ob, ot in opn:
                if ob < z < ot:
                    segs = [(-0.1, o0 - 0.05), (o1 + 0.05, f.L + 0.1)]
            for s0, s1 in segs:
                for dz in (0.0, 0.065):
                    f.seg(v["steel_pipe"], s0, 0.09, z + dz, s1, 0.09, z + dz, 0.024, segments=8)
                for a in np.arange(s0 + 0.4, s1 - 0.1, 0.6):
                    f.box(v["steel_dark"], a - 0.035, a + 0.035, z - 0.02, z + 0.085, 0.115, 0.13)
                    f.seg(v["steel_dark"], a, 0.065, z + 0.032, a, 0.16, z + 0.032, 0.008, segments=5)


def _guard_rail(m, v, p0, p1, z0, gaps=()):
    """Safety guard rail (안전난간): posts <= 1.5 m, top rail 1.1 m, mid rail, 12 cm toe board."""
    (x0, y0), (x1, y1) = p0, p1
    along_x = abs(x1 - x0) > abs(y1 - y0)
    lo, hi = (min(x0, x1), max(x0, x1)) if along_x else (min(y0, y1), max(y0, y1))
    c = y0 if along_x else x0
    ranges = [(lo, hi)]
    for g0, g1 in gaps:
        nr = []
        for r0, r1 in ranges:
            if g1 <= r0 or g0 >= r1:
                nr.append((r0, r1))
            else:
                if g0 > r0:
                    nr.append((r0, g0))
                if g1 < r1:
                    nr.append((g1, r1))
        ranges = nr

    def P(s, z):
        return (s, c, z) if along_x else (c, s, z)

    Y, Yv = m["safety_yellow"], v["safety_yellow"]
    for r0, r1 in ranges:
        n = max(1, int(math.ceil((r1 - r0) / 1.5)))
        for i in range(n + 1):
            s = r0 + (r1 - r0) * i / n
            Y.segment(P(s, z0), P(s, z0 + 1.2), 0.024, segments=8)
            Yv.box((0.12, 0.12, 0.02), P(s, z0 + 0.01))
        Y.segment(P(r0, z0 + 1.1), P(r1, z0 + 1.1), 0.024, segments=8)
        Yv.segment(P(r0, z0 + 0.55), P(r1, z0 + 0.55), 0.024, segments=8)
        size = (r1 - r0, 0.02, 0.12) if along_x else (0.02, r1 - r0, 0.12)
        v["timber"].box(size, P((r0 + r1) / 2, z0 + 0.07))


def _top_floor_works(m, v, rng):
    z0 = level(5)
    h = FLOOR_H - SLAB_T
    zt = z0 + h  # slab soffit = top of the deck plywood
    C = m["concrete"]
    for x in COLS_X:
        for y in COLS_Y:
            if x < 0:
                prism(C, chamfered_rect(x, y, 0.45, 0.45, 0.03), z0, zt)
            elif x < 3.0:
                _column_form(m, v, x, y, z0, zt)
            else:
                _column_cage(v, x, y, z0, zt)
    # RC stair/elevator core walls (incl. its outer N/W walls) in euroform, starter bars for the penthouse
    _core(C, z0, h, outer=True, door_n=False)
    _core_forms(v, z0, zt, ops([(2.3, 1.1, 0.0, 2.1)], z0))
    R = v["rebar"]
    cx0, cx1, cy0, cy1 = CORE
    for (ax, ay), (bx, by) in (((cx0, cy0 + 0.1), (cx1, cy0 + 0.1)), ((cx1 - 0.1, cy0), (cx1 - 0.1, cy1)),
                               ((cx0, cy1 - 0.1), (cx1, cy1 - 0.1)), ((cx0 + 0.1, cy0), (cx0 + 0.1, cy1))):
        L = math.hypot(bx - ax, by - ay)
        ux, uy = (bx - ax) / L, (by - ay) / L
        for s in np.arange(0.1, L - 0.05, 0.2):
            for off in (-0.05, 0.05):
                px, py = ax + ux * s - uy * off, ay + uy * s + ux * off
                R.segment((px, py, zt - 0.05), (px, py, level(6) + 1.0), 0.008, segments=5, caps=False)
        for zz in (zt + 0.4, zt + 0.8):
            for off in (-0.05, 0.05):
                R.segment((ax - uy * off, ay + ux * off, zz), (bx - uy * off, by + ux * off, zz), 0.006, segments=4,
                          caps=False)
    # deck areas west of the construction joint (x = -0.6), stairwell over the core left open
    xj = -0.6
    areas = [(X0 - 0.03, xj, Y0 - 0.03, cy0), (cx1, xj, cy0, Y1 + 0.03)]
    plys = ("plywood", "bld_ply_used", "bld_ply_used", "bld_form_face")
    for ax0, ax1, ay0, ay1 in areas:
        nx, ny = int(math.ceil((ax1 - ax0) / 1.22)), int(math.ceil((ay1 - ay0) / 2.44))
        for i in range(nx):
            for j in range(ny):
                sx0, sy0 = ax0 + i * 1.22, ay0 + j * 2.44
                sx1, sy1 = min(sx0 + 1.22, ax1), min(sy0 + 2.44, ay1)
                m[plys[int(rng.integers(len(plys)))]].box((sx1 - sx0 - 0.004, sy1 - sy0 - 0.004, 0.018),
                                                          ((sx0 + sx1) / 2, (sy0 + sy1) / 2, zt - 0.009))
        for y in np.arange(ay0 + 0.15, ay1, 0.3):  # joists (장선)
            v["timber"].box((ax1 - ax0, 0.05, 0.1), ((ax0 + ax1) / 2, y, zt - 0.068))
    # runners (멍에, double square pipes) + steel pipe props with base plates, U-heads and bracing
    ptop = zt - 0.218
    xs = [-5.55 + 0.9 * i for i in range(6)]
    ys = [-0.55 + 0.9 * j for j in range(10)]
    for x in xs:
        ylo, yhi = (Y0, cy0) if x < cx1 else (Y0, Y1)
        for dx in (-0.03, 0.03):
            v["steel_dark"].box((0.05, yhi - ylo, 0.1), (x + dx, (ylo + yhi) / 2, ptop + 0.05))
        line = [y for y in ys if ylo + 0.2 < y < yhi - 0.2 and not any(math.hypot(x - cx, y - cy) < 0.45
                                                                         for cx in COLS_X for cy in COLS_Y)]
        for y in line:
            v["steel_dark"].box((0.14, 0.14, 0.008), (x, y, z0 + 0.004))
            v["steel_pipe"].cyl(0.03, 1.7, (x, y, z0 + 0.008 + 0.85), segments=10)
            v["steel_pipe"].cyl(0.023, ptop - z0 - 1.5, (x, y, (z0 + 1.5 + ptop) / 2), segments=8)
            v["steel_dark"].box((0.11, 0.02, 0.02), (x, y, z0 + 1.73))
            v["steel_dark"].box((0.14, 0.14, 0.01), (x, y, ptop - 0.005))
        if line:
            v["steel_pipe"].segment((x + 0.045, line[0], z0 + 1.4), (x + 0.045, line[-1], z0 + 1.4), 0.024)
    for y in ys[::3]:
        if y < cy0:
            v["steel_pipe"].segment((xs[0], y + 0.045, z0 + 1.55), (xs[-1], y + 0.045, z0 + 1.55), 0.024)
    # two-layer slab rebar mats, lap bars past the joint, spacers and chairs
    for ax0, ax1, ay0, ay1 in areas:
        for zb_, sp in ((zt + 0.035, 0.2), (zt + 0.16, 0.25)):
            for y in np.arange(ay0 + 0.08, ay1 - 0.03, sp):
                R.segment((ax0 + 0.06, y, zb_), (ax1 + 0.6, y, zb_), 0.0065, segments=5, caps=False)
            for x in np.arange(ax0 + 0.08, ax1 - 0.03, sp):
                R.segment((x, ay0 + 0.06, zb_ + 0.013), (x, ay1 - 0.06, zb_ + 0.013), 0.0065, segments=5,
                          caps=False)
        for x in np.arange(ax0 + 0.5, ax1, 1.0):
            for y in np.arange(ay0 + 0.5, ay1, 1.0):
                v["concrete_dark"].box((0.05, 0.05, 0.03), (x, y, zt + 0.015))
                v["steel_dark"].box((0.02, 0.3, 0.12), (x + 0.3, y, zt + 0.1))
    # beam stirrups (tops) and top bars along the column lines
    lines = [((X0, -0.8), (xj, -0.8)), ((X0, 3.6), (xj, 3.6)), ((cx1, 7.8), (xj, 7.8)),
             ((-5.8, Y0), (-5.8, cy0)), ((-2.4, Y0), (-2.4, Y1))]
    for (ax, ay), (bx, by) in lines:
        L = math.hypot(bx - ax, by - ay)
        ux, uy = (bx - ax) / L, (by - ay) / L
        for s in np.arange(0.1, L, 0.2):
            px, py = ax + ux * s, ay + uy * s
            pa = (px - uy * 0.14, py + ux * 0.14)
            pb = (px + uy * 0.14, py - ux * 0.14)
            R.segment((pa[0], pa[1], zt), (pa[0], pa[1], zt + 0.18), 0.005, segments=4, caps=False)
            R.segment((pb[0], pb[1], zt), (pb[0], pb[1], zt + 0.18), 0.005, segments=4, caps=False)
            R.segment((pa[0], pa[1], zt + 0.18), (pb[0], pb[1], zt + 0.18), 0.005, segments=4, caps=False)
        for off in (-0.12, -0.04, 0.04, 0.12):
            R.segment((ax - uy * off, ay + ux * off, zt + 0.165), (bx - uy * off, by + ux * off, zt + 0.165), 0.011,
                      segments=6, caps=False)
    # edge forms with cleats, stop-end at the construction joint
    P = m["plywood"]
    T = v["timber"]
    edges = [((X0 - 0.03, Y0 - 0.039), (xj, Y0 - 0.039)), ((X0 - 0.039, Y0 - 0.03), (X0 - 0.039, cy0)),
             ((cx1, Y1 + 0.039), (xj, Y1 + 0.039))]
    for (ax, ay), (bx, by) in edges:
        if abs(by - ay) < 1e-6:
            P.box((abs(bx - ax), 0.018, 0.25), ((ax + bx) / 2, ay, zt + 0.125))
            out = -1.0 if ay < 0 else 1.0
            for x in np.arange(min(ax, bx) + 0.3, max(ax, bx), 0.6):
                T.box((0.05, 0.05, 0.3), (x, ay + out * 0.034, zt + 0.13))
        else:
            P.box((0.018, abs(by - ay), 0.25), (ax, (ay + by) / 2, zt + 0.125))
            for y in np.arange(min(ay, by) + 0.3, max(ay, by), 0.6):
                T.box((0.05, 0.05, 0.3), (ax - 0.034, y, zt + 0.13))
    P.box((0.018, Y1 - Y0, 0.2), (xj + 0.009, (Y0 + Y1) / 2, zt + 0.1))
    # parapet starter bars along the deck edges
    for x in np.arange(X0 + 0.1, xj - 0.05, 0.25):
        R.segment((x, Y0 + 0.08, zt + 0.03), (x, Y0 + 0.08, zt + 0.85), 0.007, segments=5, caps=False)
    for y in np.arange(Y0 + 0.1, cy0, 0.25):
        R.segment((X0 + 0.08, y, zt + 0.03), (X0 + 0.08, y, zt + 0.85), 0.007, segments=5, caps=False)
    for x in np.arange(cx1 + 0.1, xj - 0.05, 0.25):
        R.segment((x, Y1 - 0.08, zt + 0.03), (x, Y1 - 0.08, zt + 0.85), 0.007, segments=5, caps=False)
    # wall rebar standing on the south edge of the east half (between the east columns)
    for x in np.arange(1.5, 4.55, 0.2):
        for y in (Y0 + 0.06, Y0 + 0.16):
            R.segment((x, y, z0 - 0.02), (x, y, zt + 0.3), 0.007, segments=5, caps=False)
    for z in np.arange(z0 + 0.2, zt, 0.25):
        for y in (Y0 + 0.04, Y0 + 0.18):
            R.segment((1.45, y, z), (4.55, y, z), 0.006, segments=4, caps=False)
    # guard rails on the open N/W slab edges (S/E have scaffolding), gap at the hoist landing
    _guard_rail(m, v, (cx1, Y1 + 0.05), (X1, Y1 + 0.05), z0)
    _guard_rail(m, v, (X0 - 0.05, Y0), (X0 - 0.05, cy0), z0, gaps=[(HOIST_LANDING[2], HOIST_LANDING[3])])
    # materials staged on the slab
    for dx in (-1.6, 0.0, 1.6):
        v["timber"].box((0.1, 0.6, 0.08), (2.5 + dx, 2.2, z0 + 0.04))
    for i in range(16):
        R.cyl(0.0125, 4.0, (2.5, 2.2 - 0.18 + 0.024 * (i % 8), z0 + 0.093 + 0.024 * (i // 8)), axis="X",
              segments=6)
    C.box((3.6, 0.3, 0.05), (2.5, 2.2, z0 + 0.025))
    for i in range(8):
        m["euroform" if i % 2 else "bld_form_face"].box((1.2, 0.6, 0.065), (2.6, 5.6, z0 + 0.0325 + 0.065 * i))
    for i in range(10):
        m["plywood" if i % 3 else "bld_ply_used"].box((2.44, 1.22, 0.019), (1.4, 0.6, z0 + 0.0095 + 0.019 * i),
                                                      yaw=0.01 * (i % 3))
    for i in range(6):
        v["timber"].box((3.0, 0.09, 0.09), (3.0, 4.2 + 0.1 * i, z0 + 0.045))
    v["rubber"].frustum(0.25, 0.3, 0.3, (0.6, 6.5, z0 + 0.15), segments=14)  # mortar tub


# ---------------------------------------------------------------------------
# Scaffolding
# ---------------------------------------------------------------------------


def _scaffold_run(m, v, start, end, outward, top_z, levels, bay=1.83, depth=0.9, gap=0.3, net_from=2.0,
                  ends=(True, True), ladder_bay=None, deck_dz=0.0, net_ext=(0.0, 0.0), banner=None, tie_every=2):
    """System scaffold (시스템비계) along an axis-aligned facade line from ``start`` to ``end``.

    ``outward``: unit (nx, ny) pointing away from the building. Ground level is kept open (no members
    between 0.15 m and the first lift except the standards) so robots/people pass between the standards.
    """
    (sx, sy), (ex, ey) = start, end
    length = abs(ex - sx) + abs(ey - sy)
    ux, uy = (ex - sx) / length, (ey - sy) / length
    assert abs(outward[0] - uy) < 1e-6 and abs(outward[1] + ux) < 1e-6, "outward must be right of start->end"
    f = Face((sx, sy), (ux, uy), length)
    n_bays = max(1, round(length / bay))
    bay = length / n_bays
    r = 0.024
    rows = (gap, gap + depth)
    do = gap + depth
    P, Pv, Dk = m["steel_pipe"], v["steel_pipe"], v["steel_dark"]
    # standards on base jacks + sole plates, rosettes every 0.5 m
    for i in range(n_bays + 1):
        a = i * bay
        for d in rows:
            f.seg(P, a, d, 0.3, a, d, top_z, r, segments=10)
            f.seg(P, a, d, 0.045, a, d, 0.32, 0.016, segments=6)
            x, y, _ = f.p(a, d)
            v["timber"].box((0.16, 0.16, 0.04), (x, y, 0.02), yaw=f.yaw)
            Dk.box((0.15, 0.15, 0.006), (x, y, 0.043), yaw=f.yaw)
            Dk.box((0.09, 0.09, 0.03), (x, y, 0.26), yaw=f.yaw + 0.4)
            for z in np.arange(0.5, top_z - 0.1, 0.5):
                Pv.frustum(0.055, 0.05, 0.014, (x, y, z), segments=8)
    for li, z in enumerate(levels):
        zd = z + r + deck_dz
        for d in rows:
            f.seg(P, 0.0, d, z, length, d, z, r, segments=8)
        for i in range(n_bays + 1):
            f.seg(P, i * bay, gap, z, i * bay, do, z, r, segments=8)
        for i in range(n_bays):
            for k in range(2):
                d0 = gap + 0.05 + k * 0.405
                f.box(m["bld_plank"], i * bay + 0.03, (i + 1) * bay - 0.03, zd, zd + 0.04, d0, d0 + 0.395)
                for a_ in (i * bay + 0.03, (i + 1) * bay - 0.06):
                    f.box(Dk, a_, a_ + 0.03, zd - 0.015, zd + 0.042, d0 + 0.03, d0 + 0.365)
            if ladder_bay == i and li > 0:
                f.box(Dk, i * bay + 0.9, i * bay + 1.55, zd + 0.04, zd + 0.046, gap + 0.45, do - 0.04)
        f.seg(Pv, 0.0, do, z + 0.5, length, do, z + 0.5, r, segments=8)
        f.seg(P, 0.0, do, z + 1.0, length, do, z + 1.0, r, segments=8)
        f.box(v["bld_plank"], 0.0, length, zd + 0.04, zd + 0.19, do - 0.045, do - 0.027)
        for e, a in zip(ends, (0.0, length)):
            if e:
                for dz in (0.5, 1.0):
                    f.seg(Pv, a, gap, z + dz, a, do, z + dz, r, segments=8)
        if li % 2 == 1:  # wall ties (벽이음)
            for i in range(0, n_bays + 1, tie_every):
                f.seg(Pv, i * bay, gap, z + 0.35, i * bay, 0.06, z + 0.35, 0.021, segments=8)
                f.box(Dk, i * bay - 0.06, i * bay + 0.06, z + 0.29, z + 0.41, BRICK_D + 0.005, 0.06)
    # diagonal braces on the outer face, alternating (from the first lift up)
    for i in range(n_bays):
        for k in range(len(levels) - 1):
            a0, a1 = (i * bay, (i + 1) * bay) if (i + k) % 2 == 0 else ((i + 1) * bay, i * bay)
            f.seg(Pv, a0, do + 0.05, levels[k], a1, do + 0.05, levels[k + 1], r * 0.8, segments=6)
    # internal ladders between the lifts
    if ladder_bay is not None:
        i = ladder_bay
        dc = gap + 0.65
        for li in range(len(levels) - 1):
            za, zb = levels[li] + r + 0.04 + deck_dz, levels[li + 1] + r + 0.04 + deck_dz
            a0, a1 = i * bay + 0.3, i * bay + 1.35
            slope = (zb - za) / (a1 - a0)
            for dd in (dc - 0.2, dc + 0.2):
                f.seg(Pv, a0, dd, za, a1 + 0.9 / slope, dd, zb + 0.9, 0.02, segments=6)
            for z in np.arange(za + 0.3, zb, 0.3):
                a = a0 + (z - za) / slope
                f.seg(Pv, a, dc - 0.2, z, a, dc + 0.2, z, 0.014, segments=5)
    # dust netting (분진망) panels per bay and lift, visual only
    dn = do + 0.12
    zs = [net_from] + [z for z in levels if z > net_from + 0.3] + [top_z]
    for i in range(n_bays):
        a0 = i * bay + 0.01 - (net_ext[0] if i == 0 else 0.0)
        a1 = (i + 1) * bay - 0.01 + (net_ext[1] if i == n_bays - 1 else 0.0)
        for z0_, z1_ in zip(zs[:-1], zs[1:]):
            f.box(v["netting"], a0, a1, z0_ + 0.01, z1_ - 0.01, dn - 0.005, dn + 0.005)
    for z in zs:
        f.seg(Dk, -net_ext[0], dn - 0.012, z, length + net_ext[1], dn - 0.012, z, 0.005, segments=4)
    if banner is not None:  # blank safety banner (white with a green band and border)
        ac, zc, bw, bh = banner
        f.box(v["safety_white"], ac - bw / 2, ac + bw / 2, zc - bh / 2, zc + bh / 2, dn + 0.006, dn + 0.012)
        f.box(v["sign_green"], ac - bw / 2 + 0.1, ac + bw / 2 - 0.1, zc + bh / 2 - 0.35, zc + bh / 2 - 0.1,
              dn + 0.012, dn + 0.016)
        for a_, b_, z_, w_ in ((ac - bw / 2, ac + bw / 2, zc - bh / 2, 0.06), (ac - bw / 2, ac + bw / 2,
                                                                                zc + bh / 2 - 0.06, 0.06)):
            f.box(v["sign_green"], a_, b_, z_, z_ + w_, dn + 0.012, dn + 0.016)
        for a_ in (ac - bw / 2, ac + bw / 2 - 0.06):
            f.box(v["sign_green"], a_, a_ + 0.06, zc - bh / 2, zc + bh / 2, dn + 0.012, dn + 0.016)
    return f, bay


# ---------------------------------------------------------------------------
# Material hoist
# ---------------------------------------------------------------------------


def _hoist(m, v):
    """Construction hoist: lattice mast tied to the west face, cage beside the mast, landings at 3F-5F."""
    mx, my = -7.6, 0.62
    H = level(6) + 2.0
    s = 0.45
    Y, Yv, Dk = m["safety_yellow"], v["safety_yellow"], v["steel_dark"]
    m["steel_dark"].box((2.8, 2.8, 0.2), (-7.5, 1.6, 0.1))
    chords = [(mx + dx, my + dy) for dx, dy in ((-s / 2, -s / 2), (s / 2, -s / 2), (s / 2, s / 2), (-s / 2, s / 2))]
    for cx, cy in chords:
        Y.cyl(0.03, H - 0.2, (cx, cy, 0.2 + (H - 0.2) / 2), segments=10)
    sec = 1.508
    nsec = int((H - 0.2) / sec)
    for k in range(nsec + 1):
        z = 0.2 + k * sec
        for i in range(4):
            (ax, ay), (bx, by) = chords[i - 1], chords[i]
            Yv.segment((ax, ay, z), (bx, by, z), 0.016, segments=6)
            if k < nsec:
                Yv.segment((ax, ay, z), (bx, by, z + sec / 2), 0.013, segments=5)
                Yv.segment((bx, by, z + sec / 2), (ax, ay, z + sec), 0.013, segments=5)
        Dk.box((s + 0.1, s + 0.1, 0.02), (mx, my, z))
    Dk.box((0.06, 0.035, H - 0.4), (mx, my + s / 2 + 0.04, 0.4 + (H - 0.4) / 2))  # rack
    # mast ties to the slab edges
    for k in range(2, 6):
        z = level(k) - 0.4
        for (cx, cy), ty in ((chords[1], my - 0.2), (chords[2], my + 0.2)):
            Dk.segment((cx, cy, z), (X0 - 0.06, ty, z), 0.03, segments=8)
        Dk.segment((chords[1][0], chords[1][1], z), (X0 - 0.06, my + 0.2, z), 0.02, segments=6)
        Dk.box((0.04, 0.6, 0.25), (X0 - 0.03, my, z))
    # cage
    cx0, cx1, cy0, cy1 = -8.5, -6.75, 0.95, 2.75
    zb, zt = 0.35, 2.75
    G = m["paint_gray"]
    G.box((cx1 - cx0, cy1 - cy0, 0.06), ((cx0 + cx1) / 2, (cy0 + cy1) / 2, zb - 0.03))
    G.box((cx1 - cx0 + 0.04, cy1 - cy0 + 0.04, 0.05), ((cx0 + cx1) / 2, (cy0 + cy1) / 2, zt + 0.025))
    for x in (cx0, (cx0 + cx1) / 2, cx1):
        for y in (cy0, cy1):
            G.box((0.06, 0.06, zt - zb), (x, y, (zb + zt) / 2))
    cage = box_faces(cx0, cx1, cy0, cy1)
    doors = {1: (0.2, cage[1].L - 0.2), 3: (0.2, cage[3].L - 0.2)}  # E (towards the building) + W doors
    for fi, f in enumerate(cage):
        dr = doors.get(fi)
        spans = [(0.03, f.L - 0.03)] if dr is None else [(0.03, dr[0]), (dr[1], f.L - 0.03)]
        for a0, a1 in spans:
            f.box(m["paint_white"], a0, a1, zb, zb + 1.1, 0.0, -0.02)
            f.box(m["bld_mesh"], a0, a1, zb + 1.1, zt, -0.005, -0.015)
            f.box(G, a0, a1, zb + 1.08, zb + 1.13, 0.0, -0.03)
        if dr is not None:
            a0, a1 = dr
            for z_ in (zb, zb + 1.05, zt - 0.3):
                f.box(Yv, a0, a1, z_, z_ + 0.05, 0.02, 0.0)
            f.box(Yv, a0, a0 + 0.05, zb, zt - 0.25, 0.02, 0.0)
            f.box(Yv, a1 - 0.05, a1, zb, zt - 0.25, 0.02, 0.0)
            f.box(m["bld_mesh"], a0 + 0.05, a1 - 0.05, zb + 0.05, zt - 0.3, 0.012, 0.005)
    for x in (cx0 + 0.05, cx1 - 0.05):
        for y in (cy0 + 0.05, cy1 - 0.05):
            Yv.segment((x, y, zt + 0.05), (x, y, zt + 1.05), 0.02, segments=6)
    for z in (zt + 0.55, zt + 1.05):
        for (ax, ay), (bx, by) in (((cx0 + 0.05, cy0 + 0.05), (cx1 - 0.05, cy0 + 0.05)),
                                   ((cx1 - 0.05, cy0 + 0.05), (cx1 - 0.05, cy1 - 0.05)),
                                   ((cx1 - 0.05, cy1 - 0.05), (cx0 + 0.05, cy1 - 0.05)),
                                   ((cx0 + 0.05, cy1 - 0.05), (cx0 + 0.05, cy0 + 0.05))):
            Yv.segment((ax, ay, z), (bx, by, z), 0.018, segments=6)
    # drive unit on the roof next to the mast + guide rollers
    G.box((0.9, 0.5, 0.6), (mx, cy0 + 0.3, zt + 0.35))
    for dx in (-0.3, 0.0, 0.3):
        v["paint_blue"].cyl(0.11, 0.35, (mx + dx, cy0 + 0.3, zt + 0.82), axis="Y", segments=12)
    for z in (zb + 0.3, zt - 0.3):
        Dk.box((0.5, cy0 - (my + s / 2) + 0.02, 0.12), (mx, (cy0 + my + s / 2) / 2, z))
    # buffers, cable basket, base enclosure with mesh panels
    for x in (cx0 + 0.3, cx1 - 0.3):
        for y in (cy0 + 0.3, cy1 - 0.3):
            Dk.cyl(0.07, 0.12, (x, y, 0.26), segments=10)
    Yv.cyl(0.3, 0.8, (-8.55, 0.55, 0.6), segments=16)
    Dk.segment((-8.4, 1.0, zb), (-8.5, 0.6, 0.9), 0.015, segments=5)
    fence = [((-8.85, 0.25), (-8.85, 2.95)), ((-8.85, 0.25), (-6.15, 0.25)), ((-8.85, 2.95), (-6.15, 2.95))]
    for (ax, ay), (bx, by) in fence:
        L = math.hypot(bx - ax, by - ay)
        n = max(1, int(round(L / 1.3)))
        for i in range(n + 1):
            px, py = ax + (bx - ax) * i / n, ay + (by - ay) * i / n
            m["steel_dark"].box((0.05, 0.05, 2.0), (px, py, 0.2 + 1.0))
        size = (L, 0.01, 1.8) if abs(by - ay) < 1e-6 else (0.01, L, 1.8)
        m["bld_mesh"].box(size, ((ax + bx) / 2, (ay + by) / 2, 0.2 + 1.0))
        for z in (0.3, 2.15):
            v["steel_dark"].segment((ax, ay, z), (bx, by, z), 0.02, segments=6)
    # landing platforms with gates at 3F, 4F, 5F (west-face openings / open slab edge)
    lx0, lx1, ly0, ly1 = HOIST_LANDING
    for k in (3, 4, 5):
        z = level(k)
        m["bld_plank"].box((lx1 - lx0, ly1 - ly0, 0.05), ((lx0 + lx1) / 2, (ly0 + ly1) / 2, z - 0.025))
        for y in (ly0 + 0.03, ly1 - 0.03):
            for dz in (0.5, 1.0):
                Yv.segment((lx0 + 0.03, y, z + dz), (lx1, y, z + dz), 0.02, segments=6)
            Yv.segment((lx0 + 0.03, y, z), (lx0 + 0.03, y, z + 1.0), 0.02, segments=6)
            v["timber"].box((lx1 - lx0, 0.02, 0.12), ((lx0 + lx1) / 2, y, z + 0.06))
            Dk.box((lx1 - lx0, 0.06, 0.1), ((lx0 + lx1) / 2, y, z - 0.1))
            Dk.segment((lx0 + 0.05, y, z - 0.12), (X0 - 0.02, y, z - 0.85), 0.025, segments=6)
        gx = lx0 + 0.02
        for z_ in (z + 0.05, z + 1.15):
            Yv.box((0.04, ly1 - ly0 - 0.1, 0.05), (gx, (ly0 + ly1) / 2, z_))
        for y in (ly0 + 0.08, (ly0 + ly1) / 2, ly1 - 0.08):
            Yv.box((0.04, 0.05, 1.15), (gx, y, z + 0.6))
        m["bld_mesh"].box((0.01, ly1 - ly0 - 0.2, 1.05), (gx, (ly0 + ly1) / 2, z + 0.6))


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def build_villa(b: SiteBuilder, parent=None):
    rng = np.random.default_rng(7)
    g = b.group("Villa", parent=parent)
    gf = b.group("F1_piloti", parent=g)
    with b.batches(gf) as m, b.batches(gf, "vis", collide=False) as v:
        _ground_floor(m, v, rng)
    for k in range(2, 6):
        fg = b.group(f"F{k}", parent=g)
        with b.batches(fg) as m, b.batches(fg, "vis", collide=False) as v:
            _slab_with_beams(m, k)
            if k < 5:
                _columns(m["concrete"], level(k), FLOOR_H - SLAB_T)
                _core(m["concrete"], level(k), FLOOR_H - SLAB_T)
                _facade_floor(m, v, k, rng)
            else:
                _top_floor_works(m, v, rng)

    sc = b.group("Scaffolding", parent=g)
    levels = [level(k) for k in range(2, 6)] + [level(6) - 0.2]
    top = level(6) + 1.2
    with b.batches(sc) as m, b.batches(sc, "vis", collide=False) as v:
        fs, bay_s = _scaffold_run(m, v, (X0 - 0.3, Y0), (X1 + 1.2, Y0), (0.0, -1.0), top, levels,
                                  ends=(True, False), ladder_bay=1, net_ext=(0.0, 0.12), banner=(7.0, 9.6, 4.2, 1.6))
        _scaffold_run(m, v, (X1, Y0 - 1.2), (X1, Y1 + 0.3), (1.0, 0.0), top, levels, ends=(False, True),
                      ladder_bay=4, deck_dz=0.004, net_ext=(0.12, 0.0), banner=(5.0, 6.8, 3.0, 1.3))
        # bricks + mortar tub staged on the 4F lift where the brick skin is being laid
        zl = level(4) + 0.024 + 0.04
        for a in (1.3, 2.9):
            fs.box(v["pallet"], a - 0.5, a + 0.5, zl, zl + 0.12, 0.42, 1.12)
            fs.box(v["brick_facade"], a - 0.42, a + 0.42, zl + 0.12, zl + 0.55, 0.48, 1.06)
            fs.quads(v["mortar"], [(a - 0.42, a + 0.42, z, z + 0.01) for z in np.arange(zl + 0.18, zl + 0.55, 0.067)],
                     1.061)
        v["rubber"].frustum(0.22, 0.28, 0.28, fs.p(4.4, 0.75, zl + 0.14), segments=12)
    _hoist_group = b.group("Hoist", parent=g)
    with b.batches(_hoist_group) as m, b.batches(_hoist_group, "vis", collide=False) as v:
        _hoist(m, v)
    return g


def preview(b: SiteBuilder, parent):
    build_villa(b, parent)
    return [
        ((15.0, -17.0, 11.0), (0.0, 3.0, 7.0)),
        ((-17.0, -13.0, 9.0), (-3.0, 3.0, 7.0)),
        ((2.5, -6.8, 2.0), (0.0, -1.5, 4.8)),
        ((-9.0, -5.0, 19.5), (-2.0, 3.0, 13.5)),
        ((3.8, -3.6, 1.4), (-3.0, 5.0, 1.7)),
        ((-12.0, -1.5, 4.5), (-7.0, 1.8, 4.5)),
    ]
