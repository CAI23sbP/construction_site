"""Reusable props: site equipment, stacked materials and street furniture.

Every function builds in a local frame (x forward, z up, ground at z = 0) inside a new group.
Geometry is merged into per-material mesh batches: the ``body`` batches collide (convex hulls inside dynamic
props), the ``detail`` batches are visual only.
"""

from __future__ import annotations

import math
import random

import numpy as np

from .builder import SiteBuilder, _rot_matrix

TAU = 2.0 * math.pi


# ---------------------------------------------------------------------------
# Geometry helpers (all coordinates in the group's local frame)
# ---------------------------------------------------------------------------


def _mb(b: SiteBuilder, g: str, dynamic=False):
    """(colliding body batches, visual-only detail batches) for group ``g``."""
    return (b.batches(g, "body", collide=True, approx="convexHull" if dynamic else "none"),
            b.batches(g, "detail", collide=False))


def _seed(*vals) -> int:
    return int(abs(sum(v * k for v, k in zip(vals, (7919.0, 104729.0, 13.0, 31.0)))) * 10) % 2_000_000_011


def _newell(p):
    n = np.zeros(3)
    for i in range(len(p)):
        n += np.cross(p[i], p[(i + 1) % len(p)])
    return n


def _add_smooth(mb, verts, faces):
    """Polygons with smooth (averaged) vertex normals."""
    v = np.asarray(verts, dtype=float)
    vn = np.zeros_like(v)
    for f in faces:
        p = v[f]
        n = np.zeros(3)
        for k in range(1, len(f) - 1):
            n += np.cross(p[k] - p[0], p[k + 1] - p[0])
        vn[f] += n
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    mb._add(v, faces, [vn[f] for f in faces], np.eye(3), (0.0, 0.0, 0.0))


def _oriented(mb, verts, faces, wants):
    """Flat polygons, each flipped so its normal points along the matching ``wants`` direction."""
    v = np.asarray(verts, dtype=float)
    out = []
    for f, w in zip(faces, wants):
        out.append(list(f) if np.dot(_newell(v[f]), w) >= 0 else list(f)[::-1])
    mb.mesh(v, out)


def _solid(mb, verts, faces, pos=(0.0, 0.0, 0.0), yaw=0.0, pitch=0.0, roll=0.0):
    """Convex flat-shaded solid; faces are oriented away from the centroid automatically."""
    v = np.asarray(verts, dtype=float)
    c = v.mean(0)
    out = []
    for f in faces:
        p = v[f]
        out.append(list(f) if np.dot(_newell(p), p.mean(0) - c) >= 0 else list(f)[::-1])
    mb.mesh(v, out, pos=pos, yaw=yaw, pitch=pitch, roll=roll)


def _prism(mb, poly, a0, a1, axis="y"):
    """Convex 2-D polygon extruded between a0 and a1 along ``axis``.
    axis 'y': poly is (x, z); axis 'x': poly is (y, z)."""
    n = len(poly)
    if axis == "y":
        verts = [(p[0], a0, p[1]) for p in poly] + [(p[0], a1, p[1]) for p in poly]
    else:
        verts = [(a0, p[0], p[1]) for p in poly] + [(a1, p[0], p[1]) for p in poly]
    faces = [list(range(n)), list(range(n, 2 * n))]
    faces += [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    _solid(mb, verts, faces)


def _rev(mb, prof, pos=(0.0, 0.0, 0.0), seg=24, inward=False, smooth=0.85):
    """Surface of revolution about local z through ``pos``; ``prof`` is [(r, z), ...] (z relative to pos)."""
    prof = [(float(r), float(z)) for r, z in prof]
    a = np.linspace(0.0, TAU, seg, endpoint=False)
    ca, sa = np.cos(a), np.sin(a)
    sn = []
    for (r0, z0), (r1, z1) in zip(prof[:-1], prof[1:]):
        dr, dz = r1 - r0, z1 - z0
        ln = math.hypot(dr, dz) or 1.0
        sn.append(np.array((dz / ln, -dr / ln)))

    def vnorm(k, end):
        n = sn[k].copy()
        nb = k + (1 if end else -1)
        if 0 <= nb < len(sn) and float(np.dot(sn[nb], sn[k])) > smooth:
            n = n + sn[nb]
            n /= np.linalg.norm(n)
        return n

    px, py, pz = pos
    verts, faces, normals = [], [], []
    for k, ((r0, z0), (r1, z1)) in enumerate(zip(prof[:-1], prof[1:])):
        if r0 < 1e-9 and r1 < 1e-9:
            continue
        n0, n1 = vnorm(k, False), vnorm(k, True)
        base = len(verts)
        for r, z in ((r0, z0), (r1, z1)):
            verts.extend(zip(px + r * ca, py + r * sa, np.full(seg, pz + z)))
        for i in range(seg):
            j = (i + 1) % seg
            f = [base + i, base + j, base + seg + j, base + seg + i]
            nn = np.array([(n0[0] * ca[i], n0[0] * sa[i], n0[1]), (n0[0] * ca[j], n0[0] * sa[j], n0[1]),
                           (n1[0] * ca[j], n1[0] * sa[j], n1[1]), (n1[0] * ca[i], n1[0] * sa[i], n1[1])])
            if inward:
                f, nn = f[::-1], -nn[::-1]
            faces.append(f)
            normals.append(nn)
    if faces:
        mb._add(np.array(verts), faces, normals, np.eye(3), (0.0, 0.0, 0.0))


def _band(mb, rz, z0, z1, off=0.003, seg=24):
    """Thin band hugging a body of revolution whose radius at height z is ``rz(z)``."""
    _rev(mb, [(rz(z0), z0), (rz(z0) + off, z0 + 0.002), (rz(z1) + off, z1 - 0.002), (rz(z1), z1)], seg=seg)


def _tube(mb, p0, p1, r0, r1=None, seg=8, caps=True):
    """(Tapered) cylinder between two points."""
    r1 = r0 if r1 is None else r1
    length, yaw, pitch = SiteBuilder._orient(p0, p1)
    if length < 1e-6:
        return
    mid = tuple((a + c) / 2 for a, c in zip(p0, p1))
    mb.frustum(r0, r1, length, mid, axis="X", yaw=yaw, pitch=pitch, segments=seg, caps=caps)


def _path(mb, pts, r, seg=6, closed=False):
    pts = list(pts) + ([pts[0]] if closed else [])
    for a, c in zip(pts[:-1], pts[1:]):
        _tube(mb, a, c, r, seg=seg)


def _ramp(mb, p_low, p_high, width, t):
    """Plate whose top surface runs from p_low to p_high."""
    length, yaw, pitch = SiteBuilder._orient(p_low, p_high)
    slope = -pitch
    n = (-math.sin(slope) * math.cos(yaw), -math.sin(slope) * math.sin(yaw), math.cos(slope))
    mid = tuple((a + c) / 2 - nn * t / 2 for a, c, nn in zip(p_low, p_high, n))
    mb.box((length, width, t), mid, yaw=yaw, pitch=pitch)


def _basin(mb, bot, top, h, t, z0=0.0):
    """Open-top hollow tray. ``bot``/``top`` = (x0, x1, y0, y1) outer rectangles; wall thickness ``t``."""
    def rect(r, z, s=0.0):
        x0, x1, y0, y1 = r
        return [(x0 + s, y0 + s, z), (x1 - s, y0 + s, z), (x1 - s, y1 - s, z), (x0 + s, y1 - s, z)]

    v = rect(bot, z0) + rect(top, z0 + h) + rect(bot, z0 + t, t) + rect(top, z0 + h, t)
    cx, cy = (bot[0] + bot[1]) / 2, (bot[2] + bot[3]) / 2
    faces, wants = [[0, 1, 2, 3], [8, 9, 10, 11]], [(0, 0, -1), (0, 0, 1)]
    for i in range(4):
        j = (i + 1) % 4
        mid = np.mean([v[i], v[j]], axis=0)
        out = np.array((mid[0] - cx, mid[1] - cy, 0.0))
        faces += [[i, j, 4 + j, 4 + i], [8 + i, 8 + j, 12 + j, 12 + i], [4 + i, 4 + j, 12 + j, 12 + i]]
        wants += [out, -out, (0, 0, 1)]
    _oriented(mb, v, faces, wants)


def _mound(mb, R, H, pos=(0.0, 0.0, 0.0), seed=0, nr=9, na=30, rough=0.12, sx=1.0, sy=1.0, sink=0.05):
    """Smooth noisy heap (sand, rubble, fill). Returns height(x, y) relative to pos[2]."""
    rng = random.Random(seed)
    waves = [(rng.uniform(1.8, 4.5) / R, rng.uniform(0, TAU), rng.uniform(0, TAU), rng.uniform(0.4, 1.0))
             for _ in range(6)]
    harm = [(k, rng.uniform(0, TAU), rng.uniform(0.03, 0.07) / math.sqrt(k)) for k in (2, 3, 5, 7)]

    def noise(x, y):
        return sum(a * math.sin(k * (x * math.cos(t) + y * math.sin(t)) + ph) for k, t, ph, a in waves) / 3.0

    def edge(a):
        return 1.0 + sum(amp * math.sin(k * a + ph) for k, ph, amp in harm)

    def prof(t):
        return max(0.0, 1.0 - t ** 1.6) ** 1.4

    def height(x, y):
        a = math.atan2(y / sy, x / sx)
        t = math.hypot(x / sx, y / sy) / (R * edge(a))
        if t >= 1.0:
            return -sink
        return H * prof(t) * (1.0 + rough * noise(x, y)) - sink

    px, py, pz = pos
    verts = [(px, py, pz + height(0.0, 0.0))]
    for i in range(1, nr + 1):
        t = i / nr
        for j in range(na):
            a = TAU * j / na
            rr = R * edge(a) * t
            x, y = rr * math.cos(a) * sx, rr * math.sin(a) * sy
            z = H * prof(t) * (1.0 + rough * noise(x, y)) - sink
            verts.append((px + x, py + y, pz + z))
    faces = [[0, 1 + j, 1 + (j + 1) % na] for j in range(na)]
    for i in range(nr - 1):
        b0, b1 = 1 + i * na, 1 + (i + 1) * na
        faces += [[b0 + j, b1 + j, b1 + (j + 1) % na, b0 + (j + 1) % na] for j in range(na)]
    _add_smooth(mb, verts, faces)
    return height


def _blob(mb, r, c, rng, seg=14, lump=0.28, scale=(1.0, 1.0, 1.0)):
    """Lumpy sphere (foliage clusters)."""
    nu, nv = seg, max(4, seg // 2)
    bumps = []
    for _ in range(12):
        u = np.array([rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)])
        bumps.append((u / np.linalg.norm(u), rng.uniform(0.3, 1.0) * lump))
    sc, cc = np.asarray(scale, dtype=float), np.asarray(c, dtype=float)
    verts = []
    for i in range(nv + 1):
        th = math.pi * i / nv
        for j in range(nu):
            ph = TAU * j / nu
            d = np.array((math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)))
            k = 1.0 - 0.4 * lump + sum(a * max(0.0, float(d @ u)) ** 6 for u, a in bumps)
            verts.append(cc + d * r * k * sc)
    faces = [[i * nu + j, (i + 1) * nu + j, (i + 1) * nu + (j + 1) % nu, i * nu + (j + 1) % nu]
             for i in range(nv) for j in range(nu)]
    _add_smooth(mb, verts, faces)


def _spow(c, e):
    return math.copysign(abs(c) ** e, c)


def _superquad(mb, size, pos, e1=0.4, e2=0.25, yaw=0.0, nu=16, nv=8, deform=None):
    """Rounded box (bags, sacks): e1 vertical / e2 horizontal squareness (small = boxier)."""
    a, bb, c = (s / 2 for s in size)
    cy, sy = math.cos(yaw), math.sin(yaw)
    verts = []
    for i in range(nv + 1):
        v = -math.pi / 2 + math.pi * i / nv
        cv, sv = _spow(math.cos(v), e1), _spow(math.sin(v), e1)
        for j in range(nu):
            u = -math.pi + TAU * j / nu
            x, y, z = a * cv * _spow(math.cos(u), e2), bb * cv * _spow(math.sin(u), e2), c * sv
            if deform is not None:
                x, y, z = deform(x, y, z)
            verts.append((pos[0] + cy * x - sy * y, pos[1] + sy * x + cy * y, pos[2] + z))
    faces = [[i * nu + j, i * nu + (j + 1) % nu, (i + 1) * nu + (j + 1) % nu, (i + 1) * nu + j]
             for i in range(nv) for j in range(nu)]
    _add_smooth(mb, verts, faces)


_BOX_FACES = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [3, 0, 4, 7]]


def _chunk(mb, size, pos, rng, jag=0.3, yaw=0.0, pitch=0.0, roll=0.0):
    """Broken, irregular block (rubble)."""
    sx, sy, sz = (s / 2 for s in size)
    v = []
    for x, y, z in ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1),
                    (-1, 1, 1)):
        v.append((x * sx * (1 - rng.uniform(0, jag)), y * sy * (1 - rng.uniform(0, jag)),
                  z * sz * (1 - rng.uniform(0, jag))))
    mb.mesh(v, _BOX_FACES, pos=pos, yaw=yaw, pitch=pitch, roll=roll)


def _hull2d(pts):
    pts = sorted(set(pts))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _sector_ring(mb, cx, cz, r_in, r_out, y0, y1, n=24):
    for i in range(n):
        a0, a1 = TAU * i / n, TAU * (i + 1) / n
        pts = [(cx + r_in * math.cos(a0), cz + r_in * math.sin(a0)), (cx + r_out * math.cos(a0), cz + r_out * math.sin(a0)),
               (cx + r_out * math.cos(a1), cz + r_out * math.sin(a1)), (cx + r_in * math.cos(a1), cz + r_in * math.sin(a1))]
        _prism(mb, pts, y0, y1)


def _triangle(mb, cx, cz, side, y0, y1):
    h = side * math.sqrt(3) / 2
    _prism(mb, [(cx - side / 2, cz - h / 3), (cx + side / 2, cz - h / 3), (cx, cz + 2 * h / 3)], y0, y1)


def _warning_sticker(d, cx, cz, side, y, symbol="!", fill="prp_sticker_yellow"):
    """Yellow warning triangle with black border and symbol, facing -y, front face at ``y``."""
    _triangle(d["prp_black"], cx, cz, side, y - 0.002, y)
    _triangle(d[fill], cx, cz, side * 0.8, y - 0.004, y - 0.002)
    k = side / 0.2
    if symbol == "!":
        d["prp_black"].box((0.016 * k, 0.002, 0.06 * k), (cx, y - 0.005, cz + 0.012 * k))
        d["prp_black"].box((0.016 * k, 0.002, 0.016 * k), (cx, y - 0.005, cz - 0.04 * k))
    else:  # lightning bolt
        _prism(d["prp_black"], [(cx + 0.005 * k, cz + 0.055 * k), (cx + 0.025 * k, cz + 0.055 * k),
                                (cx + 0.005 * k, cz - 0.0 * k), (cx - 0.015 * k, cz - 0.0 * k)], y - 0.006, y - 0.004)
        _prism(d["prp_black"], [(cx - 0.005 * k, cz + 0.008 * k), (cx + 0.015 * k, cz + 0.008 * k),
                                (cx - 0.012 * k, cz - 0.06 * k)], y - 0.006, y - 0.004)


def _text_bars(mb, x0, x1, z, h, y, n, gap=0.3):
    """Row of glyph-like blocks standing in for text (no real lettering)."""
    w = (x1 - x0) / (n + (n - 1) * gap)
    for i in range(n):
        mb.box((w, 0.002, h), (x0 + w / 2 + i * w * (1 + gap), y, z))


# ---------------------------------------------------------------------------
# Site equipment
# ---------------------------------------------------------------------------


def _wall_ribs(mb, along, fixed, a0, a1, step, z0, z1, openings, depth=0.025, width=0.09):
    """Vertical corrugation ribs on a container wall; ``openings`` = [(a_min, a_max, z_min, z_max)]."""
    n = int(round((a1 - a0) / step))
    for i in range(n + 1):
        a = a0 + i * (a1 - a0) / n
        segs = [(z0, z1)]
        for o0, o1, ob, ot in openings:
            if o0 - width / 2 <= a <= o1 + width / 2:
                new = []
                for s0, s1 in segs:
                    if s0 < ob:
                        new.append((s0, min(s1, ob)))
                    if s1 > ot:
                        new.append((max(s0, ot), s1))
                segs = new
        for s0, s1 in segs:
            if s1 - s0 > 0.03:
                if along == "x":
                    mb.box((width, depth * 2, s1 - s0), (a, fixed, (s0 + s1) / 2))
                else:
                    mb.box((depth * 2, width, s1 - s0), (fixed, a, (s0 + s1) / 2))


def _office_window(d, x, yf, s, w, h, zc):
    """Aluminium sliding window with sill and stainless security grill (방범창) on a wall facing s*y."""
    def y(off):
        return yf + s * off

    A = "prp_alu"
    fw = 0.05
    d["glass"].box((w, 0.02, h), (x, y(0.0), zc))
    for zz in (zc - h / 2 - fw / 2, zc + h / 2 + fw / 2):
        d[A].box((w + 2 * fw, 0.07, fw), (x, y(0.02), zz))
    for xx in (x - w / 2 - fw / 2, x + w / 2 + fw / 2):
        d[A].box((fw, 0.07, h), (xx, y(0.02), zc))
    for xx, off in ((x - 0.02, 0.035), (x + 0.02, 0.015)):  # two sashes meeting in the middle
        d[A].box((0.035, 0.03, h), (xx, y(off), zc))
    d[A].box((w + 0.16, 0.12, 0.025), (x, y(0.05), zc - h / 2 - fw - 0.0125))
    gy = y(0.12)
    for zz in (zc - h / 2 - 0.03, zc, zc + h / 2 + 0.03):
        d[A].box((w + 0.12, 0.012, 0.025), (x, gy, zz))
    n = int(w / 0.11)
    for i in range(n + 1):
        d[A].cyl(0.007, h + 0.08, (x - w / 2 - 0.04 + (w + 0.08) * i / n, gy, zc), segments=6)
    for xx in (x - w / 2 - 0.05, x + w / 2 + 0.05):
        for zz in (zc - h / 2 - 0.03, zc + h / 2 + 0.03):
            d[A].box((0.02, 0.12, 0.02), (xx, y(0.06), zz))


def site_office(b: SiteBuilder, pos, yaw, parent=None):
    """Container site office (3 x 6 m) on sleepers: corrugated walls, framed windows with security grills,
    steel door with glass and handle, AC outdoor unit, steps with handrail, sign, lamp (+y = front)."""
    g = b.group("site_office", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    L, W, H, z0 = 6.0, 2.6, 2.6, 0.2
    hx, hy, zt = L / 2, W / 2, z0 + H
    T, C, A = "container_trim", "container", "prp_alu"
    door_x, win_xs, win_w, win_h, win_z = -1.9, (-0.3, 1.6), 1.2, 0.9, z0 + 1.55
    m, d = _mb(b, g)
    with m, d:
        for x in (-2.5, 0.0, 2.5):
            m["concrete_dark"].box((0.25, W + 0.2, z0), (x, 0.0, z0 / 2))
        m[C].box((L - 0.06, W - 0.06, H - 0.02), (0.0, 0.0, z0 + H / 2))
        # steel frame: corner posts, floor & roof rails, corner castings
        for sx in (-1, 1):
            for sy in (-1, 1):
                m[T].box((0.14, 0.14, H), (sx * (hx - 0.07), sy * (hy - 0.07), z0 + H / 2))
                d["steel_dark"].box((0.16, 0.16, 0.05), (sx * (hx - 0.08), sy * (hy - 0.08), zt + 0.025))
        for zc in (z0 + 0.08, zt - 0.08):
            for sy in (-1, 1):
                m[T].box((L, 0.12, 0.16), (0.0, sy * (hy - 0.06), zc))
            for sx in (-1, 1):
                m[T].box((0.12, W, 0.16), (sx * (hx - 0.06), 0.0, zc))
        # roof sheet with transverse ribs, front gutter + downpipe
        m[C].box((L - 0.2, W - 0.2, 0.05), (0.0, 0.0, zt + 0.0))
        for x in np.arange(-hx + 0.3, hx - 0.25, 0.3):
            d[C].box((0.05, W - 0.24, 0.03), (x, 0.0, zt + 0.035))
        d[T].box((L + 0.02, 0.09, 0.06), (0.0, hy + 0.045, zt - 0.03))
        _path(d[T], [(-hx + 0.12, hy + 0.06, zt - 0.05), (-hx + 0.12, hy + 0.06, 0.12),
                     (-hx + 0.12, hy + 0.2, 0.05)], 0.03, seg=8)
        # corrugation ribs
        zr0, zr1 = z0 + 0.16, zt - 0.16
        front_open = [(door_x - 0.52, door_x + 0.52, z0 + 0.1, z0 + 2.22)]
        wins = [(x - win_w / 2 - 0.08, x + win_w / 2 + 0.08, win_z - win_h / 2 - 0.1, win_z + win_h / 2 + 0.08)
                for x in win_xs]
        sign = [(-0.18, 1.48, z0 + 2.12, zt)]
        _wall_ribs(d[C], "x", hy - 0.03, -hx + 0.25, hx - 0.25, 0.25, zr0, zr1, front_open + wins + sign)
        _wall_ribs(d[C], "x", -(hy - 0.03), -hx + 0.25, hx - 0.25, 0.25, zr0, zr1, wins)
        for sx in (-1, 1):
            _wall_ribs(d[C], "y", sx * (hx - 0.03), -hy + 0.25, hy - 0.25, 0.25, zr0, zr1, [])
        # windows front and back
        for s in (1, -1):
            for x in win_xs:
                _office_window(d, x, s * (hy - 0.03), s, win_w, win_h, win_z)
        # steel door with frame, glass, handle, hinges, kick plate
        yf = hy - 0.03
        for xx in (door_x - 0.48, door_x + 0.48):
            d[T].box((0.06, 0.08, 2.1), (xx, yf + 0.03, z0 + 0.1 + 1.05))
        d[T].box((1.02, 0.08, 0.06), (door_x, yf + 0.03, z0 + 2.18))
        d["door"].box((0.9, 0.04, 2.02), (door_x, yf + 0.02, z0 + 0.13 + 1.01))
        d["glass"].box((0.46, 0.012, 0.5), (door_x, yf + 0.046, z0 + 1.6))
        for zz in (z0 + 1.34, z0 + 1.86):
            d[A].box((0.52, 0.016, 0.03), (door_x, yf + 0.048, zz))
        for xx in (door_x - 0.245, door_x + 0.245):
            d[A].box((0.03, 0.016, 0.55), (xx, yf + 0.048, z0 + 1.6))
        for i in range(4):
            d[A].cyl(0.006, 0.5, (door_x - 0.15 + 0.1 * i, yf + 0.058, z0 + 1.6), segments=6)
        d["door"].box((0.62, 0.012, 0.7), (door_x, yf + 0.046, z0 + 0.6))
        d["paint_silver"].box((0.86, 0.006, 0.18), (door_x, yf + 0.043, z0 + 0.22))
        d["steel_dark"].box((0.05, 0.012, 0.22), (door_x + 0.35, yf + 0.046, z0 + 1.05))
        d["steel_dark"].cyl(0.012, 0.05, (door_x + 0.35, yf + 0.07, z0 + 1.1), axis="Y", segments=8)
        d["steel_dark"].box((0.13, 0.022, 0.022), (door_x + 0.3, yf + 0.095, z0 + 1.1))
        d["steel_dark"].cyl(0.01, 0.012, (door_x + 0.35, yf + 0.052, z0 + 0.98), axis="Y", segments=8)
        for zz in (0.35, 1.1, 1.85):
            d["steel_dark"].cyl(0.013, 0.12, (door_x - 0.45, yf + 0.045, z0 + zz), segments=8)
        # lamp over the door
        d["steel_dark"].box((0.14, 0.12, 0.1), (door_x, yf + 0.09, z0 + 2.35))
        d["headlight"].sphere(0.05, (door_x, yf + 0.14, z0 + 2.3), segments=10, scale=(1.0, 1.0, 0.8))
        # site office sign (green board with white border and glyph blocks)
        sx_c, sz_c = 0.65, z0 + 2.28
        d["sign_green"].box((1.6, 0.03, 0.3), (sx_c, hy + 0.01, sz_c))
        for zz in (sz_c - 0.12, sz_c + 0.12):
            d["safety_white"].box((1.54, 0.004, 0.015), (sx_c, hy + 0.027, zz))
        for xx in (sx_c - 0.77, sx_c + 0.77):
            d["safety_white"].box((0.015, 0.004, 0.25), (xx, hy + 0.027, sz_c))
        _text_bars(d["safety_white"], sx_c - 0.55, sx_c + 0.55, sz_c, 0.15, hy + 0.027, 5, gap=0.5)
        # steps with handrail
        sw = 1.0
        for zt_, yc in ((0.10, hy + 0.62), (0.19, hy + 0.40), (0.28, hy + 0.18)):
            m["steel_dark"].box((sw, 0.24, 0.03), (door_x, yc, zt_ - 0.015))
            for k in range(5):
                d["steel_pipe"].box((sw - 0.06, 0.012, 0.004), (door_x, yc - 0.08 + 0.04 * k, zt_ + 0.002))
        for xx in (door_x - sw / 2 - 0.02, door_x + sw / 2 + 0.02):
            m["steel_dark"].beam((xx, hy + 0.76, 0.0), (xx, hy + 0.04, 0.3), 0.04, 0.12)
            m["steel_dark"].box((0.04, 0.06, 0.3), (xx, hy + 0.07, 0.15))
        hx_r = door_x + sw / 2 + 0.05
        for yy, zb in ((hy + 0.7, 0.07), (hy + 0.12, 0.27)):
            _tube(m["steel_pipe"], (hx_r, yy, zb), (hx_r, yy, zb + 0.95), 0.022)
        _tube(m["steel_pipe"], (hx_r, hy + 0.72, 1.02), (hx_r, hy + 0.08, 1.22), 0.022)
        _tube(d["steel_pipe"], (hx_r, hy + 0.7, 0.6), (hx_r, hy + 0.12, 0.8), 0.016)
        # AC outdoor unit on a stand, with fan grille, vents and insulated pipes
        ax, ay = 2.3, hy + 0.2
        m["prp_ac_white"].box((0.8, 0.28, 0.6), (ax, ay, 0.16 + 0.3))
        for xx in (ax - 0.32, ax + 0.32):
            m["steel_dark"].box((0.05, 0.34, 0.16), (xx, ay, 0.08))
        fy = ay + 0.141
        d["prp_fan_dark"].cyl(0.21, 0.004, (ax - 0.1, fy, 0.46), axis="Y", segments=24)
        for zz in np.linspace(-0.18, 0.18, 7):
            ch = 2 * math.sqrt(0.215 ** 2 - zz ** 2)
            d["prp_ac_white"].box((ch, 0.01, 0.01), (ax - 0.1, fy + 0.006, 0.46 + zz))
        d["prp_ac_white"].box((0.01, 0.01, 0.43), (ax - 0.1, fy + 0.007, 0.46))
        d["prp_ac_white"].cyl(0.04, 0.015, (ax - 0.1, fy + 0.008, 0.46), axis="Y", segments=12)
        for i in range(9):
            d["prp_fan_dark"].box((0.16, 0.004, 0.01), (ax + 0.24, fy, 0.24 + 0.045 * i))
        for i, xx in enumerate((ax + 0.48, ax + 0.54)):
            _path(d["prp_ac_white"], [(ax + 0.4, ay - 0.06 + 0.05 * i, 0.5), (xx, ay - 0.06 + 0.05 * i, 0.5),
                                      (xx, hy + 0.05, 0.62), (xx, hy + 0.05, 1.95), (xx, hy - 0.03, 1.95)],
                  0.022, seg=8)
        _path(d["rubber"], [(ax - 0.3, ay, 0.16), (ax - 0.3, ay + 0.05, 0.02), (ax - 0.7, ay + 0.15, 0.01)], 0.008)
        # electric meter box + cable on the +x end
        d["prp_elec_gray"].box((0.06, 0.32, 0.42), (hx + 0.03, 0.5, z0 + 1.45))
        d["glass"].box((0.006, 0.12, 0.12), (hx + 0.062, 0.5, z0 + 1.52))
        _path(d["rubber"], [(hx + 0.04, 0.5, z0 + 1.24), (hx + 0.06, 0.5, 0.3), (hx + 0.4, 0.6, 0.02)], 0.012)
    return g


def portable_toilet(b: SiteBuilder, pos, yaw, parent=None):
    """FRP portable toilet (이동식 화장실): ribbed blue body on a skid, domed white roof, vent pipe,
    white door (+x) with louvres, handle, occupancy indicator and sign plate."""
    g = b.group("toilet", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    m, d = _mb(b, g)
    with m, d:
        m["paint_gray"].box((1.14, 1.14, 0.1), (0.0, 0.0, 0.05))
        m["toilet"].box((1.08, 1.08, 2.02), (0.0, 0.0, 0.1 + 1.01))
        m["safety_white"].box((1.14, 1.14, 0.07), (0.0, 0.0, 2.155))
        d["safety_white"].sphere(1.0, (0.0, 0.0, 2.19), segments=16, scale=(0.54, 0.54, 0.07))
        for sx in (-1, 1):
            for sy in (-1, 1):
                d["toilet"].box((0.07, 0.07, 2.0), (sx * 0.545, sy * 0.545, 1.12))
        for s in (-1, 1):
            for xx in (-0.27, 0.0, 0.27):
                d["toilet"].box((0.07, 0.03, 1.75), (xx, s * 0.545, 1.08))
            for i in range(5):
                d["prp_fan_dark"].box((0.32, 0.004, 0.014), (-0.13, s * 0.562, 1.84 + 0.04 * i))
        for yy in (-0.27, 0.0, 0.27):
            d["toilet"].box((0.03, 0.07, 1.75), (-0.545, yy, 1.08))
        DX = 0.54
        d["toilet"].box((0.03, 0.88, 1.96), (DX + 0.005, 0.0, 1.09))
        d["safety_white"].box((0.03, 0.76, 1.86), (DX + 0.02, 0.0, 1.05))
        for zz in (0.55, 1.3):
            d["safety_white"].box((0.012, 0.6, 0.6), (DX + 0.038, 0.0, zz))
        for i in range(5):
            d["prp_fan_dark"].box((0.004, 0.5, 0.014), (DX + 0.037, 0.0, 1.72 + 0.04 * i))
        d["steel_dark"].box((0.035, 0.04, 0.16), (DX + 0.05, -0.29, 1.05))
        d["safety_red"].box((0.01, 0.07, 0.03), (DX + 0.04, -0.29, 1.2))
        d["sign_green"].box((0.01, 0.035, 0.03), (DX + 0.041, -0.31, 1.2))
        for zz in (0.3, 1.0, 1.75):
            d["steel_dark"].cyl(0.012, 0.12, (DX + 0.04, 0.37, zz), segments=8)
        d["prp_sign_blue"].box((0.008, 0.22, 0.22), (DX + 0.048, 0.0, 1.5))
        for yy in (-0.05, 0.05):
            d["safety_white"].cyl(0.018, 0.004, (DX + 0.053, yy, 1.56), axis="X", segments=10)
            d["safety_white"].box((0.004, 0.04, 0.09), (DX + 0.053, yy, 1.47))
        _rev(d["rubber"], [(0.045, 2.0), (0.045, 2.55), (0.075, 2.56), (0.075, 2.6), (0.0, 2.62)],
             pos=(-0.38, 0.38, 0.0), seg=12)
    return g


def water_tank(b: SiteBuilder, pos, parent=None):
    """Blue PE water tank with ribs, lid, outlet valve and inlet pipe on a timber stand."""
    g = b.group("water_tank", pos=pos, parent=parent, on_ground=True)
    m, d = _mb(b, g)
    z = 0.3
    with m, d:
        for y in (-0.5, 0.0, 0.5):
            m["pallet"].box((1.2, 0.1, 0.26), (0.0, y, 0.13))
        for i in range(7):
            m["pallet" if i % 2 else "prp_pallet_b"].box((0.15, 1.2, 0.04), (-0.51 + i * 0.17, 0.0, 0.28))
        prof = [(0.0, z), (0.5, z), (0.545, z + 0.04), (0.55, z + 0.1)]
        for zr in (0.42, 0.72, 1.02):
            prof += [(0.55, z + zr - 0.03), (0.565, z + zr - 0.012), (0.565, z + zr + 0.012), (0.55, z + zr + 0.03)]
        prof += [(0.55, z + 1.12), (0.53, z + 1.19), (0.44, z + 1.25), (0.22, z + 1.28), (0.0, z + 1.28)]
        _rev(m["water_tank"], prof, seg=32)
        _rev(d["water_tank"], [(0.0, z + 1.27), (0.21, z + 1.27), (0.215, z + 1.31), (0.2, z + 1.34),
                               (0.0, z + 1.345)], seg=24)
        for k in range(8):
            a = TAU * k / 8
            d["water_tank"].box((0.16, 0.015, 0.015), (0.11 * math.cos(a), 0.11 * math.sin(a), z + 1.35), yaw=a)
        P = "paint_gray"
        _tube(d[P], (0.5, 0.0, z + 0.12), (0.72, 0.0, z + 0.12), 0.026, seg=10)
        d["prp_brass"].box((0.07, 0.06, 0.06), (0.64, 0.0, z + 0.12))
        d["safety_red"].box((0.12, 0.02, 0.012), (0.64, 0.04, z + 0.165))
        _path(d[P], [(0.3, 0.0, z + 1.2), (0.3, 0.0, z + 1.45), (0.5, 0.0, z + 1.45), (0.5, 0.0, z + 1.38)],
              0.022, seg=10)
    return g


def notice_board(b: SiteBuilder, pos, yaw, parent=None):
    """Safety notice board (안전게시판): posts on footings, aluminium-framed white board, yellow header with
    green-cross emblem, coloured posters and a small canopy (front = -y)."""
    g = b.group("notice_board", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    m, d = _mb(b, g)
    with m, d:
        for x in (-0.9, 0.9):
            m["steel_pipe"].cyl(0.04, 2.35, (x, 0.0, 1.175), segments=12)
            m["concrete"].cyl(0.13, 0.1, (x, 0.0, 0.05), segments=16)
        m["safety_white"].box((2.0, 0.05, 1.1), (0.0, 0.0, 1.45))
        for zz in (0.885, 2.015):
            d["prp_alu"].box((2.06, 0.07, 0.03), (0.0, 0.0, zz))
        for xx in (-1.015, 1.015):
            d["prp_alu"].box((0.03, 0.07, 1.16), (xx, 0.0, 1.45))
        m["sign_board"].box((2.06, 0.06, 0.25), (0.0, 0.0, 2.155))
        y = -0.031
        d["safety_white"].cyl(0.095, 0.004, (-0.85, y, 2.155), axis="Y", segments=24)
        d["sign_green"].box((0.13, 0.003, 0.038), (-0.85, y - 0.003, 2.155))
        d["sign_green"].box((0.038, 0.003, 0.13), (-0.85, y - 0.003, 2.155))
        _text_bars(d["prp_black"], -0.6, 0.9, 2.155, 0.12, y, 7)
        # posters
        cols = ["sign_green", "prp_sign_blue", "safety_red", "safety_yellow"]
        for i, x in enumerate((-0.72, -0.24, 0.24, 0.72)):
            yp = -0.03
            d["safety_white"].box((0.42, 0.006, 0.86), (x, yp, 1.44))
            d[cols[i]].box((0.42, 0.008, 0.14), (x, yp - 0.002, 1.8))
            _text_bars(d["safety_white"], x - 0.15, x + 0.15, 1.8, 0.06, yp - 0.006, 4)
            d[cols[(i + 2) % 4]].box((0.3, 0.008, 0.25), (x, yp - 0.002, 1.55))
            for k in range(5):
                d["paint_gray"].box((0.32 - 0.04 * (k % 2), 0.008, 0.018), (x, yp - 0.002, 1.35 - 0.06 * k))
            d["paint_silver"].cyl(0.008, 0.01, (x, yp - 0.006, 1.86), axis="Y", segments=6)
        # canopy
        d["container_trim"].box((2.3, 0.42, 0.025), (0.0, -0.1, 2.33), roll=0.18)
        for x in (-0.9, 0.9):
            _tube(d["steel_dark"], (x, 0.0, 2.29), (x, -0.25, 2.29), 0.015)
            _tube(d["steel_dark"], (x, 0.0, 2.2), (x, -0.25, 2.29), 0.012)
    return g


def traffic_cone(b: SiteBuilder, pos, parent=None, dynamic=False):
    """700 mm 라바콘: square rubber base with collar, orange body, two reflective bands."""
    g = b.group("cone", pos=pos, parent=parent, mass=1.5 if dynamic else None, on_ground=True)
    m, d = _mb(b, g, dynamic)
    z0, z1, r0, r1 = 0.03, 0.70, 0.155, 0.028
    with m, d:
        m["rubber"].box((0.36, 0.36, 0.03), (0.0, 0.0, 0.015))
        d["rubber"].frustum(0.2, 0.17, 0.028, (0.0, 0.0, 0.044), segments=24)
        m["safety_orange"].frustum(r0, r1, z1 - z0, (0.0, 0.0, (z0 + z1) / 2), segments=24)

        def rz(z):
            return r0 + (r1 - r0) * (z - z0) / (z1 - z0)

        for za, zb in ((0.25, 0.33), (0.43, 0.56)):
            _band(d["prp_reflective"], rz, za, zb, off=0.003)
        d["rubber"].cyl(0.022, 0.006, (0.0, 0.0, z1 + 0.0))
    return g


def drum(b: SiteBuilder, pos, parent=None, dynamic=False):
    """PE drum barricade (드럼 바리케이드): rubber tyre base, orange body with ribs, two reflective bands, handle."""
    g = b.group("drum", pos=pos, parent=parent, mass=8.0 if dynamic else None, on_ground=True)
    m, d = _mb(b, g, dynamic)
    O = "safety_orange"
    with m, d:
        _rev(m["rubber"], [(0.0, 0.0), (0.30, 0.0), (0.315, 0.035), (0.31, 0.07), (0.29, 0.09), (0.0, 0.09)], seg=24)
        _rev(m[O], [(0.0, 0.07), (0.265, 0.07), (0.28, 0.1), (0.28, 0.86), (0.262, 0.9), (0.19, 0.94),
                    (0.0, 0.94)], seg=24)
        for za, zb in ((0.30, 0.42), (0.56, 0.68)):
            _band(d["prp_reflective"], lambda z: 0.28, za, zb, off=0.004)
        for zr in (0.2, 0.49, 0.78):
            _rev(d[O], [(0.28, zr - 0.014), (0.29, zr - 0.006), (0.29, zr + 0.006), (0.28, zr + 0.014)], seg=24)
        for x in (-0.1, 0.1):
            _tube(d[O], (x, 0.0, 0.93), (x, 0.0, 1.0), 0.02)
        _tube(d[O], (-0.12, 0.0, 1.0), (0.12, 0.0, 1.0), 0.022)
        d["rubber"].cyl(0.045, 0.02, (0.0, 0.13, 0.945), segments=12)
    return g


def water_barrier(b: SiteBuilder, pos, yaw, color="safety_red", parent=None):
    """Blow-moulded water-filled road barrier (~1.2 m): stepped profile, interlocking knuckles, fill cap,
    forklift slots, moulded rib and reflective sticker."""
    g = b.group("water_barrier", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    m, d = _mb(b, g)
    hl = 0.57
    with m, d:
        _prism(m[color], [(-0.25, 0.0), (0.25, 0.0), (0.22, 0.33), (0.13, 0.42), (-0.13, 0.42), (-0.22, 0.33)],
               -hl, hl, axis="x")
        _prism(m[color], [(-0.13, 0.42), (0.13, 0.42), (0.10, 0.80), (-0.10, 0.80)], -hl + 0.03, hl - 0.03, axis="x")
        for zc in (0.2, 0.62):
            m[color].cyl(0.055, 0.22, (hl + 0.02, 0.0, zc), segments=12)
        m[color].cyl(0.055, 0.2, (-hl - 0.02, 0.0, 0.42), segments=12)
        for x in (hl + 0.02, -hl - 0.02):
            d["prp_black"].cyl(0.018, 0.004, (x, 0.0, 0.732 if x > 0 else 0.522), segments=8)
        d["safety_white" if color != "safety_white" else "prp_black"].cyl(0.06, 0.03, (0.2, 0.0, 0.815), segments=16)
        d["prp_black"].cyl(0.03, 0.01, (0.2, 0.0, 0.835), segments=6)
        for x in (-0.28, 0.28):
            d["prp_black"].box((0.24, 0.506, 0.08), (x, 0.0, 0.05))
        d[color].box((2 * hl - 0.06, 0.462, 0.03), (0.0, 0.0, 0.3))
        for x in (-0.32, 0.32):
            d["prp_black"].box((0.2, 0.224, 0.05), (x, 0.0, 0.72))
        sticker = "prp_reflective" if color != "safety_white" else "safety_red"
        for s in (-1, 1):
            d[sticker].box((0.5, 0.004, 0.1), (0.0, s * 0.118, 0.62), roll=s * 0.079)
    return g


def wheelbarrow(b: SiteBuilder, pos, yaw, parent=None):
    """Single-wheel barrow (일륜차): flared steel tray with rolled rim, tube frame, grips, legs, tyre and hub."""
    g = b.group("wheelbarrow", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    m, d = _mb(b, g)
    TR, F = "prp_wb_green", "steel_dark"
    wx, wr = 0.55, 0.18
    with m, d:
        bot, top, z0, h = (-0.17, 0.33, -0.2, 0.2), (-0.25, 0.58, -0.31, 0.31), 0.38, 0.26
        _basin(m[TR], bot, top, h, 0.015, z0)
        zt = z0 + h
        _path(d[TR], [(top[0], top[2], zt), (top[1], top[2], zt), (top[1], top[3], zt), (top[0], top[3], zt)],
              0.012, seg=6, closed=True)
        # wheel
        m["rubber"].cyl(wr, 0.06, (wx, 0.0, wr), axis="Y", segments=20)
        d["rubber"].frustum(wr - 0.025, wr, 0.012, (wx, 0.036, wr), axis="Y", segments=20)
        d["rubber"].frustum(wr, wr - 0.025, 0.012, (wx, -0.036, wr), axis="Y", segments=20)
        d["paint_silver"].cyl(0.09, 0.086, (wx, 0.0, wr), axis="Y", segments=16)
        d[F].cyl(0.015, 0.16, (wx, 0.0, wr), axis="Y", segments=8)
        # frame: handles, fork, braces, legs
        for s in (-1, 1):
            A, B, C, D = (-0.82, s * 0.28, 0.6), (-0.15, s * 0.21, 0.36), (0.45, s * 0.07, 0.24), (wx, s * 0.065, wr)
            _path(m[F], [A, B, C, D], 0.017, seg=8)
            gl = 0.16 / math.dist(A, B)
            _tube(d["rubber"], (A[0] - 0.01, A[1], A[2]), tuple(a + (bb - a) * gl for a, bb in zip(A, B)), 0.021, seg=8)
            _path(m[F], [(-0.2, s * 0.215, 0.37), (-0.27, s * 0.23, 0.02), (-0.12, s * 0.23, 0.02)], 0.014, seg=6)
            _tube(d[F], (0.22, s * 0.12, 0.28), (0.22, s * 0.12, z0), 0.012)
            _tube(d[F], (-0.1, s * 0.2, 0.36), (-0.1, s * 0.15, z0), 0.012)
        _tube(m[F], (-0.15, -0.21, 0.36), (-0.15, 0.21, 0.36), 0.014)
        _tube(d[F], (0.22, -0.12, 0.28), (0.22, 0.12, 0.28), 0.012)
        _tube(d[F], (-0.24, -0.23, 0.12), (-0.24, 0.23, 0.12), 0.012)
    return g


# ---------------------------------------------------------------------------
# Stacked materials
# ---------------------------------------------------------------------------


def _pallet_parts(m, L=1.1, W=1.1):
    """Block pallet: bottom boards, 9 blocks, stringer boards, 7 deck boards (top at 0.125)."""
    P, A = m["pallet"], m["prp_pallet_b"]
    for y in (-0.48, 0.0, 0.48):
        P.box((L, 0.12, 0.02), (0.0, y, 0.01))
        P.box((L, 0.12, 0.02), (0.0, y, 0.09))
        for x in (-0.49, 0.0, 0.49):
            A.box((0.12, 0.12, 0.06), (x, y, 0.05))
    for i in range(7):
        (A if i % 3 == 1 else P).box((0.12, W, 0.025), (-0.48 + i * 0.16, 0.0, 0.1125))


def pallet(b: SiteBuilder, pos, yaw=0.0, parent=None, on_ground=True):
    """1.1 x 1.1 wooden block pallet; returns (group, top height)."""
    p = b.group("pallet", pos=pos, yaw=yaw, parent=parent, on_ground=on_ground)
    with b.batches(p, "pallet") as m:
        _pallet_parts(m)
    return p, 0.125


def brick_pallet(b, pos, yaw=0.0, parent=None):
    """Red bricks (190 x 90 x 57) in 12 interlocked layers on a pallet, with PP straps."""
    p, top = pallet(b, pos, yaw, parent)
    rng = random.Random(_seed(*pos[:2], 1))
    m, d = _mb(b, p)
    lh, nl = 0.0625, 12
    H = lh * nl
    with m, d:
        m["prp_brick_dark"].box((0.97, 0.97, H - 0.004), (0.0, 0.0, top + H / 2))
        for k in range(nl):
            z = top + lh * k + 0.0305
            nx, ny, sx, sy = (5, 10, 0.19, 0.09) if k % 2 == 0 else (10, 5, 0.09, 0.19)
            px, py = 0.98 / nx, 0.98 / ny
            for i in range(nx):
                for j in range(ny):
                    mat = "brick" if rng.random() < 0.6 else "prp_brick_b"
                    d[mat].box((sx, sy, 0.057), (-0.49 + px * (i + 0.5) + rng.uniform(-0.002, 0.002),
                                                 -0.49 + py * (j + 0.5) + rng.uniform(-0.002, 0.002), z),
                               yaw=rng.uniform(-0.012, 0.012))
        for s in (-0.3, 0.3):
            d["prp_print_blue"].box((1.0, 0.02, 0.003), (0.0, s, top + H + 0.0015))
            d["prp_print_blue"].box((0.02, 1.0, 0.003), (s, 0.0, top + H + 0.003))
            for e in (-1, 1):
                d["prp_print_blue"].box((0.003, 0.02, H), (e * 0.495, s, top + H / 2))
                d["prp_print_blue"].box((0.02, 0.003, H), (s, e * 0.495, top + H / 2))
    return p


def block_pallet(b, pos, yaw=0.0, parent=None, layers=4):
    """Hollow concrete blocks (390 x 190 x 190, two cells) stacked on a pallet."""
    p, top = pallet(b, pos, yaw, parent)
    rng = random.Random(_seed(*pos[:2], 2))
    m, d = _mb(b, p)
    lh = 0.195
    H = layers * lh
    with m, d:
        m["prp_block_dark"].box((0.98, 0.78, H - 0.16), (0.0, 0.0, top + (H - 0.16) / 2))
        for k in range(layers):
            zc = top + k * lh + 0.095
            for i in range(5):
                for j in range(2):
                    x = -0.4 + 0.2 * i + rng.uniform(-0.004, 0.004)
                    y = -0.2 + 0.4 * j + rng.uniform(-0.004, 0.004)
                    B = d["block" if rng.random() < 0.65 else "prp_block_b"]
                    for s in (-1, 1):
                        B.box((0.028, 0.39, 0.19), (x + s * 0.081, y, zc))
                        B.box((0.134, 0.028, 0.19), (x, y + s * 0.181, zc))
                    B.box((0.134, 0.028, 0.19), (x, y, zc))
    return p


def cement_pallet(b, pos, yaw=0.0, parent=None, layers=5, rng=None):
    """40 kg paper cement bags (rounded pillows with print band) stacked 2 x 2 per layer."""
    rng = rng or random.Random(0)
    p, top = pallet(b, pos, yaw, parent)
    m, d = _mb(b, p)
    H = layers * 0.12
    with m, d:
        m["cement_bag"].box((0.98, 0.86, H - 0.03), (0.015, 0.0, top + (H - 0.03) / 2))
        for layer in range(layers):
            for i in range(2):
                for j in range(2):
                    x = -0.26 + 0.52 * i + (0.03 if layer % 2 else 0.0)
                    y = -0.23 + 0.46 * j
                    z = top + 0.063 + layer * 0.12
                    yw = rng.uniform(-0.06, 0.06)
                    _superquad(d["cement_bag"], (0.5, 0.44, 0.13), (x, y, z), e1=0.45, e2=0.16, yaw=yw)
                    if layer == layers - 1:
                        d["prp_print_red" if (i + j) % 2 else "prp_print_blue"].box(
                            (0.07, 0.34, 0.003), (x + 0.1, y, z + 0.0645), yaw=yw)
    return p


def jumbo_bag(b, pos, yaw=0.0, parent=None, fill="sand"):
    """1 m^3 bulk bag (톤백): bulging woven body, sagging top skirt with the fill heaped inside, four lifting
    loops, corner belts and a document pocket; ``fill`` is the material visible on top."""
    g = b.group("jumbo_bag", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    rng = random.Random(_seed(*pos[:2], 3))
    m, d = _mb(b, g)

    def sag(x, y, z):
        k = 1.0 + 0.045 * math.cos(math.pi * z / 0.9)
        if z > 0:
            z -= 0.07 * max(0.0, 1.0 - (x * x + y * y) / 0.16) * (z / 0.45) ** 6
        return x * k, y * k, z

    with m, d:
        _superquad(m["jumbo_bag"], (0.96, 0.96, 0.9), (0.0, 0.0, 0.45), e1=0.22, e2=0.3, nu=24, nv=12,
                   deform=sag)
        _mound(d[fill], 0.36, 0.1, pos=(0.0, 0.0, 0.84), seed=rng.randrange(1000), nr=5, na=20, rough=0.2,
               sink=0.0)
        # skirt: sagging rim around the opening
        c = 0.42
        corners = [(c, c), (-c, c), (-c, -c), (c, -c)]
        for (x0, y0), (x1, y1) in zip(corners, corners[1:] + corners[:1]):
            pm = ((x0 + x1) / 2, (y0 + y1) / 2, 0.86 + rng.uniform(-0.01, 0.01))
            d["jumbo_bag"].beam((x0, y0, 0.93), pm, 0.012, 0.09)
            d["jumbo_bag"].beam(pm, (x1, y1, 0.93), 0.012, 0.09)
        # lifting loops & corner belts
        for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            pa, pb = np.array((sx * 0.475, sy * 0.33, 0.78)), np.array((sx * 0.33, sy * 0.475, 0.78))
            ctrl = np.array((sx * 0.56, sy * 0.56, 1.22 + rng.uniform(-0.04, 0.03)))
            pts = [tuple((1 - t) ** 2 * pa + 2 * (1 - t) * t * ctrl + t * t * pb) for t in np.linspace(0, 1, 9)]
            for p0, p1 in zip(pts[:-1], pts[1:]):
                d["prp_belt"].beam(p0, p1, 0.045, 0.008)
            d["prp_belt"].box((0.05, 0.012, 0.72), (sx * 0.452, sy * 0.452, 0.45), yaw=math.atan2(sx, -sy))
        d["safety_white"].box((0.24, 0.004, 0.3), (0.12, -0.505, 0.52))
        d["prp_print_blue"].box((0.24, 0.005, 0.04), (0.12, -0.506, 0.65))
    return g


def euroform_stack(b, pos, yaw=0.0, parent=None, panels=10):
    """Euroform panels (600 x 1200 x 63.5) stacked face-down on timber bearers: steel frames with pin holes,
    coated plywood faces, cross ribs on the top panel."""
    g = b.group("euroform_stack", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    rng = random.Random(_seed(*pos[:2], panels))
    m, d = _mb(b, g)
    E, ph = "euroform", 0.065
    with m, d:
        for x in (-0.45, 0.45):
            m["timber"].box((0.09, 0.7, 0.09), (x, 0.0, 0.045))
        hc = (panels - 1) * ph + 0.012
        m[E].box((1.17, 0.57, hc), (0.0, 0.0, 0.09 + hc / 2))
        for k in range(panels):
            zb = 0.09 + ph * k
            ox, oy = 0.01 * (k % 2) + rng.uniform(-0.006, 0.006), rng.uniform(-0.004, 0.004)
            d["plywood"].box((1.19, 0.59, 0.012), (ox, oy, zb + 0.006))
            for s in (-1, 1):
                d[E].box((1.2, 0.006, 0.063), (ox, oy + s * 0.297, zb + 0.0315))
                d[E].box((0.006, 0.6, 0.063), (ox + s * 0.597, oy, zb + 0.0315))
                for i in range(8):
                    d["prp_black"].box((0.018, 0.002, 0.012), (ox - 0.525 + 0.15 * i, oy + s * 0.3005, zb + 0.036))
                for i in range(3):
                    d["prp_black"].box((0.002, 0.018, 0.012), (ox + s * 0.6005, oy - 0.15 + 0.15 * i, zb + 0.036))
            if k == panels - 1:
                for xx in (-0.3, 0.0, 0.3):
                    d[E].box((0.006, 0.588, 0.05), (ox + xx, oy, zb + 0.037))
                for s in (-1, 1):
                    d[E].box((1.19, 0.022, 0.004), (ox, oy + s * 0.284, zb + 0.061))
                    d[E].box((0.022, 0.588, 0.004), (ox + s * 0.584, oy, zb + 0.061))
                for _ in range(5):
                    d["concrete"].box((rng.uniform(0.05, 0.15), rng.uniform(0.04, 0.1), 0.002),
                                      (ox + rng.uniform(-0.5, 0.5), oy + rng.uniform(-0.22, 0.22), zb + 0.013))
    return g


def plywood_stack(b, pos, yaw=0.0, parent=None, height=0.45):
    """Stack of 1220 x 2440 coated plywood sheets with visible sheet lines, on bearers, banded."""
    g = b.group("plywood_stack", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    rng = random.Random(_seed(*pos[:2], 4))
    m, d = _mb(b, g)
    n = max(1, int(round(height / 0.0122)))
    with m, d:
        for x in (-0.9, 0.0, 0.9):
            m["timber"].box((0.09, 1.2, 0.09), (x, 0.0, 0.045))
        m["prp_plywood_edge"].box((2.42, 1.2, height - 0.004), (0.0, 0.0, 0.09 + (height - 0.004) / 2))
        for k in range(n):
            z = 0.09 + (k + 0.5) * height / n
            mat = "plywood" if k == n - 1 or rng.random() < 0.3 else "prp_plywood_raw"
            d[mat].box((2.44, 1.22, height / n * 0.85), (rng.uniform(-0.006, 0.006), rng.uniform(-0.006, 0.006), z))
        for x in (-0.7, 0.7):
            d["steel_dark"].box((0.03, 1.235, 0.002), (x, 0.0, 0.09 + height + 0.001))
            for s in (-1, 1):
                d["steel_dark"].box((0.03, 0.002, height), (x, s * 0.619, 0.09 + height / 2))
    return g


def timber_stack(b, pos, yaw=0.0, parent=None, layers=4, count=6, length=3.6):
    """Stack of 90 x 90 lumber (각재) with stickers between layers and light end grain."""
    g = b.group("timber_stack", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    rng = random.Random(_seed(*pos[:2], 5))
    m, d = _mb(b, g)
    pitch = 0.11
    with m, d:
        for x in (-length / 3, length / 3):
            m["timber"].box((0.09, 0.12 * count + 0.1, 0.09), (x, 0.0, 0.045))
        for k in range(layers):
            z = 0.09 + k * 0.115 + 0.045
            for j in range(count):
                y = (j - (count - 1) / 2) * pitch + rng.uniform(-0.005, 0.005)
                ln, ox = length - rng.uniform(0.0, 0.08), rng.uniform(-0.04, 0.04)
                m["timber" if rng.random() < 0.6 else "prp_timber_b"].box((ln, 0.09, 0.09), (ox, y, z))
                for s in (-1, 1):
                    d["prp_timber_end"].box((0.004, 0.084, 0.084), (ox + s * (ln / 2 + 0.001), y, z))
            if k < layers - 1:
                for x in (-length / 3, 0.0, length / 3):
                    m["timber"].box((0.04, pitch * count, 0.025), (x, 0.0, z + 0.045 + 0.0125))
    return g


def pipe_bundle(b, pos, yaw=0.0, parent=None, length=3.0, rows=3, radius=0.03, material="steel_pipe",
                name="pipe_bundle"):
    """Bundle of lying pipes / rebar along local x on two sleepers, with binding wire/straps;
    pipes show hollow ends, rebar shows painted grade marks and a tag."""
    g = b.group(name, pos=pos, yaw=yaw, parent=parent, on_ground=True)
    rng = random.Random(_seed(length, rows, radius, 6))
    m, d = _mb(b, g)
    width = (2 * rows + 1) * radius * 2.1
    seg = 10 if radius >= 0.025 else 8
    hollow = material != "rebar"
    inner = "rubber" if material == "steel_dark" else "steel_dark"
    with m, d:
        for x in (-length / 3, length / 3):
            m["timber"].box((0.1, width + 0.2, 0.1), (x, 0.0, 0.05))
        centres = []
        for layer in range(rows):
            n = 2 * rows - layer
            for j in range(n):
                y = (j - (n - 1) / 2) * 2.1 * radius
                z = 0.1 + radius + layer * 1.8 * radius
                ox = rng.uniform(-1.0, 1.0) * min(0.06, 0.02 * length)
                m[material].cyl(radius, length, (ox, y, z), axis="X", segments=seg)
                centres.append((y, z))
                for s in (-1, 1):
                    ex = ox + s * (length / 2 + 0.0015)
                    if hollow:
                        d[inner].cyl(radius * 0.8, 0.003, (ex, y, z), axis="X", segments=seg)
                    elif rng.random() < 0.7:
                        d["safety_yellow"].cyl(radius * 1.02, 0.003, (ex, y, z), axis="X", segments=seg)
        hull = _hull2d([(round(y + radius * 1.08 * math.cos(a), 5), round(z + radius * 1.08 * math.sin(a), 5))
                        for y, z in centres for a in np.linspace(0, TAU, 12, endpoint=False)])
        ties = (-length / 4, length / 4) if hollow else (-0.38 * length, 0.0, 0.38 * length)
        for xb in ties:
            _path(d["prp_belt" if hollow else "steel_dark"], [(xb, y, z) for y, z in hull],
                  0.006 if hollow else 0.003, seg=4, closed=True)
        if not hollow:
            ytop = max(y for y, _ in hull)
            d["safety_white"].box((0.07, 0.003, 0.05), (ties[-1], ytop + 0.01, 0.1 + rows * radius))
    return g


def shoring_props_bundle(b, pos, yaw=0.0, parent=None):
    """Steel pipe supports (동바리/파이프 서포트) lying alternately in a rack: painted outer tube, galvanised
    inner tube, adjusting collar, pin and square end plates."""
    g = b.group("props_bundle", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    m, d = _mb(b, g)
    ro, ri, pitch = 0.030, 0.024, 0.105
    with m, d:
        for x in (-1.07, 1.07):
            m["timber"].box((0.1, 0.64, 0.1), (x, 0.0, 0.05))
        for x in (-1.2, 1.2):
            m["safety_yellow"].box((0.06, 0.66, 0.1), (x, 0.0, 0.05))
            for y in (-0.3, 0.3):
                m["safety_yellow"].box((0.05, 0.05, 0.6), (x, y, 0.3))
        for layer in range(3):
            n = 5 - layer
            for j in range(n):
                y = (j - (n - 1) / 2) * pitch
                zc = 0.1 + ro + layer * 0.095
                s = 1 if (j + layer) % 2 == 0 else -1
                m["prp_support"].cyl(ro, 1.75, (s * -0.65, y, zc), axis="X", segments=10)
                d["steel_pipe"].cyl(ri, 1.55, (s * 0.73, y, zc), axis="X", segments=10)
                d["steel_dark"].box((0.01, 0.095, 0.095), (s * -1.53, y, zc))
                d["steel_dark"].box((0.01, 0.095, 0.095), (s * 1.51, y, zc))
                d["prp_support"].cyl(0.042, 0.07, (s * 0.22, y, zc), axis="X", segments=8)
                d["steel_dark"].cyl(0.006, 0.075, (s * 0.38, y, zc), axis="Y", segments=6)
    return g


def sand_pile(b, pos, radius=1.4, height=0.9, material="sand", parent=None, seed=0):
    """Natural heap (rounded crest, concave toe, surface noise) with a few stones at the toe."""
    g = b.group("pile", pos=pos, parent=parent, on_ground=True)
    rng = random.Random(seed + 11)
    m, d = _mb(b, g)
    with m, d:
        _mound(m[material], radius, height, seed=seed, nr=10, na=32, rough=0.1)
        for _ in range(14):
            a, r = rng.uniform(0, TAU), radius * rng.uniform(0.9, 1.12)
            s = rng.uniform(0.04, 0.1)
            _chunk(d["concrete_dark" if rng.random() < 0.5 else "gravel"], (s, s * 0.8, s * 0.6),
                   (r * math.cos(a), r * math.sin(a), s * 0.2), rng, yaw=rng.uniform(0, TAU))
    return g


def rubble_heap(b, pos, radius=1.8, count=40, seed=0, parent=None):
    """Demolition debris: noisy concrete/dirt mound, broken chunks (some with rebar), bricks, timber,
    pipe offcuts and a slab piece with protruding rebar."""
    rng = random.Random(seed)
    g = b.group("rubble", pos=pos, parent=parent, on_ground=True)
    m, d = _mb(b, g)
    with m, d:
        hfn = _mound(m["concrete_old"], radius, radius * 0.45, seed=seed, nr=9, na=30, rough=0.3)
        _mound(m["dirt"], radius * 0.5, radius * 0.24, pos=(radius * 0.45, -radius * 0.4, 0.0), seed=seed + 7,
               nr=6, na=20, rough=0.3)
        for _ in range(count):
            r = radius * 0.95 * math.sqrt(rng.random())
            a = rng.uniform(0, 2 * math.pi)
            x, y = r * math.cos(a), r * math.sin(a)
            s = rng.uniform(0.15, 0.5)
            z = max(0.0, hfn(x, y)) + s * 0.1
            mat = rng.choice(["concrete_old", "concrete_old", "brick", "block", "concrete_dark", "concrete"])
            rot = dict(yaw=rng.uniform(0, math.pi), pitch=rng.uniform(-0.5, 0.5), roll=rng.uniform(-0.5, 0.5))
            if mat == "brick" and rng.random() < 0.6:
                for _k in range(rng.randint(1, 3)):
                    d["brick"].box((0.19 * rng.uniform(0.5, 1.0), 0.09, 0.057),
                                   (x + rng.uniform(-0.2, 0.2), y + rng.uniform(-0.2, 0.2), z), **rot)
                continue
            _chunk(m[mat], (s, s * rng.uniform(0.5, 1.0), s * rng.uniform(0.3, 0.7)), (x, y, z), rng, **rot)
            if mat in ("concrete_old", "concrete") and s > 0.3 and rng.random() < 0.5:
                R = _rot_matrix(rot["roll"], rot["pitch"], rot["yaw"])
                for _k in range(rng.randint(1, 3)):
                    p0 = np.array((x, y, z)) + R @ np.array((s * 0.3, rng.uniform(-0.2, 0.2) * s, 0.0))
                    p1 = p0 + R @ np.array((rng.uniform(0.2, 0.45), rng.uniform(-0.1, 0.1), rng.uniform(0.0, 0.25)))
                    p2 = p1 + np.array((rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), rng.uniform(-0.15, 0.1)))
                    _path(d["rebar"], [tuple(p0), tuple(p1), tuple(p2)], 0.007, seg=5)
        for _ in range(max(2, count // 10)):
            x, y = rng.uniform(-0.7, 0.7) * radius, rng.uniform(-0.7, 0.7) * radius
            z = max(0.0, hfn(x, y)) + 0.03
            d["timber" if rng.random() < 0.6 else "plywood"].box(
                (rng.uniform(0.5, 1.1), rng.uniform(0.04, 0.12), 0.025), (x, y, z), yaw=rng.uniform(0, math.pi),
                pitch=rng.uniform(-0.4, 0.4))
        x, y = rng.uniform(-0.5, 0.5) * radius, rng.uniform(-0.5, 0.5) * radius
        _tube(d["steel_pipe"], (x, y, max(0.0, hfn(x, y)) + 0.05), (x + 0.6, y + 0.3, max(0.0, hfn(x, y)) + 0.25),
              0.025, seg=8)
        # slab piece with rebar sticking out of the broken edge
        sc, syaw, spitch = (radius * 0.6, 0.0, 0.2), 0.4, 0.25
        m["concrete_old"].box((1.2, 0.8, 0.12), sc, yaw=syaw, pitch=spitch)
        R = _rot_matrix(0.0, spitch, syaw)
        for k in range(5):
            yl = -0.32 + 0.16 * k
            p0 = np.array(sc) + R @ np.array((0.58, yl, 0.0))
            p1 = np.array(sc) + R @ np.array((0.75 + rng.uniform(0.0, 0.2), yl + rng.uniform(-0.05, 0.05), 0.0))
            p2 = p1 + np.array((rng.uniform(-0.1, 0.15), rng.uniform(-0.1, 0.1), rng.uniform(-0.25, 0.05)))
            _path(d["rebar"], [tuple(p0), tuple(p1), tuple(p2)], 0.007, seg=5)
        # small gravel-sized litter breaking up the mound surface
        for _ in range(count * 3):
            r = radius * 1.02 * math.sqrt(rng.random())
            a = rng.uniform(0, TAU)
            x, y = r * math.cos(a), r * math.sin(a)
            s = rng.uniform(0.04, 0.12)
            _chunk(d[rng.choice(["concrete_old", "concrete_dark", "concrete", "brick", "gravel"])],
                   (s, s * 0.8, s * 0.6), (x, y, max(0.0, hfn(x, y)) + s * 0.15), rng, yaw=rng.uniform(0, 3),
                   pitch=rng.uniform(-0.5, 0.5))
    return g


def tree(b, pos, height=4.5, crown=1.4, parent=None, collide_crown=False, seed=None, stakes=False):
    """Deciduous street tree: flared tapered trunk, main branches and lumpy foliage clusters in several
    greens; ``stakes`` adds a timber tripod support (지주목)."""
    g = b.group("tree", pos=pos, parent=parent, on_ground=True)
    rng = random.Random(seed if seed is not None else _seed(*pos[:2], 7))
    m, d = _mb(b, g)
    fol = b.batches(g, "foliage", collide=collide_crown)
    ht = height * 0.62
    with m, d, fol:
        _rev(m["bark"], [(0.2, -0.03), (0.16, 0.06), (0.125, 0.25), (0.11, ht * 0.5), (0.085, ht * 0.85),
                         (0.06, ht), (0.0, ht + 0.05)], seg=12)
        for k in range(5):
            a = TAU * k / 5 + rng.uniform(-0.3, 0.3)
            _tube(d["bark"], (0.0, 0.0, 0.14), (0.28 * math.cos(a), 0.28 * math.sin(a), -0.02), 0.06, 0.02, seg=6)
        zc = height - 0.45 * crown
        cr = (1.05 * crown, 1.05 * crown, 0.8 * crown)
        mats = ["foliage", "prp_leaf_a", "prp_leaf_b", "prp_leaf_c"]
        _blob(fol["prp_leaf_b"], 0.75 * crown, (0.0, 0.0, zc), rng, seg=16, lump=0.2, scale=(1.1, 1.1, 0.85))
        n = 13
        for i in range(n):
            # golden-angle spiral over the upper ~3/4 of the crown ellipsoid
            el = math.asin(max(-1.0, min(1.0, 1.0 - 1.45 * (i + 0.5) / n)))
            a = i * 2.39996 + rng.uniform(-0.25, 0.25)
            dv = (math.cos(el) * math.cos(a), math.cos(el) * math.sin(a), math.sin(el))
            dist = rng.uniform(0.62, 0.78)
            c = (cr[0] * dist * dv[0], cr[1] * dist * dv[1], zc + cr[2] * dist * dv[2])
            rb = crown * rng.uniform(0.3, 0.42)
            _blob(fol[mats[(i + rng.randrange(2)) % len(mats)]], rb, c, rng, seg=12, lump=0.35,
                  scale=(1.0, 1.0, 0.78))
            if i % 2 == 0 and el < 0.9:
                p0 = (0.0, 0.0, ht * rng.uniform(0.72, 0.98))
                pe = (c[0] * 0.85, c[1] * 0.85, c[2] - rb * 0.3)
                pm = (pe[0] * 0.45, pe[1] * 0.45, p0[2] + (pe[2] - p0[2]) * 0.7)
                _tube(d["bark"], p0, pm, 0.05, 0.032, seg=6)
                _tube(d["bark"], pm, pe, 0.032, 0.012, seg=6)
        if stakes:
            tops = []
            for k in range(3):
                a = TAU * k / 3 + 0.5
                p0, p1 = (0.6 * math.cos(a), 0.6 * math.sin(a), 0.0), (0.16 * math.cos(a), 0.16 * math.sin(a), 1.7)
                _tube(d["timber"], p0, p1, 0.035, seg=8)
                tops.append(tuple(p0[i] + (p1[i] - p0[i]) * 0.88 for i in range(3)))
            _path(d["timber"], tops, 0.025, seg=6, closed=True)
            _rev(d["rubber"], [(0.13, 1.45), (0.135, 1.47), (0.135, 1.55), (0.13, 1.57)], seg=12)
    return g


# ---------------------------------------------------------------------------
# Street furniture
# ---------------------------------------------------------------------------


def _insulator(d, x, y, zb, scale=1.0):
    """Polymer/porcelain pin insulator with three sheds on a steel stem; returns the top height."""
    d["steel_dark"].cyl(0.012, 0.035, (x, y, zb + 0.0175), segments=6)
    prof = [(0.018, 0.0), (0.05, 0.02), (0.05, 0.03), (0.026, 0.045), (0.045, 0.06), (0.045, 0.07),
            (0.024, 0.085), (0.04, 0.1), (0.04, 0.11), (0.022, 0.125), (0.026, 0.15), (0.0, 0.155)]
    _rev(d["prp_porcelain"], [(r * scale, z * scale) for r, z in prof], pos=(x, y, zb + 0.03), seg=12, smooth=0.6)
    return zb + 0.03 + 0.155 * scale


def utility_pole(b: SiteBuilder, pos, yaw=0.0, parent=None, transformer=False, lamp=True):
    """Tapered concrete utility pole (~10 m): steel crossarms with braces and pin insulators, optional pole
    transformers with cut-out switches, LED street lamp, step bolts, cable riser, telecom closure and slack
    coil, ID plate. Returns the site-frame positions of the three top-wire attachment points."""
    g = b.group("utility_pole", pos=pos, yaw=yaw, parent=parent)
    H = 10.0
    m, d = _mb(b, g)

    def rz(z):
        return 0.19 + (0.115 - 0.19) * z / H

    G = "prp_galv"
    z_attach = 0.0
    arm_x = {}
    with m, d:
        _rev(m["prp_pole"], [(0.19, -0.02), (0.115, H), (0.07, H + 0.03), (0.0, H + 0.05)], seg=20)
        _rev(d["concrete_dark"], [(0.075, H + 0.02), (0.0, H + 0.08)], seg=12)
        for z in (9.4, 8.6):
            ax = rz(z) + 0.0375
            arm_x[z] = ax
            d[G].box((0.075, 2.0, 0.075), (ax, 0.0, z))
            _rev(d[G], [(rz(z) + 0.004, z - 0.06), (rz(z) + 0.012, z - 0.05), (rz(z) + 0.012, z + 0.05),
                        (rz(z) + 0.004, z + 0.06)], seg=16)
            zb = z - 0.55
            _rev(d[G], [(rz(zb) + 0.004, zb - 0.04), (rz(zb) + 0.012, zb - 0.03), (rz(zb) + 0.012, zb + 0.03),
                        (rz(zb) + 0.004, zb + 0.04)], seg=16)
            for s in (-1, 1):
                d[G].beam((ax, s * 0.55, z - 0.03), (rz(zb) + 0.015, s * 0.03, zb), 0.04, 0.008)
            for y in (-0.85, 0.0, 0.85):
                top = _insulator(d, ax, y, z + 0.0375)
                if z == 9.4:
                    z_attach = top
        # neutral / low-voltage rack lower down
        if not transformer:
            zl = 7.2
            d[G].box((0.06, 0.06, 0.5), (rz(zl) + 0.03, 0.0, zl))
            for k in range(3):
                d["prp_porcelain"].cyl(0.035, 0.05, (rz(zl) + 0.09, 0.0, zl - 0.18 + 0.18 * k), axis="X",
                                       segments=10)
        if transformer:
            for z in (6.75, 7.3):
                d["steel_dark"].box((0.08, 1.3, 0.08), (rz(z) + 0.05, 0.0, z))
            for y in (-0.36, 0.36):
                tx = 0.5
                _rev(d["prp_transformer"], [(0.0, 6.58), (0.23, 6.58), (0.24, 6.62), (0.24, 7.36), (0.25, 7.38),
                                            (0.25, 7.42), (0.2, 7.46), (0.0, 7.48)], pos=(tx, y, 0.0), seg=20)
                for k in range(9):
                    a = math.pi * (0.35 + 1.3 * k / 8)
                    d["prp_transformer"].box((0.05, 0.008, 0.5), (tx + 0.26 * math.cos(a), y + 0.26 * math.sin(a), 6.92),
                                             yaw=a)
                for dx in (-0.08, 0.08):
                    _insulator(d, tx + dx, y, 7.44, scale=0.7)
                for dy in (-0.09, 0.0, 0.09):
                    d["prp_black"].cyl(0.018, 0.06, (tx + 0.27, y + dy, 7.2), axis="X", segments=8)
                for z in (6.75, 7.3):
                    d["steel_dark"].box((0.3, 0.06, 0.06), (0.33, y, z))
            # cut-out switches on a short arm, leads down to the bushings
            zc = 7.9
            d[G].box((0.075, 1.4, 0.075), (rz(zc) + 0.0375, 0.0, zc))
            for y in (-0.5, 0.0, 0.5):
                cx = rz(zc) + 0.12
                _tube(d["prp_porcelain"], (cx, y, zc + 0.02), (cx + 0.05, y, zc + 0.32), 0.028, seg=8)
                _tube(d["prp_black"], (cx + 0.07, y, zc + 0.04), (cx + 0.1, y, zc + 0.3), 0.012, seg=6)
                _path(d["rubber"], [(arm_x[8.6], y, 8.6 + 0.2), (cx + 0.06, y, zc + 0.34)], 0.006, seg=4)
                yt = -0.36 if y < 0 else 0.36
                _path(d["rubber"], [(cx + 0.08, y, zc + 0.02), (0.5 + 0.08 * (1 if y >= 0 else -1), yt, 7.6)],
                      0.006, seg=4)
        if lamp:
            _rev(d[G], [(rz(7.6) + 0.004, 7.55), (rz(7.6) + 0.012, 7.56), (rz(7.6) + 0.012, 7.66),
                        (rz(7.6) + 0.004, 7.67)], seg=16)
            _path(d[G], [(0.0, -rz(7.6), 7.6), (0.0, -0.6, 7.86), (0.0, -1.55, 7.99)], 0.032, seg=10)
            d["paint_gray"].box((0.26, 0.6, 0.07), (0.0, -1.78, 7.98), roll=0.08)
            d["headlight"].box((0.2, 0.46, 0.012), (0.0, -1.8, 7.94), roll=0.08)
            for k in range(4):
                d["paint_gray"].box((0.2, 0.012, 0.03), (0.0, -1.62 - 0.1 * k, 8.03), roll=0.08)
        # step bolts (발판볼트)
        for i, z in enumerate(np.arange(1.9, 8.3, 0.45)):
            a = math.pi + (0.5 if i % 2 else -0.5)
            r = rz(z)
            p0 = (r * 0.8 * math.cos(a), r * 0.8 * math.sin(a), z)
            p1 = ((r + 0.2) * math.cos(a), (r + 0.2) * math.sin(a), z)
            _tube(d["steel_dark"], p0, p1, 0.011, seg=6)
            _tube(d["steel_dark"], p1, (p1[0], p1[1], z + 0.04), 0.011, seg=6)
        # cable riser to underground + telecom cable, closure and slack coil
        rx = -(0.19 + 0.05)
        _tube(d[G], (rx, 0.0, 0.0), (-(rz(3.2) + 0.05), 0.0, 3.2), 0.04, seg=10)
        _rev(d["rubber"], [(0.04, 3.2), (0.05, 3.22), (0.05, 3.3), (0.0, 3.32)], pos=(-(rz(3.2) + 0.05), 0.0, 0.0),
             seg=10)
        for z in (0.9, 1.9, 2.9):
            d[G].box((0.06, 0.1, 0.03), (-(rz(z) + 0.02), 0.0, z))
        _path(d["rubber"], [(-(rz(3.3) + 0.05), 0.0, 3.3), (-(rz(4.5) + 0.04), 0.0, 4.5),
                            (-(rz(5.4) + 0.12), 0.0, 5.45)], 0.016, seg=6)
        d["prp_black"].cyl(0.08, 0.5, (-(rz(5.6) + 0.12), 0.0, 5.6), axis="Y", segments=12)
        d["steel_dark"].box((0.12, 0.04, 0.04), (-(rz(5.6) + 0.06), 0.0, 5.6))
        for k in range(3):
            pts = [(-(rz(5.0) + 0.08) - 0.015 * k, 0.28 + 0.27 * math.cos(t), 5.0 + 0.27 * math.sin(t))
                   for t in np.linspace(0, TAU, 13)]
            _path(d["rubber"], pts, 0.012, seg=5)
        # ID / number plates
        d["sign_board"].box((0.012, 0.18, 0.3), (rz(2.0) + 0.006, 0.0, 2.0))
        d["safety_white"].box((0.012, 0.16, 0.12), (rz(2.5) + 0.006, 0.0, 2.5))
    c, s = math.cos(yaw), math.sin(yaw)
    ax = arm_x[9.4]
    return [(pos[0] + c * ax - s * y, pos[1] + s * ax + c * y, pos[2] + z_attach) for y in (-0.85, 0.0, 0.85)]


def wire(b: SiteBuilder, p0, p1, parent=None, sag=0.35, segments=4):
    """Overhead cable following a parabolic sag (visual only, one mesh per wire)."""
    g = parent or b.root
    n = max(2 * segments, 6)
    pts = []
    for i in range(n + 1):
        t = i / n
        p = [a + (c - a) * t for a, c in zip(p0, p1)]
        p[2] -= 4 * sag * t * (1 - t)
        pts.append(tuple(p))
    with b.batches(g, "wire", collide=False) as m:
        _path(m["rubber"], pts, 0.012, seg=6)


def fire_hydrant(b: SiteBuilder, pos, parent=None):
    """Above-ground twin-outlet hydrant (지상식 쌍구 소화전): flanged red barrel with bolts, dome bonnet with
    operating nut, two capped outlets with chains, reflective band."""
    g = b.group("hydrant", pos=pos, parent=parent)
    m, d = _mb(b, g)
    R = "safety_red"
    with m, d:
        _rev(m[R], [(0.0, 0.0), (0.17, 0.0), (0.17, 0.03), (0.1, 0.035), (0.1, 0.12), (0.13, 0.12), (0.13, 0.15),
                    (0.105, 0.15), (0.105, 0.62), (0.118, 0.62), (0.118, 0.66), (0.1, 0.67), (0.075, 0.735),
                    (0.04, 0.765), (0.0, 0.77)], seg=24, smooth=0.6)
        for k in range(8):
            a = TAU * k / 8
            d["steel_dark"].cyl(0.01, 0.02, (0.117 * math.cos(a), 0.117 * math.sin(a), 0.16), segments=6)
            d["steel_dark"].cyl(0.01, 0.02, (0.106 * math.cos(a), 0.106 * math.sin(a), 0.67), segments=6)
        for k in range(4):
            a = TAU * k / 4 + 0.4
            d["steel_dark"].cyl(0.012, 0.02, (0.145 * math.cos(a), 0.145 * math.sin(a), 0.035), segments=6)
        d["steel_dark"].cyl(0.032, 0.05, (0.0, 0.0, 0.785), segments=5)
        for s in (-1, 1):
            d[R].cyl(0.045, 0.06, (0.0, s * 0.125, 0.47), axis="Y", segments=16)
            d["prp_brass"].cyl(0.052, 0.022, (0.0, s * 0.163, 0.47), axis="Y", segments=16)
            d[R].cyl(0.049, 0.02, (0.0, s * 0.183, 0.47), axis="Y", segments=16)
            d["steel_dark"].cyl(0.016, 0.014, (0.0, s * 0.198, 0.47), axis="Y", segments=5)
            _path(d["steel_dark"], [(0.03, s * 0.18, 0.44), (0.05, s * 0.15, 0.37), (0.04, s * 0.105, 0.34)], 0.004,
                  seg=4)
        _band(d["prp_reflective"], lambda z: 0.105, 0.55, 0.6, off=0.003)
    return g


def bollard(b: SiteBuilder, pos, parent=None):
    """Steel sidewalk bollard: slight taper, domed top, base flange with bolts, yellow and white bands."""
    g = b.group("bollard", pos=pos, parent=parent)
    m, d = _mb(b, g)
    with m, d:
        _rev(m["paint_gray"], [(0.0, 0.0), (0.13, 0.0), (0.13, 0.02), (0.1, 0.025), (0.096, 0.8), (0.088, 0.84),
                               (0.06, 0.87), (0.0, 0.88)], seg=24, smooth=0.6)

        def rz(z):
            return 0.1 + (0.096 - 0.1) * (z - 0.025) / 0.775

        _band(d["tactile"], rz, 0.68, 0.74, off=0.003)
        _band(d["prp_reflective"], rz, 0.62, 0.645, off=0.003)
        for k in range(4):
            a = TAU * k / 4 + math.pi / 4
            d["steel_dark"].cyl(0.012, 0.02, (0.115 * math.cos(a), 0.115 * math.sin(a), 0.025), segments=6)
    return g


# ---------------------------------------------------------------------------
# New site equipment
# ---------------------------------------------------------------------------


def wheel_wash(b: SiteBuilder, pos, yaw, parent=None):
    """Gate wheel wash (세륜기), travel along local x: grated steel platform over a muddy sump with ramps,
    side walls with spray headers and nozzles, settling tank (+y) with pump and control box.
    Footprint ~6.0 x 4.1 m (x -3..3, y -1.55..2.6)."""
    g = b.group("wheel_wash", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    m, d = _mb(b, g)
    Lh, Wh, zd = 2.1, 1.35, 0.25
    BL, S = "prp_ww_blue", "steel_dark"
    with m, d:
        m["concrete_dark"].box((2 * Lh, 2 * Wh, 0.05), (0.0, 0.0, 0.025))
        d["prp_mud_water"].box((2 * Lh - 0.1, 2 * Wh - 0.1, 0.02), (0.0, 0.0, zd - 0.12))
        for s in (-1, 1):
            m[S].box((2 * Lh, 0.15, zd - 0.035), (0.0, s * (Wh - 0.02), (zd - 0.035) / 2))
        for x in (-Lh + 0.075, 0.0, Lh - 0.075):
            m[S].box((0.15, 2 * Wh, zd - 0.035), (x, 0.0, (zd - 0.035) / 2))
        n = int(2 * Wh / 0.05)
        for i in range(n + 1):
            m[S].box((2 * Lh, 0.008, 0.035), (0.0, -Wh + i * 2 * Wh / n, zd - 0.0175))
        for x in np.arange(-Lh + 0.15, Lh, 0.3):
            d[S].box((0.01, 2 * Wh, 0.03), (x, 0.0, zd - 0.027))
        slope = math.atan2(zd, 0.9)
        for s in (-1, 1):
            _ramp(m[S], (s * (Lh + 0.9), 0.0, 0.0), (s * Lh, 0.0, zd), 2 * Wh, 0.03)
            for k in range(1, 7):
                t = k / 7
                d["steel_pipe"].box((0.02, 2 * Wh - 0.04, 0.012),
                                    (s * (Lh + 0.9 * t), 0.0, zd * (1 - t) + 0.004), pitch=s * slope)
            d["safety_yellow"].box((0.1, 2 * Wh, 0.008), (s * (Lh - 0.05), 0.0, zd + 0.004))
        wh = 1.1
        for s in (-1, 1):
            yw = s * (Wh + 0.1)
            m[BL].box((2 * Lh, 0.08, wh), (0.0, yw, zd + wh / 2))
            m[S].box((2 * Lh, 0.2, zd), (0.0, yw, zd / 2))
            for x in np.linspace(-Lh + 0.03, Lh - 0.03, 6):
                d[BL].box((0.06, 0.14, wh), (x, yw + s * 0.03, zd + wh / 2))
            d["safety_yellow"].box((2 * Lh + 0.06, 0.16, 0.06), (0.0, yw, zd + wh + 0.03))
            for x0 in (-Lh, Lh - 0.8):
                for k in range(0, 8, 2):
                    d["prp_black"].box((0.1, 0.162, 0.062), (x0 + 0.15 + 0.1 * k, yw, zd + wh + 0.03))
            yi = s * (Wh + 0.01)
            for zz in (zd + 0.18, zd + 0.55):
                d["steel_pipe"].cyl(0.03, 2 * Lh - 0.2, (0.0, yi, zz), axis="X", segments=10)
                for x in np.linspace(-Lh + 0.25, Lh - 0.25, 9):
                    d["prp_brass"].cyl(0.012, 0.05, (x, yi - s * 0.045, zz - 0.01), axis="Y", segments=6)
            for zz in (zd + 0.18, zd + 0.55):
                for x in (-Lh + 0.3, Lh - 0.3):
                    d[S].box((0.03, 0.06, 0.03), (x, s * (Wh + 0.045), zz))
        # settling tank with baffles and muddy water
        ty0, ty1, tx = Wh + 0.2, Wh + 1.1, 1.5
        _basin(m[BL], (-tx, tx, ty0, ty1), (-tx, tx, ty0, ty1), 0.95, 0.04)
        d["prp_mud_water"].box((2 * tx - 0.08, ty1 - ty0 - 0.08, 0.02), (0.0, (ty0 + ty1) / 2, 0.8))
        for x in (-0.5, 0.5):
            d[BL].box((0.03, ty1 - ty0 - 0.08, 0.72), (x, (ty0 + ty1) / 2, 0.45))
        d["safety_yellow"].box((2 * tx + 0.02, 0.05, 0.03), (0.0, ty1 - 0.02, 0.965))
        # pump set on a plate over the tank
        px, py = 1.0, (ty0 + ty1) / 2
        m[S].box((0.8, ty1 - ty0 + 0.02, 0.03), (px, py, 0.965))
        m["paint_gray"].cyl(0.13, 0.42, (px + 0.12, py, 1.12), axis="X", segments=16)
        for k in range(6):
            a = TAU * k / 6
            d["paint_gray"].box((0.36, 0.012, 0.012), (px + 0.12, py + 0.135 * math.cos(a), 1.12 + 0.135 * math.sin(a)),
                                roll=a)
        d["paint_gray"].cyl(0.1, 0.05, (px + 0.36, py, 1.12), axis="X", segments=16)
        m["paint_blue"].cyl(0.11, 0.12, (px - 0.18, py, 1.1), axis="X", segments=16)
        d[S].box((0.5, 0.2, 0.04), (px, py, 1.0))
        _path(d["steel_pipe"], [(px - 0.18, py, 1.2), (px - 0.18, py, 1.5), (px - 0.18, Wh + 0.01, 1.5),
                                (px - 0.18, Wh + 0.01, zd + 0.55)], 0.035, seg=10)
        _path(d["rubber"], [(px - 0.25, py, 1.08), (px - 0.5, py, 1.0), (px - 0.6, py, 0.5)], 0.03, seg=8)
        # control box on a post
        cx, cy = -1.8, ty1 + 0.12
        m["steel_pipe"].cyl(0.03, 1.5, (cx, cy, 0.75), segments=10)
        m["prp_elec_gray"].box((0.36, 0.2, 0.46), (cx, cy - 0.04, 1.3))
        d["prp_elec_gray"].box((0.42, 0.26, 0.02), (cx, cy - 0.06, 1.54), roll=0.15)
        for k, mat in enumerate(("sign_green", "safety_red", "safety_yellow")):
            d[mat].cyl(0.02, 0.02, (cx - 0.1 + 0.1 * k, cy - 0.15, 1.38), axis="Y", segments=10)
        _warning_sticker(d, cx, 1.2, 0.12, cy - 0.141, symbol="bolt")
        _path(d["rubber"], [(cx, cy - 0.04, 1.07), (cx + 0.02, cy - 0.04, 0.4), (cx + 0.6, ty1 - 0.1, 0.02)], 0.012)
    return g


def distribution_board(b: SiteBuilder, pos, yaw, parent=None):
    """Temporary electrical distribution board (분전반) on angle legs: grey cabinet with rain hood, door
    with handle and warning stickers (front = -y), side sockets, cable glands with cables, earth rod."""
    g = b.group("distribution_board", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    m, d = _mb(b, g)
    G = "prp_elec_gray"
    W_, D_, Hc, zb = 0.6, 0.25, 0.8, 0.7
    with m, d:
        for x in (-0.25, 0.25):
            for y in (-0.09, 0.09):
                m["steel_dark"].box((0.04, 0.04, zb), (x, y, zb / 2))
            m["steel_dark"].box((0.08, 0.42, 0.01), (x, 0.0, 0.005))
        for y in (-0.09, 0.09):
            d["steel_dark"].box((0.5, 0.03, 0.03), (0.0, y, 0.25))
        m[G].box((W_, D_, Hc), (0.0, 0.0, zb + Hc / 2))
        d[G].box((W_ + 0.1, D_ + 0.14, 0.02), (0.0, -0.035, zb + Hc + 0.035), roll=0.12)
        yf = -D_ / 2
        d[G].box((W_ - 0.04, 0.015, Hc - 0.04), (0.0, yf - 0.0075, zb + Hc / 2))
        d["prp_black"].box((0.03, 0.03, 0.12), (0.22, yf - 0.03, zb + Hc / 2))
        d["paint_silver"].cyl(0.01, 0.02, (0.22, yf - 0.025, zb + Hc / 2 + 0.1), axis="Y", segments=8)
        for zz in (zb + 0.15, zb + Hc - 0.15):
            d["steel_dark"].cyl(0.01, 0.08, (-0.285, yf - 0.012, zz), segments=6)
        _warning_sticker(d, 0.0, zb + Hc - 0.2, 0.22, yf - 0.0152, symbol="bolt")
        d["safety_white"].box((0.3, 0.003, 0.14), (0.0, yf - 0.0165, zb + 0.24))
        d["safety_red"].box((0.3, 0.003, 0.035), (0.0, yf - 0.0175, zb + 0.29))
        _text_bars(d["prp_black"], -0.12, 0.12, zb + 0.22, 0.03, yf - 0.0175, 6)
        _text_bars(d["prp_black"], -0.12, 0.06, zb + 0.18, 0.02, yf - 0.0175, 5)
        for k, mat in enumerate(("safety_yellow", "prp_sign_blue")):
            d[mat].box((0.03, 0.09, 0.11), (W_ / 2 + 0.015, -0.03, zb + 0.25 + 0.16 * k))
            d["prp_black"].cyl(0.02, 0.01, (W_ / 2 + 0.035, -0.03, zb + 0.25 + 0.16 * k), axis="X", segments=10)
        for k, (x, mat) in enumerate(((-0.18, "rubber"), (-0.06, "safety_orange"), (0.06, "rubber"),
                                      (0.18, "prp_sign_blue"))):
            d["prp_black"].cyl(0.02, 0.04, (x, 0.02, zb - 0.02), segments=8)
            _path(d[mat], [(x, 0.02, zb - 0.04), (x * 1.1, 0.05, 0.3), (x * 1.3, 0.14, 0.02),
                           (x * 2.0 + 0.1 * (k - 1.5), 0.45, 0.012)], 0.011, seg=6)
        _path(d["sign_green"], [(0.25, 0.1, zb), (0.3, 0.15, 0.1), (0.35, 0.2, 0.14)], 0.005, seg=4)
        d["prp_brass"].cyl(0.008, 0.15, (0.35, 0.2, 0.075), segments=6)
    return g


def _extinguisher(d, x, y, z):
    """3.3 kg ABC powder extinguisher standing at (x, y, z)."""
    _rev(d["safety_red"], [(0.0, 0.0), (0.06, 0.0), (0.065, 0.012), (0.065, 0.40), (0.055, 0.44), (0.028, 0.46),
                           (0.0, 0.465)], pos=(x, y, z), seg=20)
    d["safety_white"].box((0.075, 0.004, 0.16), (x, y - 0.065, z + 0.22))
    d["prp_print_red"].box((0.075, 0.005, 0.03), (x, y - 0.066, z + 0.28))
    d["prp_brass"].cyl(0.018, 0.04, (x, y, z + 0.48), segments=10)
    d["prp_black"].box((0.06, 0.035, 0.03), (x, y, z + 0.505))
    d["prp_black"].box((0.11, 0.025, 0.012), (x + 0.03, y, z + 0.54), pitch=0.15)
    d["prp_black"].box((0.1, 0.025, 0.01), (x + 0.035, y, z + 0.505))
    d["safety_white"].cyl(0.016, 0.01, (x - 0.02, y - 0.025, z + 0.5), axis="Y", segments=10)
    d["safety_yellow"].cyl(0.004, 0.05, (x, y, z + 0.525), axis="Y", segments=4)
    _path(d["prp_black"], [(x + 0.03, y, z + 0.49), (x + 0.06, y, z + 0.44), (x + 0.072, y, z + 0.3),
                           (x + 0.07, y, z + 0.14)], 0.008, seg=6)
    d["prp_black"].cyl(0.012, 0.05, (x + 0.07, y, z + 0.115), segments=8)


def fire_extinguisher_stand(b: SiteBuilder, pos, yaw, parent=None):
    """Red steel extinguisher box (소화기함) with sign header and two extinguishers (open front = -y)."""
    g = b.group("fire_extinguisher_stand", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    m, d = _mb(b, g)
    R = "safety_red"
    W_, D_, H_ = 0.56, 0.3, 0.8
    with m, d:
        m[R].box((W_, 0.02, H_), (0.0, D_ / 2 - 0.01, H_ / 2))
        for s in (-1, 1):
            m[R].box((0.02, D_, H_), (s * (W_ / 2 - 0.01), 0.0, H_ / 2))
        m[R].box((W_, D_, 0.02), (0.0, 0.0, H_ - 0.01))
        m[R].box((W_, D_, 0.06), (0.0, 0.0, 0.03))
        d[R].box((W_, 0.02, 0.12), (0.0, -D_ / 2 + 0.01, 0.12))
        d[R].box((W_ + 0.04, D_ + 0.04, 0.02), (0.0, 0.0, H_ + 0.01))
        d[R].box((W_, 0.02, 0.2), (0.0, 0.02, H_ + 0.12))
        _text_bars(d["safety_white"], -0.2, 0.2, H_ + 0.12, 0.11, 0.009, 3, gap=0.4)
        d["safety_white"].box((0.3, 0.003, 0.05), (0.0, -D_ / 2 - 0.001, 0.12))
        for x in (-0.13, 0.13):
            _extinguisher(d, x, -0.01, 0.06)
    return g


def safety_sign_board(b: SiteBuilder, pos, yaw, parent=None, kind=0):
    """Free-standing Korean-style safety sign (front = -y). kind 0: 안전제일 green cross; 1: yellow warning
    triangle; 2: red prohibition ring with pictogram; 3: large site billboard (공사안내판) on H-beam posts."""
    g = b.group("safety_sign", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    m, d = _mb(b, g)
    kind = int(kind) % 4
    with m, d:
        if kind == 3:
            W_, H_, z0 = 3.0, 1.8, 0.9
            zc = z0 + H_ / 2
            for x in (-1.25, 1.25):
                m["steel_dark"].box((0.15, 0.15, z0 + H_ + 0.05), (x, 0.1, (z0 + H_ + 0.05) / 2))
                m["concrete"].box((0.5, 0.8, 0.25), (x, 0.3, 0.125))
                _tube(d["steel_dark"], (x, 0.15, z0 + H_ * 0.55), (x, 0.62, 0.25), 0.03)
            for zz in (z0 + 0.3, z0 + H_ - 0.3):
                d["steel_dark"].box((W_ - 0.2, 0.06, 0.08), (0.0, 0.05, zz))
            m["safety_white"].box((W_, 0.04, H_), (0.0, 0.0, zc))
            y = -0.021
            for zz in (z0 + 0.02, z0 + H_ - 0.02):
                d["prp_alu"].box((W_ + 0.04, 0.05, 0.04), (0.0, 0.0, zz))
            for xx in (-W_ / 2, W_ / 2):
                d["prp_alu"].box((0.04, 0.05, H_), (xx, 0.0, zc))
            d["prp_sign_blue"].box((W_ - 0.1, 0.004, 0.3), (0.0, y, z0 + H_ - 0.2))
            _text_bars(d["safety_white"], -1.2, 1.2, z0 + H_ - 0.2, 0.18, y - 0.003, 9)
            px, pz, pw, phh = -0.65, z0 + 0.8, 1.5, 1.0
            d["prp_sky"].box((pw, 0.004, phh), (px, y, pz))
            d["sign_green"].box((pw, 0.006, 0.14), (px, y - 0.001, pz - phh / 2 + 0.07))
            for bx, bw, bh, mat in ((-0.62, 0.36, 0.7, "safety_white"), (-1.05, 0.28, 0.45, "paint_silver"),
                                    (-0.22, 0.26, 0.5, "container")):
                d[mat].box((bw, 0.006, bh), (bx, y - 0.002, pz - phh / 2 + 0.14 + bh / 2))
                for i in range(int(bw / 0.07)):
                    for j in range(int(bh / 0.1)):
                        d["prp_sign_blue"].box((0.04, 0.003, 0.05), (bx - bw / 2 + 0.05 + 0.07 * i, y - 0.005,
                                                                     pz - phh / 2 + 0.2 + 0.1 * j))
            for tx in (-1.3, -0.88, 0.0):
                d["prp_leaf_a"].cyl(0.08, 0.004, (tx, y - 0.006, pz - phh / 2 + 0.22), axis="Y", segments=12)
            for k in range(7):
                d["paint_gray"].box((1.2, 0.004, 0.008), (0.75, y, z0 + 0.3 + 0.15 * k))
                _text_bars(d["prp_black"], 0.2, 0.45, z0 + 0.375 + 0.15 * k, 0.05, y - 0.002, 3)
                _text_bars(d["prp_black"], 0.55, 1.1 - 0.05 * (k % 3), z0 + 0.375 + 0.15 * k, 0.05, y - 0.002, 6)
            d["paint_gray"].box((0.006, 0.004, 0.9), (0.5, y, z0 + 0.75))
            d["prp_sign_blue"].box((W_ - 0.1, 0.004, 0.12), (0.0, y, z0 + 0.12))
            return g
        W_, H_, z0 = 0.9, 1.2, 0.55
        zc = z0 + H_ / 2
        for x in (-0.4, 0.4):
            m["steel_pipe"].cyl(0.025, z0 + H_ + 0.05, (x, 0.03, (z0 + H_ + 0.05) / 2), segments=10)
            m["steel_dark"].box((0.05, 0.6, 0.04), (x, 0.03, 0.02))
            for s in (-1, 1):
                d["rubber"].box((0.07, 0.08, 0.02), (x, 0.03 + s * 0.27, 0.01))
        for zz in (z0 + 0.15, z0 + H_ - 0.15):
            _tube(d["steel_pipe"], (-0.4, 0.03, zz), (0.4, 0.03, zz), 0.018)
        bg, border = (("safety_white", "sign_green"), ("prp_sticker_yellow", "prp_black"),
                      ("safety_white", "safety_red"))[kind]
        m[bg].box((W_, 0.02, H_), (0.0, 0.0, zc))
        y = -0.011
        bw = 0.04
        for zz in (z0 + bw / 2, z0 + H_ - bw / 2):
            d[border].box((W_, 0.003, bw), (0.0, y, zz))
        for xx in (-W_ / 2 + bw / 2, W_ / 2 - bw / 2):
            d[border].box((bw, 0.003, H_), (xx, y, zc))
        cz = z0 + H_ * 0.64
        if kind == 0:
            d["sign_green"].box((0.4, 0.004, 0.12), (0.0, y - 0.001, cz))
            d["sign_green"].box((0.12, 0.004, 0.4), (0.0, y - 0.001, cz))
            _text_bars(d["sign_green"], -0.34, 0.34, z0 + 0.27, 0.15, y - 0.001, 4, gap=0.2)
            _text_bars(d["prp_black"], -0.3, 0.3, z0 + 0.12, 0.035, y - 0.001, 8)
        elif kind == 1:
            _warning_sticker(d, 0.0, cz, 0.62, y, symbol="!")
            _text_bars(d["prp_black"], -0.33, 0.33, z0 + 0.22, 0.14, y - 0.001, 3, gap=0.25)
        else:
            d["prp_black"].cyl(0.045, 0.003, (0.0, y - 0.001, cz + 0.14), axis="Y", segments=16)
            d["prp_black"].box((0.07, 0.003, 0.16), (0.0, y - 0.001, cz + 0.01))
            for s in (-1, 1):
                d["prp_black"].box((0.03, 0.003, 0.15), (s * 0.03, y - 0.001, cz - 0.13), pitch=s * 0.2)
                d["prp_black"].box((0.025, 0.003, 0.13), (s * 0.06, y - 0.001, cz + 0.02), pitch=-s * 0.5)
            _sector_ring(d["safety_red"], 0.0, cz, 0.24, 0.3, y - 0.004, y - 0.001, n=28)
            d["safety_red"].box((0.5, 0.003, 0.06), (0.0, y - 0.004, cz), pitch=math.pi / 4)
            d["safety_red"].box((W_ - 0.12, 0.003, 0.2), (0.0, y - 0.001, z0 + 0.2))
            _text_bars(d["safety_white"], -0.3, 0.3, z0 + 0.2, 0.12, y - 0.003, 4, gap=0.25)
    return g


def _gas_cylinder(d, x, y, z, r, h, mat):
    _rev(d[mat], [(0.0, 0.0), (r * 0.9, 0.0), (r, 0.03), (r, h - 0.9 * r), (r * 0.8, h - 0.45 * r),
                  (r * 0.45, h - 0.12 * r), (0.035, h), (0.0, h)], pos=(x, y, z), seg=20)
    d["prp_brass"].cyl(0.02, 0.07, (x, y, z + h + 0.035), segments=8)
    d["prp_brass"].cyl(0.012, 0.05, (x + 0.03, y, z + h + 0.04), axis="X", segments=6)
    d["prp_black"].cyl(0.032, 0.01, (x, y, z + h + 0.075), segments=10)
    _band(d["safety_white"], lambda zz: r, z + h - 1.3 * r - 0.06, z + h - 1.3 * r, off=0.002, seg=20)


def gas_cylinder_cage(b: SiteBuilder, pos, yaw, parent=None):
    """Gas cylinder storage cage (가스 보관함): frame with mesh walls, sloped roof, two mesh doors (front = -y),
    oxygen / acetylene / LPG cylinders chained inside, warning sign."""
    g = b.group("gas_cage", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    m, d = _mb(b, g)
    F, Mh = "prp_elec_gray", "steel_pipe"
    Lx, Dy, Hz = 1.3, 0.7, 1.8
    hx, hy = Lx / 2, Dy / 2
    with m, d:
        m["steel_dark"].box((Lx, Dy, 0.06), (0.0, 0.0, 0.03))
        for sx in (-1, 1):
            for sy in (-1, 1):
                m[F].box((0.05, 0.05, Hz), (sx * (hx - 0.025), sy * (hy - 0.025), Hz / 2))
        m[F].box((Lx + 0.12, Dy + 0.14, 0.03), (0.0, 0.0, Hz + 0.05), roll=0.06)
        for zz in (0.1, 0.95, Hz - 0.02):
            for sy in (-1, 1):
                m[F].box((Lx, 0.04, 0.04), (0.0, sy * (hy - 0.025), zz))
            for sx in (-1, 1):
                m[F].box((0.04, Dy, 0.04), (sx * (hx - 0.025), 0.0, zz))
        # welded mesh: back + sides + doors
        for x in np.arange(-hx + 0.08, hx - 0.05, 0.08):
            for sy in (-1, 1):
                m[Mh].box((0.006, 0.006, Hz - 0.12), (x, sy * (hy - 0.02), Hz / 2))
        for y in np.arange(-hy + 0.08, hy - 0.05, 0.08):
            for sx in (-1, 1):
                m[Mh].box((0.006, 0.006, Hz - 0.12), (sx * (hx - 0.02), y, Hz / 2))
        for zz in np.arange(0.15, Hz - 0.05, 0.1):
            for sy in (-1, 1):
                m[Mh].box((Lx - 0.04, 0.006, 0.006), (0.0, sy * (hy - 0.02), zz))
            for sx in (-1, 1):
                m[Mh].box((0.006, Dy - 0.04, 0.006), (sx * (hx - 0.02), 0.0, zz))
        yd = -hy - 0.01
        for x in (-hx / 2, hx / 2):
            for xx in (x - hx / 2 + 0.03, x + hx / 2 - 0.03):
                d[F].box((0.03, 0.03, Hz - 0.15), (xx, yd, Hz / 2 + 0.02))
        d[F].box((0.04, 0.05, 0.12), (0.0, yd - 0.02, 1.0))
        d["prp_brass"].box((0.04, 0.02, 0.05), (0.0, yd - 0.05, 0.96))
        for x in (-0.18, 0.18):
            d["steel_dark"].cyl(0.01, 0.2, (x, yd - 0.02, 1.0), axis="X", segments=6)
        _warning_sticker(d, -0.32, 1.45, 0.24, yd - 0.004, symbol="!")
        d["safety_red"].box((0.3, 0.004, 0.14), (0.32, yd - 0.004, 1.45))
        _text_bars(d["safety_white"], 0.2, 0.44, 1.45, 0.08, yd - 0.007, 2, gap=0.4)
        for x, r, h, mat in ((-0.45, 0.115, 1.45, "prp_gas_green"), (-0.19, 0.115, 1.45, "prp_gas_green"),
                             (0.08, 0.15, 1.12, "prp_gas_yellow"), (0.39, 0.155, 0.95, "prp_gas_gray")):
            _gas_cylinder(d, x, 0.02, 0.06, r, h, mat)
        _path(d["steel_dark"], [(-hx + 0.05, -0.17, 1.0), (-0.2, -0.19, 0.95), (0.2, -0.19, 0.95),
                                (hx - 0.05, -0.17, 1.0)], 0.006, seg=4)
    return g


def rebar_bending_table(b: SiteBuilder, pos, yaw, parent=None):
    """Rebar processing bench (철근 가공대): steel table with stop pins, bender with turntable at +x,
    cutter at -x, cut bars, bent L-bars and stirrups. Footprint ~4.0 x 1.2 m."""
    g = b.group("rebar_bench", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    m, d = _mb(b, g)
    rng = random.Random(_seed(*pos[:2], 8))
    L_, W_, Ht = 3.6, 0.9, 0.82
    S, RB = "steel_dark", "rebar"
    with m, d:
        for x in (-1.7, -0.6, 0.6, 1.7):
            for y in (-0.4, 0.4):
                m[S].box((0.06, 0.06, Ht - 0.02), (x, y, (Ht - 0.02) / 2))
                d[S].box((0.12, 0.12, 0.01), (x, y, 0.005))
        for y in (-0.4, 0.4):
            d[S].box((L_ - 0.1, 0.04, 0.04), (0.0, y, 0.15))
            m[S].box((L_, 0.1, 0.08), (0.0, y, Ht - 0.06))
        m[S].box((L_, W_, 0.02), (0.0, 0.0, Ht - 0.01))
        for x in np.arange(-1.0, 0.9, 0.25):
            d["steel_pipe"].cyl(0.012, 0.05, (x, -0.38, Ht + 0.025), segments=8)
        # bender (+x)
        bx = 1.3
        m["prp_steel_green"].box((0.7, 0.62, 0.24), (bx, 0.0, Ht + 0.12))
        m["prp_steel_green"].box((0.5, 0.5, 0.42), (bx, 0.0, 0.36))
        d["steel_pipe"].cyl(0.2, 0.04, (bx, 0.0, Ht + 0.26), segments=24)
        d[S].cyl(0.045, 0.1, (bx, 0.0, Ht + 0.31), segments=12)
        d[S].cyl(0.035, 0.09, (bx + 0.14, 0.04, Ht + 0.31), segments=10)
        d[S].box((0.12, 0.1, 0.08), (bx - 0.25, -0.2, Ht + 0.28))
        for k, mat in enumerate(("sign_green", "safety_red")):
            d[mat].cyl(0.018, 0.02, (bx + 0.1 * k, -0.32, Ht + 0.15), axis="Y", segments=10)
        d["safety_yellow"].box((0.26, 0.2, 0.08), (bx + 0.1, -0.75, 0.04))
        _path(d["rubber"], [(bx + 0.1, -0.65, 0.05), (bx + 0.1, -0.3, 0.05), (bx + 0.1, -0.25, 0.3)], 0.01)
        # cutter (-x)
        cx = -1.4
        m["safety_orange"].box((0.45, 0.35, 0.3), (cx, 0.15, Ht + 0.15))
        d[S].box((0.14, 0.14, 0.16), (cx + 0.28, 0.15, Ht + 0.2))
        d["steel_pipe"].box((0.04, 0.02, 0.12), (cx + 0.28, 0.07, Ht + 0.2))
        _tube(d[S], (cx + 0.2, 0.15, Ht + 0.3), (cx + 0.5, 0.15, Ht + 0.55), 0.015)
        d["rubber"].cyl(0.02, 0.1, (cx + 0.53, 0.15, Ht + 0.58), segments=8)
        # bars, L-bars and stirrups on the table
        for k in range(7):
            y = -0.32 + 0.035 * k
            _tube(d[RB], (-1.12 + rng.uniform(0, 0.05), y, Ht + 0.011), (0.85 - rng.uniform(0, 0.2), y, Ht + 0.011),
                  0.011, seg=6)
        for k in range(3):
            y = 0.1 + 0.05 * k
            _path(d[RB], [(-0.9, y, Ht + 0.011), (0.3, y, Ht + 0.011), (0.3, y + 0.25, Ht + 0.011)], 0.011, seg=6)
        for k in range(10):
            ox, oy, z = 0.45 + rng.uniform(-0.03, 0.03), 0.12 + rng.uniform(-0.03, 0.03), Ht + 0.007 + 0.012 * k
            pts = [(ox, oy, z), (ox + 0.3, oy, z), (ox + 0.3, oy + 0.25, z), (ox, oy + 0.25, z), (ox, oy, z)]
            pts.append((ox + 0.08, oy + 0.06, z))
            _path(d[RB], pts, 0.006, seg=4)
    return g


def skip_bin(b: SiteBuilder, pos, yaw, parent=None, fill=True):
    """Construction waste skip (폐기물 컨테이너) on skids: flared steel body with rolled rim, stiffeners,
    lifting trunnions, rust and stencil; ``fill`` adds a debris heap with PP sacks (마대), chunks and planks."""
    g = b.group("skip_bin", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    m, d = _mb(b, g)
    rng = random.Random(_seed(*pos[:2], 9))
    S = "prp_skip_blue"
    z0, h, t = 0.12, 1.0, 0.03
    bot, top = (-0.9, 0.9, -0.62, 0.62), (-1.25, 1.25, -0.78, 0.78)
    zt = z0 + h
    with m, d:
        for y in (-0.45, 0.45):
            m["steel_dark"].box((1.9, 0.12, z0), (0.0, y, z0 / 2))
        _basin(m[S], bot, top, h, t, z0)
        _path(d[S], [(top[0], top[2], zt), (top[1], top[2], zt), (top[1], top[3], zt), (top[0], top[3], zt)],
              0.025, seg=8, closed=True)
        ay = math.atan2(top[3] - bot[3], h)
        ax_ = math.atan2(top[1] - bot[1], h)
        for s in (-1, 1):
            for x in (-0.45, 0.0, 0.45):
                d[S].beam((x, s * (bot[3] + 0.012), z0), (x * 1.3, s * (top[3] + 0.012), zt), 0.06, 0.03)
            for y in (-0.3, 0.3):
                d[S].beam((s * (bot[1] + 0.012), y, z0), (s * (top[1] + 0.012), y * 1.1, zt), 0.06, 0.03)
            for x in (-0.75, 0.75):
                d["steel_dark"].cyl(0.045, 0.09, (x, s * (bot[3] + (top[3] - bot[3]) * (h - 0.15) / h + 0.045),
                                                     zt - 0.15), axis="Y", segments=12)
            d["steel_dark"].box((0.08, 0.08, 0.1), (s * (bot[1] + 0.04), 0.0, z0 + 0.05))
            for _ in range(3):
                tt = rng.uniform(0.15, 0.85)
                d["prp_rust"].box((rng.uniform(0.1, 0.35), 0.004, rng.uniform(0.05, 0.25)),
                                  (rng.uniform(-0.9, 0.9), s * (bot[3] + (top[3] - bot[3]) * tt + 0.003),
                                   z0 + h * tt), roll=-s * ay)
        tt = 0.55
        d["safety_white"].box((0.6, 0.004, 0.16), (0.0, -(bot[3] + (top[3] - bot[3]) * tt + 0.004), z0 + h * tt),
                              roll=ay)
        d["safety_white"].box((0.004, 0.4, 0.12), (bot[1] + (top[1] - bot[1]) * tt + 0.004, 0.0, z0 + h * tt),
                              pitch=ax_)
        if fill:
            zf = z0 + 0.62
            hf = _mound(d["dirt"], 1.0, 0.42, pos=(0.0, 0.0, zf), seed=rng.randrange(1000), sx=0.98, sy=0.6,
                        rough=0.3)
            d["dirt"].box((2.0, 1.25, 0.04), (0.0, 0.0, zf - 0.04))
            for k in range(5):
                x, y = rng.uniform(-0.75, 0.75), rng.uniform(-0.35, 0.35)
                mat = "jumbo_bag" if k % 2 == 0 else "prp_sack_green"
                yw = rng.uniform(0, math.pi)
                zz = zf + hf(x, y) + 0.08
                _superquad(d[mat], (0.55, 0.36, 0.2), (x, y, zz), e1=0.5, e2=0.4, yaw=yw, nu=12, nv=6)
                d["prp_belt"].cyl(0.03, 0.08, (x + 0.3 * math.cos(yw), y + 0.3 * math.sin(yw), zz),
                                  axis="X", yaw=yw, segments=6)
            for _ in range(10):
                x, y = rng.uniform(-0.9, 0.9), rng.uniform(-0.45, 0.45)
                s = rng.uniform(0.1, 0.3)
                _chunk(d[rng.choice(["concrete_old", "concrete", "brick", "block"])], (s, s * 0.7, s * 0.5),
                       (x, y, zf + hf(x, y) + 0.03), rng, yaw=rng.uniform(0, 3), pitch=rng.uniform(-0.4, 0.4))
            for _ in range(4):
                x, y = rng.uniform(-0.6, 0.6), rng.uniform(-0.3, 0.3)
                d["timber" if rng.random() < 0.5 else "plywood"].box(
                    (rng.uniform(0.6, 1.2), rng.uniform(0.05, 0.1), 0.025), (x, y, zf + hf(x, y) + 0.12),
                    yaw=rng.uniform(0, math.pi), pitch=rng.uniform(-0.5, 0.5))
            _tube(d["steel_pipe"], (-0.5, 0.2, zf + 0.3), (0.3, -0.1, zf + 0.6), 0.03, seg=8)
    return g


def generator(b: SiteBuilder, pos, yaw, parent=None):
    """Mobile soundproof diesel generator on a 2-wheel trailer: canopy with side doors, louvres, exhaust,
    lifting eye, control window with E-stop, output terminals with cables, drawbar and jockey wheel (+x)."""
    g = b.group("generator", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    m, d = _mb(b, g)
    Y, S = "prp_gen_body", "steel_dark"
    L_, W_, H_, zc = 2.2, 0.95, 1.2, 0.5
    hx, hy = L_ / 2, W_ / 2
    with m, d:
        m[S].box((L_ + 0.1, 0.9, 0.12), (0.0, 0.0, zc - 0.06))
        for s in (-1, 1):
            m["tyre"].cyl(0.28, 0.18, (-0.1, s * 0.62, 0.28), axis="Y", segments=20)
            d["paint_silver"].cyl(0.17, 0.186, (-0.1, s * 0.62, 0.28), axis="Y", segments=16)
            d[S].cyl(0.06, 0.2, (-0.1, s * 0.62, 0.28), axis="Y", segments=8)
            for k in range(5):
                a = TAU * k / 5
                d[S].cyl(0.012, 0.192, (-0.1 + 0.1 * math.cos(a), s * 0.62, 0.28 + 0.1 * math.sin(a)), axis="Y",
                         segments=6)
            d[S].box((0.8, 0.24, 0.02), (-0.1, s * 0.62, 0.6))
            for x in (-0.48, 0.28):
                d[S].box((0.02, 0.24, 0.12), (x, s * 0.62, 0.54))
            d[S].box((0.06, 0.06, 0.3), (-hx + 0.1, s * 0.38, 0.29))
            d[S].box((0.12, 0.12, 0.01), (-hx + 0.1, s * 0.38, 0.005))
            m[S].beam((hx, s * 0.35, zc - 0.1), (hx + 0.72, 0.0, zc - 0.12), 0.08, 0.08)
            d["taillight"].box((0.02, 0.12, 0.06), (-hx - 0.06, s * 0.38, zc - 0.06))
        d[S].box((0.4, 1.1, 0.06), (-0.1, 0.0, 0.28))
        d[S].cyl(0.04, 0.05, (hx + 0.76, 0.0, zc - 0.12), segments=12)
        d[S].cyl(0.03, 0.38, (hx + 0.45, 0.0, 0.28), segments=8)
        d["rubber"].cyl(0.08, 0.06, (hx + 0.45, 0.0, 0.08), axis="Y", segments=12)
        # canopy
        m[Y].box((L_, W_, H_), (0.0, 0.0, zc + H_ / 2))
        d[S].box((L_ + 0.02, W_ + 0.02, 0.08), (0.0, 0.0, zc + 0.04))
        d[Y].box((L_ + 0.03, W_ + 0.03, 0.04), (0.0, 0.0, zc + H_ - 0.02))
        for s in (-1, 1):
            for x in (-0.5, 0.45):
                d[Y].box((0.85, 0.012, 0.9), (x, s * (hy + 0.006), zc + 0.55))
                d["prp_black"].box((0.12, 0.025, 0.03), (x + 0.32, s * (hy + 0.02), zc + 0.6))
                d[S].box((0.02, 0.016, 0.85), (x - 0.43, s * (hy + 0.008), zc + 0.55))
                for i in range(6):
                    d["prp_fan_dark"].box((0.5, 0.004, 0.02), (x, s * (hy + 0.013), zc + 0.2 + 0.035 * i))
            d["prp_sign_blue"].box((L_, 0.004, 0.06), (0.0, s * (hy + 0.002), zc + H_ - 0.12))
            d["safety_white"].box((0.6, 0.004, 0.13), (-0.3, s * (hy + 0.013), zc + 0.88))
        for i in range(9):
            d["prp_fan_dark"].box((0.012, 0.75, 0.025), (-hx - 0.006, 0.0, zc + 0.25 + 0.085 * i))
            if i < 5:
                d["prp_fan_dark"].box((0.012, 0.75, 0.025), (hx + 0.006, 0.0, zc + 0.7 + 0.085 * i))
        d["glass"].box((0.4, 0.008, 0.3), (0.7, -hy - 0.014, zc + 0.85))
        for k in range(3):
            d["safety_white"].cyl(0.03, 0.004, (0.58 + 0.12 * k, -hy - 0.01, zc + 0.88), axis="Y", segments=12)
        d["prp_black"].box((0.14, 0.006, 0.14), (0.7, -hy - 0.014, zc + 0.48))
        d["safety_red"].cyl(0.035, 0.03, (0.7, -hy - 0.03, zc + 0.48), axis="Y", segments=12)
        _rev(d["steel_pipe"], [(0.05, zc + H_), (0.05, zc + H_ + 0.3), (0.0, zc + H_ + 0.3)], pos=(-0.7, 0.2, 0.0),
             seg=12)
        d[S].box((0.14, 0.12, 0.012), (-0.7, 0.2, zc + H_ + 0.33), pitch=0.3)
        d[S].box((0.3, 0.12, 0.06), (0.0, 0.0, zc + H_ + 0.03))
        _path(d[S], [(-0.08, 0.0, zc + H_ + 0.06), (-0.06, 0.0, zc + H_ + 0.16), (0.06, 0.0, zc + H_ + 0.16),
                     (0.08, 0.0, zc + H_ + 0.06)], 0.015, seg=6)
        d["prp_black"].cyl(0.04, 0.03, (0.9, hy + 0.01, zc + 1.0), axis="Y", segments=10)
        d["prp_black"].box((0.3, 0.08, 0.18), (-0.75, hy + 0.04, zc + 0.15))
        for k, mat in enumerate(("rubber", "safety_orange")):
            _path(d[mat], [(-0.85 + 0.12 * k, hy + 0.08, zc + 0.1), (-0.9 + 0.12 * k, hy + 0.2, 0.15),
                           (-1.2 + 0.2 * k, hy + 0.6, 0.015)], 0.014, seg=6)
    return g


def concrete_bucket(b: SiteBuilder, pos, parent=None):
    """Crane concrete bucket (콘크리트 버킷, ~0.7 m^3): conical hopper with rolled rim and concrete residue,
    leg frame with band, bottom gate with lever, lifting bail."""
    g = b.group("concrete_bucket", pos=pos, parent=parent, on_ground=True)
    m, d = _mb(b, g)
    B, S = "prp_bucket", "steel_dark"
    with m, d:
        _rev(m[B], [(0.14, 0.42), (0.6, 0.98), (0.6, 1.48)], seg=28)
        _rev(d[B], [(0.6, 1.48), (0.625, 1.49), (0.625, 1.53), (0.6, 1.535), (0.575, 1.535)], seg=28)
        _rev(d[B], [(0.0, 0.45), (0.12, 0.45), (0.575, 1.0), (0.575, 1.535)], seg=28, inward=True)

        def ri(z):
            return 0.12 + 0.455 * (z - 0.45) / 0.55

        _rev(d["concrete_old"], [(0.0, 0.455), (0.11, 0.455), (ri(0.72) - 0.008, 0.72)], seg=28, inward=True)
        rng = random.Random(_seed(*pos[:2], 10))
        for k in range(10):
            a = rng.uniform(0, TAU)
            d["concrete_old"].box((rng.uniform(0.05, 0.14), 0.05, rng.uniform(0.02, 0.1)),
                                  (0.6 * math.cos(a), 0.6 * math.sin(a), 1.5 - rng.uniform(0.0, 0.25)), yaw=a + math.pi / 2)
        m[S].box((0.34, 0.34, 0.08), (0.0, 0.0, 0.38))
        d[S].box((0.4, 0.3, 0.02), (0.04, 0.0, 0.33))
        _path(d[S], [(0.18, 0.0, 0.36), (0.45, 0.0, 0.62), (0.68, 0.0, 1.2)], 0.02, seg=8)
        d["rubber"].cyl(0.025, 0.12, (0.69, 0.0, 1.26), segments=8)
        for k in range(4):
            a = math.pi / 4 + k * math.pi / 2
            u = (math.cos(a), math.sin(a))
            m[S].box((0.07, 0.07, 1.0), (0.635 * u[0], 0.635 * u[1], 0.5), yaw=a)
            d[S].box((0.14, 0.14, 0.012), (0.635 * u[0], 0.635 * u[1], 0.006), yaw=a)
            _tube(d[S], (0.62 * u[0], 0.62 * u[1], 0.4), (0.3 * u[0], 0.3 * u[1], 0.63), 0.02, seg=6)
        _rev(d[S], [(0.6, 0.94), (0.67, 0.94), (0.67, 1.02), (0.6, 1.02)], seg=28)
        for s in (-1, 1):
            d[S].box((0.1, 0.04, 0.2), (0.0, s * 0.64, 1.4))
        pts = [(0.0, 0.66 * math.cos(t), 1.42 + 0.8 * math.sin(t)) for t in np.linspace(0, math.pi, 13)]
        _path(d["safety_yellow"], pts, 0.025, seg=8)
        _path(d[S], [(0.0, -0.06, 2.22), (0.0, -0.06, 2.34), (0.0, 0.06, 2.34), (0.0, 0.06, 2.22)], 0.015, seg=6)
    return g


def rebar_cage_stack(b: SiteBuilder, pos, yaw, parent=None):
    """Prefabricated column rebar cages (400 x 400 x 3000, 8 bars, hoops @150 with 135° hooks) stacked
    3 + 2 on timber sleepers. Footprint ~3.0 x 1.6 m."""
    g = b.group("rebar_cages", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    m, d = _mb(b, g)
    L, s = 3.0, 0.4
    with m, d:
        for x in (-1.0, 0.0, 1.0):
            m["timber"].box((0.09, 1.6, 0.09), (x, 0.0, 0.045))
        for x in (-1.0, 1.0):
            m["timber"].box((0.09, 1.3, 0.06), (x, 0.0, 0.09 + s + 0.03))
        cages = [(y, 0.09) for y in (-0.52, 0.0, 0.52)] + [(y, 0.09 + s + 0.06) for y in (-0.26, 0.26)]
        for cy, zb in cages:
            half, hs = s / 2 - 0.012, s / 2 - 0.004
            zc = zb + s / 2
            for yy in (-half, 0.0, half):
                for zz in (-half, 0.0, half):
                    if yy == 0.0 and zz == 0.0:
                        continue
                    m["rebar"].cyl(0.011, L, (0.0, cy + yy, zc + zz), axis="X", segments=6)
            for k in range(20):
                x = -L / 2 + 0.08 + k * 0.15
                c = [(x, cy - hs, zc - hs), (x, cy + hs, zc - hs), (x, cy + hs, zc + hs), (x, cy - hs, zc + hs)]
                _path(d["rebar"], c, 0.006, seg=4, closed=True)
                _path(d["rebar"], [c[3], (x, cy - hs + 0.07, zc + hs - 0.07)], 0.006, seg=4)
                _path(d["rebar"], [c[3], (x, cy - hs + 0.07, zc + hs - 0.05)], 0.006, seg=4)
        d["safety_white"].box((0.05, 0.004, 0.07), (L / 2 - 0.3, -0.52 - s / 2 - 0.01, 0.09 + s / 2))
    return g


# ---------------------------------------------------------------------------
# Preview layout (scripts/preview_assets.py)
# ---------------------------------------------------------------------------


def preview(b: SiteBuilder, parent: str):
    """All props on flat ground in rows (fronts facing -y, toward the cameras). Row y:
    0 equipment, 7 signs/fabrication, 14 stacked materials, 21 traffic/heaps/trees, 28 street furniture.
    Each row has a grey label strip with one marker tile per item."""
    P = math.pi
    lab = b.group("labels", parent=parent)
    rows = {}

    def put(row_y, x, fn, *args, **kw):
        rows.setdefault(row_y, []).append(x)
        return fn(b, *args, parent=parent, **kw)

    # row 0: equipment
    y = 0.0
    put(y, -12.0, site_office, (-12.0, y, 0.0), P)
    put(y, -7.6, portable_toilet, (-7.6, y, 0.0), -P / 2)
    put(y, -5.7, water_tank, (-5.7, y, 0.0))
    put(y, -4.2, distribution_board, (-4.2, y, 0.0), 0.0)
    put(y, -3.1, fire_extinguisher_stand, (-3.1, y, 0.0), 0.0)
    put(y, -1.7, gas_cylinder_cage, (-1.7, y, 0.0), 0.0)
    put(y, 1.0, generator, (1.0, y, 0.0), P)
    put(y, 6.5, wheel_wash, (6.5, y - 0.6, 0.0), 0.0)
    put(y, 11.8, skip_bin, (11.8, y, 0.0), 0.0)
    # row 1: signs & fabrication
    y = 7.0
    put(y, -12.0, notice_board, (-12.0, y, 0.0), 0.0)
    for k, x in enumerate((-9.6, -8.4, -7.2)):
        put(y, x, safety_sign_board, (x, y, 0.0), 0.0, kind=k)
    put(y, -4.2, safety_sign_board, (-4.2, y, 0.0), 0.0, kind=3)
    put(y, 0.6, rebar_bending_table, (0.6, y, 0.0), 0.0)
    put(y, 4.4, concrete_bucket, (4.4, y, 0.0))
    put(y, 8.0, rebar_cage_stack, (8.0, y, 0.0), 0.0)
    put(y, 11.8, skip_bin, (11.8, y, 0.0), 0.0, fill=False)
    # row 2: stacked materials
    y = 14.0
    put(y, -12.5, pallet, (-12.5, y, 0.0))
    put(y, -11.2, brick_pallet, (-11.2, y, 0.0))
    put(y, -9.9, block_pallet, (-9.9, y, 0.0))
    put(y, -8.6, cement_pallet, (-8.6, y, 0.0))
    for k, (x, fill) in enumerate(((-7.3, "sand"), (-6.2, "gravel"), (-5.1, "concrete_old"))):
        put(y, x, jumbo_bag, (x, y, 0.0), 0.15 * k, fill=fill)
    put(y, -3.6, euroform_stack, (-3.6, y, 0.0), 0.0, panels=10)
    put(y, -1.0, plywood_stack, (-1.0, y, 0.0), 0.0)
    put(y, 2.6, timber_stack, (2.6, y, 0.0), 0.0)
    put(y, 6.4, pipe_bundle, (6.4, y - 0.4, 0.0), 0.0, length=3.0, rows=3, radius=0.024)
    put(y, 6.4, pipe_bundle, (6.4, y + 0.6, 0.0), 0.0, length=4.2, rows=3, radius=0.016, material="rebar",
        name="rebar_bundle")
    put(y, 10.2, pipe_bundle, (10.2, y - 0.4, 0.0), 0.0, length=3.0, rows=2, radius=0.05, material="steel_dark",
        name="steel_pipe_bundle")
    put(y, 10.2, shoring_props_bundle, (10.2, y + 0.7, 0.0), 0.0)
    # row 3: traffic, heaps, trees
    y = 21.0
    for k, x in enumerate((-12.6, -12.0, -11.4)):
        put(y, x, traffic_cone, (x, y, 0.0), dynamic=(k == 1))
    for k, x in enumerate((-10.5, -9.7)):
        put(y, x, drum, (x, y, 0.0), dynamic=(k == 1))
    for k, x in enumerate((-8.4, -7.15)):
        put(y, x, water_barrier, (x, y, 0.0), 0.0, color="safety_red" if k == 0 else "safety_white")
    put(y, -5.5, wheelbarrow, (-5.5, y, 0.0), 0.0)
    put(y, -2.8, sand_pile, (-2.8, y + 0.5, 0.0), radius=1.3, height=0.85)
    put(y, 1.2, rubble_heap, (1.2, y + 0.5, 0.0), radius=1.8, count=45, seed=1)
    put(y, 5.4, tree, (5.4, y, 0.0), height=5.0, crown=1.3, stakes=True)
    put(y, 8.8, tree, (8.8, y, 0.0), height=4.5, crown=1.4)
    put(y, 12.0, sand_pile, (12.0, y + 0.5, 0.0), radius=1.0, height=0.6, material="gravel", seed=3)
    # row 4: street furniture
    y = 28.0
    pa = put(y, -8.0, utility_pole, (-8.0, y, 0.0), 0.0, transformer=True)
    pb = put(y, 2.0, utility_pole, (2.0, y, 0.0), 0.0)
    wires = b.group("Wires", parent=parent)
    for p0, p1 in zip(pa, pb):
        wire(b, p0, p1, parent=wires)
    for p in pb:
        wire(b, p, (12.0, p[1], p[2] - 0.2), parent=wires, segments=3)
    put(y, 5.0, fire_hydrant, (5.0, y, 0.0))
    for x in (6.5, 7.3):
        put(y, x, bollard, (x, y, 0.0))

    with b.batches(lab, "label", collide=False) as m:
        for ry, xs in rows.items():
            m["paint_gray"].box((27.0, 0.25, 0.004), (0.0, ry - 3.0, 0.002))
            for i, x in enumerate(sorted(set(xs))):
                m["safety_white" if i % 2 else "safety_yellow"].box((0.3, 0.3, 0.006), (x, ry - 3.0, 0.003))

    return [
        ((0.0, -16.0, 17.0), (0.0, 12.0, 0.0)),  # overview
        ((-9.0, -6.5, 3.2), (-8.0, 0.5, 1.0)),  # site office, toilet, tank
        ((-2.6, -3.6, 1.8), (-2.6, 0.5, 0.8)),  # distribution board, extinguishers, gas cage
        ((5.0, -7.5, 4.0), (5.5, 0.5, 0.6)),  # generator, wheel wash, skip
        ((-6.0, 2.5, 2.2), (-6.5, 7.5, 1.2)),  # signs & billboard
        ((5.0, 2.0, 3.2), (5.0, 7.5, 0.6)),  # rebar bench, bucket, cages
        ((-8.0, 9.6, 2.4), (-8.0, 14.3, 0.4)),  # pallets, bags
        ((5.0, 9.2, 2.6), (5.0, 14.3, 0.3)),  # euroform, plywood, timber, pipes
    ]
