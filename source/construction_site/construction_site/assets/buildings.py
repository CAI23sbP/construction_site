"""Neighbourhood buildings of a Korean old residential area being redeveloped (재개발 구역).

    old_house(b, pos, yaw, width, depth, floors=2, style=0, parent=None, seed=None)
        red-brick 다가구/단독주택 on its lot: flat roof with parapet + green urethane waterproofing, rooftop
        water tank / styrofoam planters / clothes line / antenna (style 1: rooftop shed), windows with
        security bars and concrete eyebrow canopies, exterior stair to 2F, steel double gate in a brick
        front wall, gas pipe + meter, downpipes, AC outdoor units.
    shop_building(b, pos, yaw, width, depth, floors=3, style=0, parent=None, seed=None)
        상가주택: ground-floor shops with roll-up shutters (closed / half / open storefront), plain coloured
        signboards (no text), awning, stair entrance with mailboxes, tiled/brick/painted upper floors,
        projecting sign, AC units, rooftop stair penthouse + water tank.
    demolished_house(b, pos, yaw, width, depth, seed=0, parent=None)
        half-demolished house: jagged brick walls with wallpaper/tiles on the inside, broken 2F slab with
        exposed rebar, a collapsed slab, column stubs with bent starter bars, rubble mounds, debris.

Every building lives in its own group with a local frame (front = -y), its footprint is exactly
``width x depth`` centred on ``pos`` and the ground is z = 0 (``b.group(..., on_ground=True)``).
Exterior walls/slabs collide, small details are visual only.

The module also holds the small facade toolkit shared with ``villa.py`` (:class:`Face`, :func:`window`, ...).
"""

from __future__ import annotations

import math

import numpy as np

from .builder import SiteBuilder

BRICK = (0.20, 0.067)  # 190 x 57 mm Korean standard brick + 10 mm joints
JOINT = 0.010
UP = np.array([0.0, 0.0, 1.0])
FLOOR = 2.8  # storey height of the old houses


# ---------------------------------------------------------------------------
# Facade toolkit
# ---------------------------------------------------------------------------


def ops(specs, z0=0.0):
    """``b.wall``-style openings (centre, width, sill, head) -> absolute (a0, a1, z_bottom, z_top)."""
    return [(c - w / 2, c + w / 2, z0 + s, z0 + h) for c, w, s, h in specs]


def mirror_ops(openings, length):
    return [(length - a1, length - a0, zb, zt) for a0, a1, zb, zt in openings]


def _subtract(intervals, c0, c1):
    out = []
    for i0, i1 in intervals:
        if c1 <= i0 or c0 >= i1:
            out.append((i0, i1))
            continue
        if c0 > i0:
            out.append((i0, c0))
        if c1 < i1:
            out.append((c1, i1))
    return out


class Face:
    """A vertical wall plane in a group's local frame.

    Coordinates: ``a`` along ``u`` from ``origin``, ``d`` outwards along the normal n = (u_y, -u_x) (walk the
    outline counter-clockwise and the outside is on the right), ``z`` up. The exterior wall surface is d = 0.
    """

    def __init__(self, origin, u, length):
        self.o = np.array([origin[0], origin[1], 0.0], dtype=float)
        self.u = np.array([u[0], u[1], 0.0], dtype=float)
        self.n = np.array([u[1], -u[0], 0.0])
        self.L = float(length)
        self.yaw = math.atan2(u[1], u[0])

    def p(self, a, d=0.0, z=0.0):
        q = self.o + self.u * a + self.n * d
        return (float(q[0]), float(q[1]), float(z))

    def inner(self, t):
        """Face of the wall's inner surface (wall thickness ``t``), looking the other way (a' = L - a)."""
        o = self.o + self.u * self.L - self.n * t
        return Face((o[0], o[1]), (-self.u[0], -self.u[1]), self.L)

    def box(self, mb, a0, a1, z0, z1, d0, d1):
        if a1 - a0 < 1e-4 or z1 - z0 < 1e-4 or abs(d1 - d0) < 1e-4:
            return
        mb.box((a1 - a0, abs(d1 - d0), z1 - z0), self.p((a0 + a1) / 2, (d0 + d1) / 2, (z0 + z1) / 2),
               yaw=self.yaw)

    def seg(self, mb, a0, d0, z0, a1, d1, z1, r, segments=6):
        mb.segment(self.p(a0, d0, z0), self.p(a1, d1, z1), r, segments=segments)

    def beam(self, mb, a0, d0, z0, a1, d1, z1, w, t):
        mb.beam(self.p(a0, d0, z0), self.p(a1, d1, z1), w, t)

    def quads(self, mb, rects, d):
        """Single-sided quads (a0, a1, z0, z1) facing outwards at depth ``d`` (cheap surface detail)."""
        r = np.asarray(rects, dtype=float).reshape(-1, 4)
        if len(r) == 0:
            return
        base = self.o + self.n * d
        a0, a1, z0, z1 = r.T

        def P(a, z):
            return base + a[:, None] * self.u + z[:, None] * UP

        v = np.stack([P(a0, z0), P(a1, z0), P(a1, z1), P(a0, z1)], 1).reshape(-1, 3)
        n = len(r)
        faces = (np.arange(n)[:, None] * 4 + np.arange(4)[None]).tolist()
        nrm = np.tile(self.n, (4, 1))
        mb._add(v, faces, [nrm] * n, np.eye(3), np.zeros(3))

    def solid(self, openings, z0, z1, a0=0.0, a1=None):
        """Rectangles of the wall area [a0, a1] x [z0, z1] that are not openings."""
        a1 = self.L if a1 is None else a1
        out, cur = [], a0
        hits = sorted(o for o in openings if o[3] > z0 and o[2] < z1 and o[1] > a0 and o[0] < a1)
        for oa0, oa1, zb, zt in hits:
            oa0, oa1 = max(oa0, a0, cur), min(oa1, a1)
            if oa1 <= oa0:
                continue
            out.append((cur, oa0, z0, z1))
            out.append((oa0, oa1, z0, max(z0, zb)))
            out.append((oa0, oa1, min(z1, zt), z1))
            cur = oa1
        out.append((cur, a1, z0, z1))
        return [r for r in out if r[1] - r[0] > 1e-3 and r[3] - r[2] > 1e-3]

    def wall(self, mb, openings, z0, z1, d0=0.0, d1=-0.2, a0=0.0, a1=None):
        for r in self.solid(openings, z0, z1, a0, a1):
            self.box(mb, r[0], r[1], r[2], r[3], d0, d1)

    def clad(self, tones, mortar, openings, z0, z1, a0=0.0, a1=None, d=0.0, unit=BRICK, joint=JOINT, bond=0.5,
             rng=None, proud=0.008, course0=None):
        """Masonry/tile cladding: a mortar backing plus one quad per unit (bricks, tiles, blocks).

        ``tones``: [(MeshBatch, weight), ...] picked at random per unit. ``bond``: course offset as a fraction
        of the unit length (0.5 = running bond, 0 = stack bond). ``course0``: z of the course grid origin.
        """
        a1 = self.L if a1 is None else a1
        if z1 - z0 < 1e-3 or a1 - a0 < 1e-3:
            return
        rng = rng if rng is not None else np.random.default_rng(0)
        if mortar is not None:
            self.quads(mortar, self.solid(openings, z0, z1, a0, a1), d + 0.002)
        ul, uh = unit
        zbase = z0 if course0 is None else course0
        j = int(math.floor((z0 - zbase) / uh + 1e-6))
        rects = []
        while zbase + j * uh < z1 - 1e-6:
            zc0, zc1 = max(zbase + j * uh, z0), min(zbase + (j + 1) * uh - joint, z1)
            if zc1 - zc0 > 0.006:
                zs = {zc0, zc1}
                for o in openings:
                    for zz in (o[2], o[3]):
                        if zc0 < zz < zc1:
                            zs.add(zz)
                zs = sorted(zs)
                off = (j % 2) * bond * ul
                for s0, s1 in zip(zs[:-1], zs[1:]):
                    free = [(a0, a1)]
                    for o in openings:
                        if o[2] < s1 - 1e-6 and o[3] > s0 + 1e-6:
                            free = _subtract(free, o[0], o[1])
                    for i0, i1 in free:
                        k0, k1 = math.floor((i0 - off) / ul), math.ceil((i1 - off) / ul)
                        s = off + ul * np.arange(k0, k1)
                        lo, hi = np.maximum(s, i0), np.minimum(s + ul - joint, i1)
                        keep = hi - lo > 0.012
                        if keep.any():
                            n = int(keep.sum())
                            rects.append(np.stack([lo[keep], hi[keep], np.full(n, s0), np.full(n, s1)], 1))
            j += 1
        if not rects:
            return
        rects = np.concatenate(rects)
        if len(tones) == 1:
            self.quads(tones[0][0], rects, d + proud)
            return
        w = np.array([t[1] for t in tones], dtype=float)
        idx = rng.choice(len(tones), size=len(rects), p=w / w.sum())
        for i, (mb, _) in enumerate(tones):
            self.quads(mb, rects[idx == i], d + proud)


def box_faces(x0, x1, y0, y1):
    """The four exterior faces of an axis-aligned box outline: [south(front), east, north(back), west]."""
    return [Face((x0, y0), (1, 0), x1 - x0), Face((x1, y0), (0, 1), y1 - y0),
            Face((x1, y1), (-1, 0), x1 - x0), Face((x0, y1), (0, -1), y1 - y0)]


def chamfered_rect(cx, cy, sx, sy, c):
    hx, hy = sx / 2, sy / 2
    return [(cx - hx + c, cy - hy), (cx + hx - c, cy - hy), (cx + hx, cy - hy + c), (cx + hx, cy + hy - c),
            (cx + hx - c, cy + hy), (cx - hx + c, cy + hy), (cx - hx, cy + hy - c), (cx - hx, cy - hy + c)]


def prism(mb, poly, z0, z1):
    """Vertical prism over a convex counter-clockwise polygon."""
    P = np.asarray(poly, dtype=float)
    n = len(P)
    v = np.concatenate([np.c_[P, np.full(n, z0)], np.c_[P, np.full(n, z1)]])
    faces = [list(range(n - 1, -1, -1)), list(range(n, 2 * n))]
    faces += [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    mb.mesh(v, faces)


def _row(lo, hi, w, nmax, gap=0.6):
    span = hi - lo
    n = min(nmax, int((span + gap) // (w + gap)))
    if n < 1:
        return []
    pitch = span / n
    return [lo + pitch * (i + 0.5) for i in range(n)]


def window(face, v, op, frame="bld_pvc_white", glass="glass", sill="bld_granite", recess=0.08, bars=None,
           canopy=None, curtain=None, kind="slide", curtain_frac=1.0):
    """Window in opening ``op`` = (a0, a1, zb, zt) of ``face``; ``v`` is a (visual) Batches.

    kind: "slide" (Korean double sliding sashes), "fixed" (single pane), "frame" (frame only, no sashes).
    bars: material of the security bars (방범창) in front of the opening. canopy: material of a concrete
    eyebrow hood (차양) above it. curtain: material of a curtain/film behind the glass.
    """
    a0, a1, zb, zt = op
    w, h = a1 - a0, zt - zb
    F = v[frame]
    fw, fd = 0.05, 0.07
    dA, dB = -recess, -recess - fd
    face.box(F, a0, a1, zb, zb + fw, dA, dB)
    face.box(F, a0, a1, zt - fw, zt, dA, dB)
    face.box(F, a0, a0 + fw, zb + fw, zt - fw, dA, dB)
    face.box(F, a1 - fw, a1, zb + fw, zt - fw, dA, dB)
    zi0, zi1 = zb + fw, zt - fw
    top = zi1
    if kind != "frame" and h > 1.95:
        zt_ = zi1 - 0.5
        face.box(F, a0 + fw, a1 - fw, zt_ - 0.04, zt_, dA, dB)
        if glass:
            face.box(v[glass], a0 + fw, a1 - fw, zt_, zi1, dA - 0.032, dA - 0.038)
        top = zt_ - 0.04
    if kind == "slide" and w > 0.75:
        mid, sw = (a0 + a1) / 2, 0.04
        for s0, s1, dd in ((a0 + fw, mid + 0.02, dA - 0.004), (mid - 0.02, a1 - fw, dA - 0.036)):
            face.box(F, s0, s1, zi0, zi0 + sw, dd, dd - 0.03)
            face.box(F, s0, s1, top - sw, top, dd, dd - 0.03)
            face.box(F, s0, s0 + sw, zi0 + sw, top - sw, dd, dd - 0.03)
            face.box(F, s1 - sw, s1, zi0 + sw, top - sw, dd, dd - 0.03)
            if glass:
                face.box(v[glass], s0 + sw, s1 - sw, zi0 + sw, top - sw, dd - 0.012, dd - 0.018)
    elif kind != "frame" and glass:
        face.box(v[glass], a0 + fw, a1 - fw, zi0, top, dA - 0.032, dA - 0.038)
    if curtain:
        cw = (a1 - a0 - 2 * fw) * curtain_frac
        face.box(v[curtain], a0 + fw, a0 + fw + cw, zi0 + 0.02, zi1, dB - 0.04, dB - 0.05)
    if sill:
        face.box(v[sill], a0 - 0.04, a1 + 0.04, zb - 0.035, zb, 0.05, -recess)
    if bars:
        B = v[bars]
        e, d0, d1 = 0.04, 0.03, 0.06
        ba0, ba1, bz0, bz1 = a0 - e, a1 + e, zb - 0.02, zt + e
        face.box(B, ba0, ba1, bz0, bz0 + 0.03, d0, d1)
        face.box(B, ba0, ba1, bz1 - 0.03, bz1, d0, d1)
        face.box(B, ba0, ba0 + 0.03, bz0, bz1, d0, d1)
        face.box(B, ba1 - 0.03, ba1, bz0, bz1, d0, d1)
        n = max(2, int((ba1 - ba0) / 0.11))
        for i in range(1, n):
            a = ba0 + i * (ba1 - ba0) / n
            face.box(B, a - 0.006, a + 0.006, bz0 + 0.03, bz1 - 0.03, d0 + 0.009, d0 + 0.021)
        for f in (0.33, 0.66):
            z = bz0 + f * (bz1 - bz0)
            face.box(B, ba0, ba1, z - 0.012, z + 0.012, d0 + 0.004, d0 + 0.026)
        for zz in (bz0 + 0.1, bz1 - 0.1):  # wall brackets
            face.box(B, ba0 - 0.05, ba0, zz - 0.02, zz + 0.02, 0.0, d1)
            face.box(B, ba1, ba1 + 0.05, zz - 0.02, zz + 0.02, 0.0, d1)
    if canopy:
        face.box(v[canopy], a0 - 0.2, a1 + 0.2, zt + 0.12, zt + 0.2, 0.0, 0.45)


def door(face, m, v, op, leaf="bld_steel_door", frame="bld_alu_dark", recess=0.1, glazed=False):
    """Closed door in opening ``op``; the leaf collides (``m``), frame/handle are visual (``v``)."""
    a0, a1, zb, zt = op
    face.box(v[frame], a0, a1, zt - 0.05, zt, -recess + 0.02, -recess - 0.06)
    face.box(v[frame], a0, a0 + 0.05, zb, zt - 0.05, -recess + 0.02, -recess - 0.06)
    face.box(v[frame], a1 - 0.05, a1, zb, zt - 0.05, -recess + 0.02, -recess - 0.06)
    face.box(m[leaf], a0 + 0.05, a1 - 0.05, zb, zt - 0.05, -recess, -recess - 0.04)
    if glazed:
        face.box(v["glass"], a0 + 0.15, a1 - 0.15, zb + 1.0, zt - 0.2, -recess + 0.004, -recess)
    else:  # embossed panels
        for z0, z1 in ((zb + 0.15, zb + 0.9), (zb + 1.1, zt - 0.2)):
            face.box(v[leaf], a0 + 0.14, a1 - 0.14, z0, z1, -recess + 0.012, -recess)
    face.box(v["bld_alu"], a1 - 0.2, a1 - 0.08, zb + 0.95, zb + 1.0, -recess + 0.06, -recess)


def ac_unit(v, face, a, z, d0=0.0, bracket=True):
    """Split-AC outdoor unit (실외기) on a wall bracket, its front facing out of ``face``."""
    w, h, dep = 0.8, 0.6, 0.28
    dd = d0 + 0.06
    face.box(v["bld_ac_white"], a - w / 2, a + w / 2, z, z + h, dd, dd + dep)
    v["steel_dark"].cyl(0.21, 0.012, face.p(a - 0.08, dd + dep + 0.006, z + h / 2), axis="Y", yaw=face.yaw,
                        segments=16)
    for k in range(3):
        zz = z + h / 2 - 0.12 + 0.12 * k
        face.box(v["bld_ac_white"], a - 0.3, a + 0.14, zz - 0.008, zz + 0.008, dd + dep + 0.012, dd + dep + 0.02)
    face.box(v["steel_dark"], a + 0.22, a + 0.36, z + 0.1, z + h - 0.1, dd + dep, dd + dep + 0.006)
    if bracket:
        for s in (-0.28, 0.28):
            face.box(v["steel_dark"], a + s - 0.02, a + s + 0.02, z - 0.04, z, d0, dd + dep + 0.04)
            face.beam(v["steel_dark"], a + s, d0, z - 0.42, a + s, dd + dep, z - 0.03, 0.03, 0.03)
    ap = a + w / 2 + 0.08
    face.seg(v["bld_pipe_wrap"], a + w / 2 - 0.05, dd + 0.1, z + 0.15, ap, d0 + 0.05, z + 0.15, 0.025)
    face.seg(v["bld_pipe_wrap"], ap, d0 + 0.05, z + 0.15, ap, d0 + 0.05, z + 1.0, 0.025)


def downpipe(v, face, a, z_top, z_bot=0.12, d=0.08):
    face.seg(v["bld_pvc_grey"], a, d, z_bot + 0.12, a, d, z_top, 0.045, segments=10)
    face.seg(v["bld_pvc_grey"], a, d, z_bot + 0.14, a, d + 0.18, z_bot, 0.045, segments=10)
    face.box(v["bld_pvc_grey"], a - 0.06, a + 0.06, z_top - 0.12, z_top, d - 0.06, d + 0.07)  # hopper
    z = z_bot + 1.0
    while z < z_top - 0.3:
        face.box(v["steel_dark"], a - 0.055, a + 0.055, z, z + 0.03, 0.0, d + 0.05)
        z += 1.6


def water_tank(v, pos, kind="round", mat="water_tank"):
    """Rooftop water tank (물탱크) on a steel stand; ``pos`` = base centre on the roof."""
    x, y, z = pos
    S = v["steel_dark"]
    s = 0.45 if kind == "round" else 0.62
    for dx in (-s, s):
        for dy in (-s, s):
            S.box((0.05, 0.05, 0.45), (x + dx, y + dy, z + 0.225))
    for dy in (-s, s):
        S.box((2 * s + 0.05, 0.05, 0.05), (x, y + dy, z + 0.425))
    for dx in (-s, s):
        S.box((0.05, 2 * s + 0.05, 0.05), (x + dx, y, z + 0.425))
    zb = z + 0.45
    T = v[mat]
    if kind == "round":
        T.cyl(0.62, 1.1, (x, y, zb + 0.55), segments=22)
        for zz in (zb + 0.25, zb + 0.55, zb + 0.85):
            T.frustum(0.635, 0.635, 0.04, (x, y, zz), segments=22)
        T.frustum(0.62, 0.22, 0.16, (x, y, zb + 1.18), segments=22, caps=False)
        T.cyl(0.24, 0.07, (x, y, zb + 1.29), segments=16)
    else:
        T.box((1.5, 1.1, 1.05), (x, y, zb + 0.525))
        for k in range(4):
            xx = x - 0.56 + 0.375 * k
            for sy in (-1, 1):
                T.box((0.04, 0.03, 1.05), (xx, y + sy * 0.565, zb + 0.525))
        T.box((1.53, 1.13, 0.04), (x, y, zb + 0.5))
        T.cyl(0.25, 0.04, (x + 0.35, y, zb + 1.07), segments=16)
    v["bld_pvc_grey"].segment((x + 0.3, y + 0.3, zb + 0.1), (x + 0.3, y + 0.3, z + 0.02), 0.03)
    v["bld_pvc_grey"].segment((x + 0.3, y + 0.3, z + 0.04), (x + 1.2, y + 0.3, z + 0.04), 0.03)


def styro_box(v, x, y, z, yaw=0.0, rng=None):
    """Styrofoam box used as a vegetable planter (스티로폼 텃밭)."""
    v["bld_styro"].box((0.62, 0.42, 0.3), (x, y, z + 0.15), yaw=yaw)
    v["dirt"].box((0.56, 0.36, 0.01), (x, y, z + 0.29), yaw=yaw)
    rng = rng if rng is not None else np.random.default_rng(1)
    for _ in range(3):
        dx, dy = rng.uniform(-0.2, 0.2), rng.uniform(-0.1, 0.1)
        c, s = math.cos(yaw), math.sin(yaw)
        v["foliage"].sphere(rng.uniform(0.08, 0.14), (x + c * dx - s * dy, y + s * dx + c * dy, z + 0.36),
                            segments=8, scale=(1.0, 1.0, 0.8))


def _antenna(v, x, y, z, h=2.2):
    v["steel_pipe"].segment((x, y, z), (x, y, z + h), 0.02)
    for k, w in enumerate((0.9, 0.7, 0.5)):
        zz = z + h - 0.15 - 0.3 * k
        v["steel_pipe"].segment((x - w / 2, y, zz), (x + w / 2, y, zz), 0.008, segments=4)
    for dx, dy in ((0.6, 0.6), (-0.6, 0.6), (0.0, -0.8)):  # guy wires
        v["steel_dark"].segment((x, y, z + h * 0.6), (x + dx, y + dy, z), 0.004, segments=4)


def _dish(v, x, y, z, yaw):
    v["steel_dark"].segment((x, y, z), (x, y, z + 0.6), 0.02)
    v["bld_paint_white"].frustum(0.05, 0.32, 0.1, (x + 0.05 * math.cos(yaw), y + 0.05 * math.sin(yaw), z + 0.75),
                                 axis="X", yaw=yaw, pitch=-0.5, segments=16)


def _seed(pos, style, seed):
    if seed is not None:
        return int(seed)
    return int(abs(pos[0] * 1009.0 + pos[1] * 37.0 + style * 7)) % (2 ** 31)


def _roof_finish(v, x0, x1, y0, y1, z, mat, upturn=0.25):
    """Green urethane waterproofing on the roof slab, turned up the inside of the parapet."""
    M = v[mat]
    M.box((x1 - x0, y1 - y0, 0.006), ((x0 + x1) / 2, (y0 + y1) / 2, z + 0.003))
    M.box((x1 - x0, 0.006, upturn), ((x0 + x1) / 2, y0 + 0.003, z + upturn / 2))
    M.box((x1 - x0, 0.006, upturn), ((x0 + x1) / 2, y1 - 0.003, z + upturn / 2))
    M.box((0.006, y1 - y0, upturn), (x0 + 0.003, (y0 + y1) / 2, z + upturn / 2))
    M.box((0.006, y1 - y0, upturn), (x1 - 0.003, (y0 + y1) / 2, z + upturn / 2))


def _clothes_line(v, xa, xb, y, z):
    for x in (xa, xb):
        v["steel_pipe"].segment((x, y, z), (x, y, z + 1.6), 0.02)
        v["steel_pipe"].segment((x, y - 0.3, z + 1.6), (x, y + 0.3, z + 1.6), 0.015)
    for dy in (-0.25, 0.0, 0.25):
        v["steel_dark"].segment((xa, y + dy, z + 1.6), (xb, y + dy, z + 1.6), 0.004, segments=4)


# ---------------------------------------------------------------------------
# Old red-brick house (다가구 / 단독주택)
# ---------------------------------------------------------------------------

HOUSE_STYLES = (
    dict(tones=(("brick", 0.5), ("brick_facade", 0.3), ("bld_brick_light", 0.12), ("bld_brick_old", 0.08)),
         gate="bld_gate_green", tank="round", tank_mat="water_tank", frame="bld_alu", canopy=True,
         band=None, upper=None, shed=False, roof="bld_roof_green"),
    dict(tones=(("bld_brick_dark", 0.55), ("bld_brick_brown", 0.25), ("brick_facade", 0.12), ("bld_brick_old", 0.08)),
         gate="bld_gate_maroon", tank="box", tank_mat="bld_stainless", frame="window_frame", canopy=False,
         band="bld_paint_grey", upper=None, shed=True, roof="bld_roof_green_worn"),
    dict(tones=(("bld_brick_light", 0.5), ("brick", 0.3), ("bld_brick_old", 0.2)),
         gate="bld_gate_brown", tank="round", tank_mat="bld_tank_white", frame="bld_alu", canopy=True,
         band="bld_paint_white", upper="bld_stucco_cream", shed=False, roof="bld_roof_green"),
)


def old_house(b: SiteBuilder, pos, yaw=0.0, width=9.0, depth=10.0, floors=2, style=0, parent=None, seed=None):
    """Old red-brick house on its lot (front = -y). See module docstring."""
    st = HOUSE_STYLES[style % len(HOUSE_STYLES)]
    rng = np.random.default_rng(_seed(pos, style, seed))
    W, D, floors = float(width), float(depth), max(1, int(floors))
    g = b.group("OldHouse", pos=(pos[0], pos[1], 0.0), yaw=yaw, parent=parent, on_ground=True)
    t = 0.2
    hx0, hx1 = -W / 2 + 0.5, W / 2 - 0.5
    yd = min(max(0.28 * D, 2.2), 3.2)
    hy0, hy1 = -D / 2 + yd, D / 2 - 0.5
    H = floors * FLOOR
    top = H + 0.75
    gate = st["gate"]
    with b.batches(g) as m, b.batches(g, "vis", collide=False) as v:
        tones = [(v[n_], w_) for n_, w_ in st["tones"]]
        core = st["tones"][0][0]
        mortar = v["bld_mortar_old"]
        F, R, B, L = box_faces(hx0, hx1, hy0, hy1)
        stair = floors >= 2 and F.L >= 7.0
        land0 = F.L - 1.25
        # --- openings: (op, kind)
        fo, ro, bo, lo = [], [], [], []
        fo.append(((0.45, 1.4, 0.15, 2.2), "door"))
        for c in _row(1.8, F.L - 4.0 if stair else F.L - 0.3, 1.2, 3):
            fo.append(((c - 0.6, c + 0.6, 0.9, 2.1), "win"))
        for k in range(1, floors):
            z0 = k * FLOOR
            hi = F.L - 0.3
            if k == 1 and stair:
                fo.append(((F.L - 1.1, F.L - 0.25, z0, z0 + 2.1), "door2"))
                hi = F.L - 1.5
            for c in _row(0.3, hi, 1.5, 3):
                fo.append(((c - 0.75, c + 0.75, z0 + 0.9, z0 + 2.2), "win"))
        for face, lst in ((R, ro), (L, lo)):
            for k in range(floors):
                z0 = k * FLOOR
                c1, c2 = face.L * 0.3, face.L * 0.74
                lst.append(((c1 - 0.5, c1 + 0.5, z0 + 1.0, z0 + 2.1), "win"))
                lst.append(((c2 - 0.3, c2 + 0.3, z0 + 1.5, z0 + 2.1), "frost"))
        for k in range(floors):
            for c in _row(0.5, B.L - 0.5, 1.0, 3):
                bo.append(((c - 0.5, c + 0.5, k * FLOOR + 1.0, k * FLOOR + 2.1), "win"))

        # --- walls, cladding, coping, bands, interior plaster
        zc = top - 0.06
        for face, lst in ((F, fo), (R, ro), (B, bo), (L, lo)):
            opens = [o for o, _ in lst]
            face.wall(m[core], opens, 0.0, top, 0.0, -t)
            if st["upper"]:
                face.clad(tones, mortar, opens, 0.0, FLOOR - 0.14, -0.01, face.L + 0.01, rng=rng)
                face.quads(v[st["upper"]], face.solid(opens, FLOOR - 0.14, zc, -0.01, face.L + 0.01), 0.006)
            else:
                face.clad(tones, mortar, opens, 0.0, zc, -0.01, face.L + 0.01, rng=rng)
            face.box(v["concrete_old"], -0.04, face.L + 0.04, zc, top + 0.02, 0.04, -t - 0.03)
            if st["band"]:
                for k in range(1, floors + 1):
                    face.box(v[st["band"]], -0.04, face.L + 0.04, k * FLOOR - 0.14, k * FLOOR - 0.02, 0.0, 0.035)
            inner = face.inner(t)
            inner.quads(v["bld_plaster"], inner.solid(mirror_ops(opens, face.L), 0.0, H, 0.0, face.L), 0.002)
            for op, kind in lst:
                ground = op[2] < FLOOR
                if kind == "win":
                    bars = gate if (ground or rng.random() < 0.35) else None
                    cur = ("bld_curtain", "bld_curtain_b")[int(rng.integers(2))] if rng.random() < 0.6 else None
                    window(face, v, op, frame=st["frame"], bars=bars, curtain=cur,
                           curtain_frac=float(rng.uniform(0.3, 1.0)),
                           canopy="concrete_old" if (st["canopy"] and face is F) else None)
                elif kind == "frost":
                    window(face, v, op, frame=st["frame"], glass="bld_glass_frost", kind="fixed",
                           bars=gate if ground else None)
                else:
                    door(face, m, v, op, leaf="bld_steel_door" if kind == "door" else gate)
                    face.box(v["concrete_old"], op[0] - 0.25, op[1] + 0.25, op[3] + 0.1, op[3] + 0.18, 0.0, 0.7)
                    v["bld_lamp"].sphere(0.07, face.p(op[1] + 0.15, 0.08, op[3] - 0.05), segments=8)
                    if kind == "door":
                        face.box(m["concrete_old"], op[0] - 0.15, op[1] + 0.15, 0.0, 0.15, 0.0, 0.5)
        # slabs
        cx, cy = (hx0 + hx1) / 2, (hy0 + hy1) / 2
        ix, iy = hx1 - hx0 - 2 * t, hy1 - hy0 - 2 * t
        for k in range(1, floors):
            v["concrete"].box((ix, iy, 0.15), (cx, cy, k * FLOOR - 0.075))
        m["concrete_old"].box((ix + 0.02, iy + 0.02, 0.15), (cx, cy, H - 0.075))
        v["concrete_old"].box((ix, iy, 0.15), (cx, cy, 0.075))

        # --- exterior stair to 2F along the front facade
        if stair:
            S = m["concrete_old"]
            n, rise, tread = 15, FLOOR / 16, 0.25
            a_s = land0 - n * tread
            for i in range(n):
                zt = (i + 1) * rise
                F.box(S, a_s + i * tread, a_s + (i + 1) * tread + 0.02, zt - 0.2, zt, 0.02, 1.0)
                F.box(v["bld_granite_b"], a_s + i * tread - 0.02, a_s + i * tread + 0.03, zt - 0.01, zt + 0.006,
                      0.02, 1.0)
            F.beam(S, a_s, 0.51, -0.1, land0, 0.51, n * rise - 0.1, 0.98, 0.15)
            F.box(S, land0, F.L - 0.05, FLOOR - 0.18, FLOOR, 0.0, 1.0)
            F.box(S, F.L - 0.25, F.L - 0.05, 0.0, FLOOR - 0.18, 0.8, 1.0)
            Rl = v[gate]
            h0 = rise + 0.9
            slope = (FLOOR + 0.9 - h0) / (land0 - a_s - 0.1)
            F.seg(Rl, a_s + 0.1, 0.95, h0, land0, 0.95, FLOOR + 0.9, 0.022)
            for i in range(n):
                a = a_s + (i + 0.5) * tread
                F.box(Rl, a - 0.008, a + 0.008, (i + 1) * rise, h0 + (a - a_s - 0.1) * slope, 0.94, 0.96)
            F.seg(Rl, land0, 0.95, FLOOR + 0.9, F.L - 0.07, 0.95, FLOOR + 0.9, 0.022)
            F.seg(Rl, F.L - 0.07, 0.95, FLOOR + 0.9, F.L - 0.07, 0.0, FLOOR + 0.9, 0.022)
            for a in np.arange(land0 + 0.06, F.L - 0.07, 0.12):
                F.box(Rl, a - 0.008, a + 0.008, FLOOR, FLOOR + 0.9, 0.94, 0.96)
            for d in np.arange(0.1, 0.95, 0.12):
                F.box(Rl, F.L - 0.078, F.L - 0.062, FLOOR, FLOOR + 0.9, d - 0.008, d + 0.008)

        # --- services: gas pipe + meter, meters, downpipes, AC units, antenna
        Y = v["safety_yellow"]
        gas_end = (land0 - 0.1) if stair else F.L - 0.3
        F.seg(Y, 0.22, 0.06, 0.35, 0.22, 0.06, 2.45, 0.022)
        F.seg(Y, 0.22, 0.06, 2.45, gas_end, 0.06, 2.45, 0.022)
        F.box(v["bld_paint_grey"], 0.1, 0.36, 1.35, 1.72, 0.0, 0.18)
        F.box(v["bld_paint_grey"], 1.55, 1.9, 1.5, 1.95, 0.0, 0.12)  # electric meter box
        downpipe(v, L, L.L - 0.12, top - 0.05)
        downpipe(v, B, 0.15, top - 0.05)
        if floors >= 2:
            ac_unit(v, R, R.L * 0.3, FLOOR + 0.25)
        if rng.random() < 0.7:
            ac_unit(v, L, L.L * 0.3, (floors - 1) * FLOOR + 0.25)

        # --- roof
        rx0, rx1, ry0, ry1 = hx0 + t, hx1 - t, hy0 + t, hy1 - t
        _roof_finish(v, rx0, rx1, ry0, ry1, H, st["roof"])
        water_tank(v, (rx1 - 0.9, ry1 - 0.9, H), st["tank"], st["tank_mat"])
        for i in range(int((rx1 - rx0 - 3.0) / 0.75)):
            if rng.random() < 0.8:
                styro_box(v, rx0 + 0.5 + 0.75 * i, ry0 + 0.4, H, rng=rng)
        _clothes_line(v, rx0 + 0.6, rx1 - 1.0, (ry0 + ry1) / 2 - 0.3, H)
        if st["shed"]:  # rooftop shed (옥탑) with a corrugated roof
            sx0, sx1, sy0, sy1 = rx0, rx0 + 2.6, ry1 - 2.2, ry1
            Sh = box_faces(sx0, sx1, sy0, sy1)
            for fi, face in enumerate(Sh):
                opn = [(0.3, 1.1, H, H + 2.0)] if fi == 0 else ([(0.6, 1.4, H + 1.0, H + 1.7)] if fi == 1 else [])
                face.wall(m["bld_paint_white"], opn, H, H + 2.2, 0.0, -0.15)
                for op in opn:
                    if op[2] <= H + 1e-6:
                        door(face, m, v, op, leaf=gate, recess=0.08)
                    else:
                        window(face, v, op, frame="bld_alu", bars="bld_alu", sill=None, recess=0.06)
            for i in range(14):
                x = sx0 - 0.15 + (sx1 - sx0 + 0.3) * (i + 0.5) / 14
                v["bld_roof_blue"].box((0.12, sy1 - sy0 + 0.4, 0.03), (x, (sy0 + sy1) / 2, H + 2.28), roll=0.06)
                v["bld_roof_blue"].box((0.04, sy1 - sy0 + 0.4, 0.05), (x + 0.07, (sy0 + sy1) / 2, H + 2.3),
                                       roll=0.06)
            _antenna(v, sx0 + 0.4, sy0 + 0.5, H + 2.35)
        else:
            _antenna(v, rx0 + 0.4, ry1 - 0.4, H)
        _dish(v, rx1 - 0.4, ry0 + 0.5, H, yaw=-math.pi / 2 - 0.4)

        # --- lot: brick front wall with steel double gate, side walls, yard
        hw = 1.7
        FW = Face((-W / 2, -D / 2), (1, 0), W)
        gc = hx0 + 1.4
        ga0, ga1 = gc - 1.2, gc + 1.2
        gop = [(ga0, ga1, -0.1, 3.0)]
        FW.wall(m[core], gop, 0.0, hw, 0.0, -t)
        FW.clad(tones, mortar, gop, 0.0, hw - 0.05, 0.0, W, rng=rng)
        FWi = FW.inner(t)
        FWi.clad(tones, mortar, mirror_ops(gop, W), 0.0, hw - 0.05, 0.0, W, rng=rng)
        for a0_, a1_ in ((0.0, ga0 - 0.4), (ga1 + 0.4, W)):
            FW.box(v["concrete_old"], a0_, a1_, hw - 0.05, hw + 0.03, 0.03, -t - 0.03)
        for p0, p1 in ((ga0 - 0.4, ga0), (ga1, ga1 + 0.4)):
            FW.box(m[core], p0, p1, 0.0, 2.0, 0.08, -t - 0.08)
            FW.box(v["concrete_old"], p0 - 0.03, p1 + 0.03, 2.0, 2.08, 0.11, -t - 0.11)
        v["bld_lamp"].sphere(0.1, FW.p(ga1 + 0.2, -0.1, 2.2), segments=10)
        FW.box(v["bld_sign_blue"], ga0 - 0.36, ga0 - 0.04, 1.5, 1.66, 0.08, 0.1)  # house number plate (blank)
        FW.box(v["bld_alu"], ga1 + 0.06, ga1 + 0.34, 1.1, 1.4, 0.08, 0.16)  # mailbox
        G = v[gate]
        for leaf in range(2):
            l0 = ga0 + leaf * 1.2 + 0.02
            l1 = l0 + 1.16
            FW.box(m[gate], l0, l1, 0.04, 0.1, -0.08, -0.12)
            FW.box(m[gate], l0, l1, 1.74, 1.8, -0.08, -0.12)
            FW.box(m[gate], l0, l0 + 0.05, 0.1, 1.74, -0.08, -0.12)
            FW.box(m[gate], l1 - 0.05, l1, 0.1, 1.74, -0.08, -0.12)
            FW.box(m[gate], l0 + 0.05, l1 - 0.05, 0.1, 0.75, -0.095, -0.105)
            FW.box(G, l0 + 0.05, l1 - 0.05, 0.75, 0.8, -0.085, -0.115)
            for a in np.arange(l0 + 0.13, l1 - 0.07, 0.11):
                FW.box(G, a - 0.008, a + 0.008, 0.8, 1.74, -0.092, -0.108)
                v[gate].cone(0.018, 0.08, FW.p(a, -0.1, 1.84), segments=6)
            FW.box(G, l0 + 0.12, l1 - 0.12, 0.25, 0.6, -0.08, -0.095)  # embossed panel
        FW.box(v["bld_alu"], ga0 + 1.05, ga0 + 1.12, 1.0, 1.2, -0.05, -0.08)  # latch
        for x in (-W / 2 + 0.1, W / 2 - 0.1):
            ylo, yhi = -D / 2 + 0.2, hy0
            m[core].box((0.2, yhi - ylo, hw), (x, (ylo + yhi) / 2, hw / 2))
            v["concrete_old"].box((0.26, yhi - ylo, 0.08), (x, (ylo + yhi) / 2, hw + 0.04))
        v["concrete_old"].box((W - 0.4, hy0 + D / 2 - 0.2, 0.012), (0.0, (hy0 - D / 2 + 0.2) / 2, 0.006))
        # yard clutter
        yy = -D / 2 + 0.5
        x = ga1 + 0.55
        while x < W / 2 - 0.5:
            if rng.random() < 0.7:
                styro_box(v, x, yy, 0.012, yaw=float(rng.normal(0, 0.1)), rng=rng)
            x += 0.7
        v["safety_red"].frustum(0.28, 0.33, 0.22, (hx0 + 2.3, hy0 - 0.5, 0.12), segments=16)  # rubber basin
        for k in range(3):
            px, py = hx0 + 1.75 + 0.35 * k, hy0 - 0.25
            v["brick"].frustum(0.1, 0.14, 0.22, (px, py, 0.12), segments=10)
            v["foliage"].sphere(0.16, (px, py, 0.36), segments=8)
        if style % 3 == 0 and W >= 8.0:  # persimmon tree in the yard
            tx, ty = ga1 + 0.9, -D / 2 + 1.1
            m["bark"].cyl(0.08, 2.4, (tx, ty, 1.2), segments=8)
            for k in range(5):
                ang = 2 * math.pi * k / 5
                v["foliage"].sphere(0.65, (tx + 0.45 * math.cos(ang), ty + 0.3 * math.sin(ang), 2.6 + 0.2 * (k % 2)),
                                    segments=10)
    return g


# ---------------------------------------------------------------------------
# Shop building (상가주택)
# ---------------------------------------------------------------------------

SHOP_SIGNS = ("bld_sign_red", "bld_sign_blue", "bld_sign_orange", "bld_sign_purple", "bld_sign_teal", "sign_board",
              "sign_green")


def shop_building(b: SiteBuilder, pos, yaw=0.0, width=10.0, depth=12.0, floors=3, style=0, parent=None, seed=None):
    """Shop-house with ground-floor shops (front = -y). See module docstring."""
    rng = np.random.default_rng(_seed(pos, style + 11, seed))
    W, D, floors = float(width), float(depth), max(1, int(floors))
    g = b.group("ShopBuilding", pos=(pos[0], pos[1], 0.0), yaw=yaw, parent=parent, on_ground=True)
    t = 0.2
    x0, x1, y0, y1 = -W / 2, W / 2, -D / 2 + 0.5, D / 2 - 0.45
    GH, U = 3.6, 2.9
    H = GH + (floors - 1) * U
    top = H + 0.9
    zc = top - 0.06
    st = style % 3
    with b.batches(g) as m, b.batches(g, "vis", collide=False) as v:
        F, R, B, L = box_faces(x0, x1, y0, y1)
        if st == 0:
            upper_tones, upper_mortar, unit, core_f = ((v["bld_tile_beige"], 0.7), (v["bld_tile_cream"], 0.3)), \
                v["bld_grout"], (0.235, 0.068), "bld_tile_beige"
        elif st == 1:
            upper_tones, upper_mortar, unit, core_f = ((v["brick_facade"], 0.5), (v["brick"], 0.3),
                                                       (v["bld_brick_dark"], 0.2)), v["mortar"], BRICK, "brick_facade"
        else:
            upper_tones, upper_mortar, unit, core_f = None, None, None, "bld_paint_grey"
        side_mat = "bld_stucco_cream" if st == 1 else "bld_paint_grey"
        stair_left = (st + int(rng.integers(2))) % 2 == 0
        bay = 1.5
        if stair_left:
            sa0 = 0.3
            lo_, hi_ = sa0 + bay + 0.3, F.L - 0.3
        else:
            sa0 = F.L - 0.3 - bay
            lo_, hi_ = 0.3, sa0 - 0.3
        sa1 = sa0 + bay
        n = max(1, int(round((hi_ - lo_) / 4.0)))
        sw = (hi_ - lo_) / n
        shops = [(lo_ + i * sw + (0.15 if i else 0.0), lo_ + (i + 1) * sw - (0.15 if i < n - 1 else 0.0))
                 for i in range(n)]
        fo = [(s0, s1, 0.0, 3.0) for s0, s1 in shops] + [(sa0, sa1, 0.0, 2.5)]
        fwin = []
        for k in range(1, floors):
            z0 = GH + (k - 1) * U
            for c in _row(0.4, F.L - 0.4, 1.6, 4):
                fwin.append((c - 0.8, c + 0.8, z0 + 0.85, z0 + 2.25))
        # front wall
        F.wall(m[core_f], fo + fwin, 0.0, top, 0.0, -t)
        gr = ((v["bld_granite"], 0.6), (v["bld_granite_b"], 0.4))
        F.clad(gr, v["bld_grout"], fo, 0.0, GH, -0.01, F.L + 0.01, unit=(0.6, 0.45), joint=0.005, bond=0.0, rng=rng)
        if upper_tones:
            F.clad(upper_tones, upper_mortar, fwin, GH, zc, -0.01, F.L + 0.01, unit=unit, rng=rng)
        else:
            F.quads(v["bld_paint_grey"], F.solid(fwin, GH, zc, -0.01, F.L + 0.01), 0.004)
            F.quads(v["bld_granite_dark"], [(-0.01, F.L + 0.01, z, z + 0.015)
                                            for z in np.arange(GH + 0.6, zc - 0.2, 0.6)], 0.006)
        F.box(v["bld_granite_dark"], -0.03, F.L + 0.03, GH - 0.08, GH, 0.0, 0.05)  # floor line band
        # side / back walls (party walls flush with the lot)
        bwin = []
        for k in range(floors):
            z0 = 0.0 if k == 0 else GH + (k - 1) * U
            for c in _row(0.5, B.L - 0.5, 1.0, 3):
                bwin.append((c - 0.5, c + 0.5, z0 + 1.0, z0 + 2.1))
        swin_r = [(R.L * 0.7 - 0.45, R.L * 0.7 + 0.45, GH + (k - 1) * U + 1.0, GH + (k - 1) * U + 2.1)
                  for k in range(1, floors)]
        swin_l = mirror_ops(swin_r, L.L)
        for face, opn in ((R, swin_r), (B, bwin), (L, swin_l)):
            face.wall(m[side_mat], opn, 0.0, top, 0.0, -t)
            face.box(v["concrete_old"], -0.03, face.L + 0.03, zc, top + 0.02, 0.0, -t - 0.03)
            for op in opn:
                window(face, v, op, frame="bld_alu", sill="concrete_old", recess=0.06,
                       bars="bld_alu" if op[2] < GH else None)
        F.box(v["concrete_old"], -0.03, F.L + 0.03, zc, top + 0.02, 0.04, -t - 0.03)
        for k in range(floors):
            z = GH + k * U if k else GH
            v["concrete"].box((W - 2 * t, y1 - y0 - 2 * t, 0.15), (0.0, (y0 + y1) / 2, z - 0.075))
        m["concrete_old"].box((W - 2 * t + 0.02, y1 - y0 - 2 * t + 0.02, 0.15), (0.0, (y0 + y1) / 2, H - 0.075))
        # party walls between the shops
        for s0, s1 in shops[1:]:
            xw = x0 + s0 - 0.15
            m[side_mat].box((0.15, y1 - y0 - 2 * t, GH - 0.15), (xw, (y0 + y1) / 2, (GH - 0.15) / 2))

        # shop fronts
        free_states = ["closed", "closed", "half", "open"]
        awning_i = int(rng.integers(len(shops)))
        for i, (s0, s1) in enumerate(shops):
            state = free_states[int(rng.integers(len(free_states)))]
            F.box(v["bld_shutter"], s0, s1, 2.62, 3.0, -0.02, -0.34)
            F.box(v["bld_shutter_line"], s0, s0 + 0.06, 0.0, 2.62, -0.02, -0.1)
            F.box(v["bld_shutter_line"], s1 - 0.06, s1, 0.0, 2.62, -0.02, -0.1)
            if state != "closed":
                A = v["bld_alu"]
                F.box(m["glass"], s0 + 0.06, s1 - 0.06, 0.05, 2.6, -0.25, -0.26)
                F.box(A, s0 + 0.06, s1 - 0.06, 0.0, 0.08, -0.22, -0.29)
                F.box(A, s0 + 0.06, s1 - 0.06, 2.2, 2.26, -0.22, -0.29)
                F.box(A, s0 + 0.06, s1 - 0.06, 2.56, 2.62, -0.22, -0.29)
                nm = max(2, int(round((s1 - s0) / 1.1)))
                for k in range(nm + 1):
                    a = s0 + 0.06 + k * (s1 - s0 - 0.12) / nm
                    F.box(A, a - 0.03, a + 0.03, 0.0, 2.62, -0.22, -0.29)
                mid = (s0 + s1) / 2
                F.box(A, mid - 0.26, mid - 0.2, 0.9, 1.1, -0.18, -0.22)
                F.box(A, mid + 0.2, mid + 0.26, 0.9, 1.1, -0.18, -0.22)
                for _ in range(int(rng.integers(1, 4))):  # notices taped inside the glass (blank)
                    a = rng.uniform(s0 + 0.3, s1 - 0.6)
                    z = rng.uniform(1.0, 1.7)
                    F.box(v["bld_sign_white" if rng.random() < 0.6 else "sign_board"], a, a + 0.3, z, z + 0.42,
                          -0.262, -0.266)
            zbot = None if state == "open" else (0.0 if state == "closed" else float(rng.uniform(1.1, 1.8)))
            if zbot is not None:
                F.box(m["bld_shutter"], s0 + 0.06, s1 - 0.06, zbot, 2.62, -0.05, -0.07)
                F.quads(v["bld_shutter_line"], [(s0 + 0.06, s1 - 0.06, z, z + 0.012)
                                                 for z in np.arange(zbot + 0.08, 2.6, 0.075)], -0.048)
                F.box(v["bld_shutter_line"], s0 + 0.06, s1 - 0.06, zbot, zbot + 0.05, -0.044, -0.076)
                F.box(v["bld_alu"], (s0 + s1) / 2 - 0.1, (s0 + s1) / 2 + 0.1, zbot + 0.02, zbot + 0.045, -0.04,
                      -0.03)
            col = SHOP_SIGNS[int(rng.integers(len(SHOP_SIGNS)))]
            panel = "bld_sign_white" if rng.random() < 0.7 else "sign_board"
            F.box(v[col], s0 + 0.05, s1 - 0.05, 3.05, 3.55, 0.0, 0.28)
            F.box(v[panel], s0 + 0.12, s1 - 0.12, 3.12, 3.48, 0.28, 0.29)
            F.box(v[col], s0 + 0.2, s0 + 0.62, 3.16, 3.44, 0.29, 0.296)
            F.box(v[col], s0 + 0.78, s1 - 0.3, 3.24, 3.36, 0.29, 0.296)
            if i == awning_i:
                ns = max(4, int((s1 - s0) / 0.36))
                ws = (s1 - s0) / ns
                for k in range(ns):
                    mat = "bld_awning_red" if k % 2 == 0 else "bld_sign_white"
                    a = s0 + (k + 0.5) * ws
                    F.beam(v[mat], a, 0.0, 2.98, a, 0.46, 2.7, ws, 0.012)
                    F.box(v[mat], a - ws / 2, a + ws / 2, 2.56, 2.7, 0.45, 0.46)
                for a in (s0 + 0.1, s1 - 0.1):
                    F.seg(v["steel_dark"], a, 0.02, 2.6, a, 0.45, 2.72, 0.012)

        # stair entrance + hall with steps and mailboxes
        P = m["bld_paint_white"]
        F.box(P, sa0 - 0.1, sa0, 0.0, GH - 0.15, -t, -3.4)
        F.box(P, sa1, sa1 + 0.1, 0.0, GH - 0.15, -t, -3.4)
        F.box(P, sa0, sa1, 0.0, GH - 0.15, -3.3, -3.4)
        F.box(v["bld_paint_white"], sa0, sa1, GH - 0.25, GH - 0.15, 0.0, -3.4)
        F.box(v["bld_granite_b"], sa0, sa1, 0.0, 0.01, 0.0, -0.6)
        for i in range(8):
            F.box(m["bld_granite_b"], sa0, sa1, 0.0, (i + 1) * 0.17, -0.6 - i * 0.28, -0.6 - (i + 1) * 0.28 - 0.01)
        F.box(m["bld_granite_b"], sa0, sa1, 0.0, 1.36, -2.84, -3.3)
        F.box(v["bld_alu_dark"], sa0, sa1, 2.45, 2.5, 0.0, -0.08)
        F.box(v["bld_alu_dark"], sa0, sa0 + 0.05, 0.0, 2.45, 0.0, -0.08)
        F.box(v["bld_alu_dark"], sa1 - 0.05, sa1, 0.0, 2.45, 0.0, -0.08)
        for r_ in range(2):
            for c_ in range(4):
                F.box(v["bld_alu"], sa0, sa0 + 0.12, 1.0 + r_ * 0.26, 1.24 + r_ * 0.26,
                      -0.5 - c_ * 0.3, -0.78 - c_ * 0.3)
        v["bld_lamp"].box((0.3, 0.3, 0.03), F.p((sa0 + sa1) / 2, -1.0, GH - 0.27))
        pa = sa1 + 0.04 if stair_left else sa0 - 0.28
        for k in range(4):  # tenant plates (blank)
            F.box(v[SHOP_SIGNS[(k + int(rng.integers(3))) % len(SHOP_SIGNS)]], pa, pa + 0.24, 1.4 + 0.24 * k,
                  1.6 + 0.24 * k, 0.0, 0.02)

        # upper floor windows, AC units, projecting sign
        for op in fwin:
            r = rng.random()
            cur = None
            if r < 0.25:
                cur = SHOP_SIGNS[int(rng.integers(len(SHOP_SIGNS)))]
            elif r < 0.65:
                cur = "bld_curtain"
            window(face=F, v=v, op=op, frame="bld_alu", sill="bld_granite", curtain=cur,
                   curtain_frac=1.0 if r < 0.25 else float(rng.uniform(0.3, 1.0)))
            if rng.random() < 0.45:
                ac_unit(v, F, (op[0] + op[1]) / 2, op[2] - 0.8)
        if floors >= 2:
            a_s = F.L - 0.42 if stair_left else 0.3
            col = SHOP_SIGNS[int(rng.integers(len(SHOP_SIGNS)))]
            z_s0, z_s1 = GH + 0.4, min(top - 0.4, GH + 3.2)
            F.box(v[col], a_s, a_s + 0.12, z_s0, z_s1, 0.06, 0.46)
            F.box(v["bld_sign_white"], a_s - 0.004, a_s + 0.124, z_s0 + 0.08, z_s1 - 0.08, 0.12, 0.4)
            for z in (z_s0 + 0.2, z_s1 - 0.2):
                F.box(v["steel_dark"], a_s + 0.04, a_s + 0.08, z - 0.02, z + 0.02, 0.0, 0.08)
        downpipe(v, B, 0.15, top - 0.05)
        downpipe(v, B, B.L - 0.15, top - 0.05)
        for k in range(1, floors):
            ac_unit(v, B, B.L * 0.5, GH + (k - 1) * U + 0.2)
        Y = v["safety_yellow"]
        B.seg(Y, 0.4, 0.06, 0.4, 0.4, 0.06, H - 0.4, 0.022)
        B.box(v["bld_paint_grey"], 0.28, 0.55, 1.3, 1.65, 0.0, 0.18)

        # roof: waterproofing, stair penthouse over the stair, tank, planters
        rx0, rx1, ry0, ry1 = x0 + t, x1 - t, y0 + t, y1 - t
        _roof_finish(v, rx0, rx1, ry0, ry1, H, "bld_roof_green" if st != 1 else "bld_roof_green_worn")
        px0 = max(rx0, x0 + sa0 - 0.2)
        px1 = min(rx1, px0 + 2.6)
        if not stair_left:
            px1 = min(rx1, x0 + sa1 + 0.2)
            px0 = px1 - 2.6
        py0, py1 = ry0, ry0 + 3.4
        Ph = box_faces(px0, px1, py0, py1)
        for fi, face in enumerate(Ph):
            opn = [(0.9, 1.75, H, H + 2.05)] if fi == 2 else ([(0.8, 1.6, H + 1.2, H + 1.8)] if fi == 0 else [])
            face.wall(m[side_mat], opn, H, H + 2.5, 0.0, -0.15)
            for op in opn:
                if op[2] <= H + 1e-6:
                    door(face, m, v, op, leaf="bld_steel_door", recess=0.08)
                else:
                    window(face, v, op, frame="bld_alu", sill=None, recess=0.06)
        m["concrete_old"].box((px1 - px0 + 0.3, py1 - py0 + 0.3, 0.12), ((px0 + px1) / 2, (py0 + py1) / 2, H + 2.56))
        _antenna(v, (px0 + px1) / 2, py1 - 0.5, H + 2.62)
        tx = rx1 - 1.0 if stair_left else rx0 + 1.0
        water_tank(v, (tx, ry1 - 1.0, H), "round" if st != 1 else "box", "water_tank" if st == 0 else "bld_stainless")
        for k in range(int(rng.integers(2, 6))):
            styro_box(v, (rx0 + rx1) / 2 + rng.uniform(-1.5, 1.5), ry1 - 0.4 - 0.5 * (k % 2), H,
                      yaw=float(rng.normal(0, 0.2)), rng=rng)
        _dish(v, tx, ry0 + 0.6, H, yaw=-math.pi / 2 + 0.3)
    return g


# ---------------------------------------------------------------------------
# Half-demolished house
# ---------------------------------------------------------------------------

DEMO_TONES = (("bld_brick_old", 0.45), ("brick", 0.3), ("bld_brick_dark", 0.15), ("bld_brick_light", 0.1))


def _jagged_wall(face, m, v, tones, mortar, core, rng, profile, openings=(), t=0.2, skip=0.0, wallpaper=True,
                 a_range=None):
    """Broken brick wall: vertical strips whose top follows ``profile(a)`` (stepped to brick courses)."""
    a, a_end = (0.0, face.L) if a_range is None else a_range
    strips = []
    inner = face.inner(t)
    mops = mirror_ops(list(openings), face.L)
    while a < a_end - 1e-6:
        w = min(a_end - a, 0.2 * int(rng.integers(1, 4)))
        h = profile(a + w / 2) + rng.normal(0.0, 0.15)
        h = max(0.134, round(h / BRICK[1]) * BRICK[1])
        if rng.random() >= skip:
            strips.append((a, a + w, h))
            face.wall(m[core], list(openings), 0.0, h, 0.0, -t, a, a + w)
            face.clad(tones, mortar, list(openings), 0.0, h, a, a + w, rng=rng, course0=0.0)
            if wallpaper:
                ia0, ia1 = face.L - a - w, face.L - a
                inner.quads(v["bld_wallpaper"], inner.solid(mops, 0.12, min(h, 2.62), ia0, ia1), 0.003)
                if h > 2.82:
                    inner.quads(v["bld_wallpaper_b"], inner.solid(mops, 2.82, h, ia0, ia1), 0.003)
            # loose bricks on the broken top
            if rng.random() < 0.3:
                pa = rng.uniform(a, a + w)
                tones[0][0].box((0.19, 0.09, 0.057), face.p(pa, -t / 2, h + 0.03), yaw=face.yaw + rng.normal(0, 0.4))
        a += w
    return strips


def demolished_house(b: SiteBuilder, pos, yaw=0.0, width=8.0, depth=8.0, seed=0, parent=None):
    """Half-demolished old house on its lot (front = -y). See module docstring."""
    rng = np.random.default_rng(int(seed))
    W, D = float(width), float(depth)
    g = b.group("DemolishedHouse", pos=(pos[0], pos[1], 0.0), yaw=yaw, parent=parent, on_ground=True)
    t = 0.2
    hx0, hx1 = -W / 2 + 0.4, W / 2 - 0.4
    hy0, hy1 = -D / 2 + 1.4, D / 2 - 0.3
    with b.batches(g) as m, b.batches(g, "vis", collide=False) as v:
        tones = [(v[n_], w_) for n_, w_ in DEMO_TONES]
        core, mortar = "bld_brick_old", v["bld_mortar_old"]
        v["bld_dust"].box((W - 0.04, D - 0.04, 0.008), (0.0, 0.0, 0.004))
        # cracked ground slab, pieces broken away towards the front
        nx, ny = max(2, int((hx1 - hx0) / 0.9)), max(2, int((hy1 - hy0) / 0.9))
        cw, ch = (hx1 - hx0) / nx, (hy1 - hy0) / ny
        for i in range(nx):
            for j in range(ny):
                if rng.random() < 0.06 + 0.3 * (1.0 - j / ny):
                    continue
                m["concrete_old"].box((cw - 0.03, ch - 0.03, 0.1),
                                      (hx0 + (i + 0.5) * cw, hy0 + (j + 0.5) * ch, 0.05 + rng.uniform(-0.012, 0.012)),
                                      yaw=float(rng.normal(0, 0.01)), pitch=float(rng.normal(0, 0.015)),
                                      roll=float(rng.normal(0, 0.015)))
        F, R, B, L = box_faces(hx0, hx1, hy0, hy1)
        side_left = rng.random() < 0.5
        # rear wall: tall near the standing side wall, with a window hole and the 2F floor line
        hmax = float(rng.uniform(4.6, 5.6))
        peak = B.L * (0.85 if side_left else 0.15)
        win = [(B.L * 0.45 - 0.5, B.L * 0.45 + 0.5, 0.9, 2.1)]

        def rear_profile(a):
            x = (a - peak) / (0.55 * B.L)
            return 1.4 + (hmax - 1.4) * math.exp(-x * x)

        strips = _jagged_wall(B, m, v, tones, mortar, core, rng, rear_profile, openings=win)
        window(B, v, win[0], frame="bld_alu", glass=None, sill="concrete_old", kind="frame")
        # standing side wall (back part), the other side + front reduced to stubs
        S = L if side_left else R
        O = R if side_left else L
        s_back0 = 0.0 if side_left else S.L * 0.35  # S face a-range covering the rear part

        def side_profile(a):
            back = (a - 0.0) if side_left else (S.L - a)
            x = back / (0.6 * S.L)
            return 0.5 + (hmax * 0.8 - 0.5) * math.exp(-x * x)

        _jagged_wall(S, m, v, tones, mortar, core, rng, side_profile,
                     a_range=(0.0, S.L * 0.65) if side_left else (s_back0, S.L))
        _jagged_wall(O, m, v, tones, mortar, core, rng, lambda a: float(rng.uniform(0.2, 1.1)), skip=0.35,
                     wallpaper=False)
        _jagged_wall(F, m, v, tones, mortar, core, rng, lambda a: float(rng.uniform(0.15, 0.9)), skip=0.45,
                     wallpaper=False)
        # bathroom tiles left on the inside of the standing side wall
        Si = S.inner(t)
        ta = (S.L * 0.15, S.L * 0.45) if side_left else (S.L * 0.55, S.L * 0.85)
        Si.clad(((v["bld_tile_white"], 0.85), (v["bld_tile_cream"], 0.15)), v["bld_grout"], [], 0.12, 1.8,
                ta[0], ta[1], d=0.004, unit=(0.2, 0.2), joint=0.004, bond=0.0, rng=rng)
        # red demolition cross sprayed on the standing wall (no text)
        sa = S.L * (0.35 if side_left else 0.65)
        S.beam(v["safety_red"], sa - 0.6, 0.016, 0.8, sa + 0.6, 0.016, 2.0, 0.1, 0.004)
        S.beam(v["safety_red"], sa + 0.6, 0.016, 0.8, sa - 0.6, 0.017, 2.0, 0.1, 0.004)

        # 2F slab remnant hanging on the tall part of the rear wall, rebar sticking out of the broken edge
        hi_strips = [s for s in strips if s[2] >= 2.95]
        R_ = v["rebar"]
        edge_pts = []
        for a0, a1, _ in hi_strips:
            dd = float(rng.uniform(0.6, 2.2))
            B.box(m["concrete_old"], a0, a1, 2.65, 2.8, -t, -t - dd)
            for a in np.arange(a0 + 0.08, a1, 0.2):
                B.seg(R_, a, -t - dd + 0.05, 2.7, a + rng.normal(0, 0.05), -t - dd - rng.uniform(0.15, 0.6),
                      2.7 - rng.uniform(0.0, 0.4), 0.006, 4)
            edge_pts.append(((a0 + a1) / 2, dd))
        if edge_pts:
            # collapsed slab leaning from the ground up to the remnant
            ea, dd = edge_pts[len(edge_pts) // 2]
            wslab = float(rng.uniform(2.2, 3.0))
            plo = B.p(ea, -t - dd - 3.0, 0.15)
            phi = B.p(ea, -t - dd - 0.15, 2.45)
            m["concrete_old"].beam(plo, phi, wslab, 0.15, roll=float(rng.normal(0, 0.06)))
            for k in range(int(wslab / 0.2)):
                off = -wslab / 2 + 0.1 + 0.2 * k
                p = B.p(ea + off, -t - dd - 3.0, 0.12)
                v["rebar"].segment(p, (p[0] + rng.normal(0, 0.05), p[1] - rng.uniform(0.1, 0.5) * B.n[1],
                                       0.05 + rng.uniform(0, 0.3)), 0.006, segments=4)
        # column stubs with bent starter bars
        for cx, cy in ((hx0 + 0.15, hy0 + 0.15), (hx1 - 0.15, hy0 + 0.15), ((hx0 + hx1) / 2, hy0 + 0.15)):
            h = float(rng.uniform(0.4, 1.8))
            m["concrete_old"].box((0.3, 0.3, h), (cx, cy, h / 2))
            v["concrete_old"].box((0.22, 0.2, 0.12), (cx + 0.03, cy, h + 0.05), yaw=0.3, pitch=0.2)
            for dx in (-0.1, 0.1):
                for dy in (-0.1, 0.1):
                    p0 = (cx + dx, cy + dy, h)
                    p1 = (cx + dx * 1.5, cy + dy * 1.5, h + rng.uniform(0.25, 0.5))
                    p2 = (p1[0] + rng.normal(0, 0.25), p1[1] + rng.normal(0, 0.25), p1[2] + rng.uniform(-0.1, 0.25))
                    R_.segment(p0, p1, 0.009, segments=5)
                    R_.segment(p1, p2, 0.009, segments=5)
        # rubble mounds with bricks, concrete chunks, planks and pipes
        n_mounds = int(rng.integers(2, 4))
        for _ in range(n_mounds):
            cx = float(rng.uniform(hx0 + 1.2, hx1 - 1.2))
            cy = float(rng.uniform(hy0 + 0.6, hy0 + 0.6 * (hy1 - hy0)))
            rx, ry, rz = float(rng.uniform(1.0, 1.7)), float(rng.uniform(0.9, 1.4)), float(rng.uniform(0.45, 0.95))
            m["bld_rubble"].sphere(1.0, (cx, cy, 0.0), segments=14, scale=(rx, ry, rz))
            for _ in range(int(55 * rx * ry)):
                r, th = math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
                px, py = r * math.cos(th), r * math.sin(th)
                p = (cx + px * rx, cy + py * ry, rz * math.sqrt(max(0.0, 1 - r * r)) - 0.02)
                ang = dict(yaw=float(rng.uniform(0, 6.3)), pitch=float(rng.normal(0, 0.5)),
                           roll=float(rng.normal(0, 0.5)))
                kind = rng.random()
                if kind < 0.5:
                    tones[int(rng.integers(len(tones)))][0].box((0.19, 0.09, 0.057), p, **ang)
                elif kind < 0.8:
                    s = rng.uniform(0.12, 0.45, 3) * np.array([1.0, 1.0, 0.5])
                    (m if s.max() > 0.38 else v)["concrete_old"].box(tuple(s), p, **ang)
                elif kind < 0.92:
                    v["timber"].box((float(rng.uniform(0.8, 1.8)), 0.09, 0.04), p, **ang)
                else:
                    v["bld_pvc_grey"].cyl(0.04, float(rng.uniform(0.5, 1.4)), p, axis="X", **ang)
        for _ in range(50):  # scattered bricks
            p = (float(rng.uniform(-W / 2 + 0.3, W / 2 - 0.3)), float(rng.uniform(-D / 2 + 0.3, hy1 - 0.4)), 0.03)
            tones[int(rng.integers(len(tones)))][0].box((0.19, 0.09, 0.057), p, yaw=float(rng.uniform(0, 6.3)))
        # debris: door leaf, window frame leaning on the wall, hanging wires
        dpos = (float(rng.uniform(hx0 + 1.0, hx1 - 1.0)), hy0 + 0.6, 0.18)
        v["bld_steel_door"].box((0.9, 2.0, 0.04), dpos, yaw=float(rng.uniform(0, 3.1)), pitch=0.1)
        fa = B.L * (0.2 if side_left else 0.8)
        B.beam(v["bld_alu"], fa, -t - 0.5, 0.05, fa, -t - 0.05, 1.6, 0.05, 0.05)
        B.beam(v["bld_alu"], fa + 1.0, -t - 0.5, 0.05, fa + 1.0, -t - 0.05, 1.6, 0.05, 0.05)
        B.beam(v["bld_alu"], fa, -t - 0.35, 0.6, fa + 1.0, -t - 0.35, 0.6, 0.05, 0.05)
        for k in range(3):
            a = peak + rng.uniform(-1.0, 1.0)
            h = rear_profile(a)
            B.seg(v["rubber"], a, -t - 0.05, h - 0.1, a + rng.normal(0, 0.3), -t - 0.4, h - rng.uniform(1.0, 2.2),
                  0.007, 4)
        # what is left of the front lot wall
        FW = Face((-W / 2, -D / 2), (1, 0), W)
        _jagged_wall(FW, m, v, tones, mortar, core, rng, lambda a: float(rng.uniform(0.2, 1.4)), skip=0.4,
                     wallpaper=False)
    return g


# ---------------------------------------------------------------------------
# Preview
# ---------------------------------------------------------------------------


def preview(b: SiteBuilder, parent):
    old_house(b, (-21.0, 0.0), width=9.0, depth=10.0, floors=2, style=0, parent=parent)
    old_house(b, (-11.5, 0.0), width=9.5, depth=10.0, floors=3, style=1, parent=parent)
    shop_building(b, (-0.5, 0.5), width=11.0, depth=11.0, floors=3, style=0, parent=parent)
    demolished_house(b, (10.0, 0.0), width=8.5, depth=9.0, seed=3, parent=parent)
    old_house(b, (19.5, 0.0), width=9.0, depth=10.0, floors=2, style=2, parent=parent)
    shop_building(b, (-1.0, 14.0), width=10.0, depth=12.0, floors=2, style=1, parent=parent, yaw=math.pi)
    return [
        ((0.0, -34.0, 12.0), (0.0, 0.0, 3.0)),
        ((-0.5, -12.0, 2.2), (-0.5, -4.0, 3.0)),
        ((-24.0, -11.0, 3.0), (-20.0, -3.0, 3.0)),
        ((-15.0, -8.0, 13.0), (-11.5, 1.0, 7.5)),
        ((10.0, -10.0, 4.5), (10.0, 1.0, 1.5)),
        ((24.0, -10.0, 6.0), (19.5, -1.0, 3.5)),
    ]
