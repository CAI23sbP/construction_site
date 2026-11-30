"""Vehicles: parked cars, 1-ton cargo truck, ready-mix truck, dump truck, crawler excavators.

Everything is built from per-material mesh batches (one USD mesh per material and collision class), so the
vehicles carry a lot of visual detail for few prims. Local frame: x forward, y left, z up, ground at z = 0.
Main bodies, wheels and tracks collide; small details (lights, trim, mirrors, plates, rails...) do not.
Generic designs only (no brands or logos).
"""

from __future__ import annotations

import math

import numpy as np

from .builder import SiteBuilder

# ---------------------------------------------------------------------------
# Mesh helpers (operate on builder.MeshBatch objects, local frame of the batch parent)
# ---------------------------------------------------------------------------

_I3 = np.eye(3)
_O3 = np.zeros(3)


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _basis(d):
    d = _unit(d)
    a = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = _unit(np.cross(d, a))
    return d, u, np.cross(d, u)


def _grid(mb, P, closed=True, closed_u=False, caps=True, smooth=50.0):
    """Quad surface through rings ``P`` (N rings x K points). Auto-orients outward, smooth-shades faces whose
    normals differ by less than ``smooth`` degrees, and caps open ends with flat polygons (rings must be convex
    for caps)."""
    P = np.asarray(P, dtype=float)
    N, K = P.shape[:2]
    if N < 2 or K < 2:
        return
    V = P.reshape(-1, 3)
    idx = np.arange(N * K).reshape(N, K)
    nu = N if closed_u else N - 1
    nv = K if closed else K - 1
    I, J = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    I1, J1 = (I + 1) % N, (J + 1) % K
    CI = np.stack([I, I, I1, I1], -1)
    CJ = np.stack([J, J1, J1, J], -1)
    F = idx[CI, CJ]
    p = V[F]
    fn = np.cross(p[..., 2, :] - p[..., 0, :], p[..., 3, :] - p[..., 1, :])
    rc = P.mean(1)
    C = (rc[I] + rc[I1]) / 2
    flip = np.sum(fn * (p.mean(2) - C)) < 0
    if flip:
        fn = -fn
    ln = np.linalg.norm(fn, axis=-1, keepdims=True)
    fu = np.where(ln > 1e-12, fn / np.maximum(ln, 1e-12), 0.0)
    cos_t = math.cos(math.radians(smooth))
    acc = np.zeros(CI.shape + (3,))
    for di in (-1, 0):
        for dj in (-1, 0):
            fi, fj = CI + di, CJ + dj
            if closed_u:
                oki = np.ones(fi.shape, bool)
                fi = fi % N
            else:
                oki = (fi >= 0) & (fi < nu)
            if closed:
                okj = np.ones(fj.shape, bool)
                fj = fj % K
            else:
                okj = (fj >= 0) & (fj < nv)
            nb = fu[np.clip(fi, 0, nu - 1), np.clip(fj, 0, nv - 1)]
            dot = np.sum(nb * fu[:, :, None, :], -1)
            acc += nb * ((oki & okj) & (dot >= cos_t))[..., None]
    la = np.linalg.norm(acc, axis=-1, keepdims=True)
    own = np.broadcast_to(fu[:, :, None, :], acc.shape)
    nrm = np.where(la > 1e-9, acc / np.maximum(la, 1e-9), own)
    F = F.reshape(-1, 4)
    nrm = nrm.reshape(-1, 4, 3)
    if flip:
        F = F[:, ::-1]
        nrm = nrm[:, ::-1]
    faces, normals = list(F), list(nrm)
    if caps and not closed_u:
        cflags = caps if isinstance(caps, tuple) else (caps, caps)
        for flag, i, nb_i in ((cflags[0], 0, 1), (cflags[1], N - 1, N - 2)):
            if not flag:
                continue
            R = P[i]
            n = np.zeros(3)
            for k in range(K):
                n += np.cross(R[k], R[(k + 1) % K])
            if np.linalg.norm(n) < 1e-8:
                continue
            ring = list(idx[i])
            if np.dot(n, rc[i] - rc[nb_i]) < 0:
                n, ring = -n, ring[::-1]
            faces.append(np.array(ring))
            normals.append(np.tile(_unit(n), (K, 1)))
    mb._add(V, faces, normals, _I3, _O3)


def _lathe(mb, prof, p0, axis, segs=24, caps=True, closed_profile=False, smooth=50.0, phase=0.0):
    """Surface of revolution of ``prof`` [(axial offset, radius), ...] around ``axis`` through ``p0``."""
    d, u, v = _basis(axis)
    a = np.linspace(0.0, 2 * np.pi, segs, endpoint=False) + phase
    cs = np.cos(a)[:, None] * u + np.sin(a)[:, None] * v
    p0 = np.asarray(p0, dtype=float)
    P = [p0 + d * ax + r * cs for ax, r in prof]
    _grid(mb, P, closed=True, closed_u=closed_profile, caps=caps and not closed_profile, smooth=smooth)


def _prism(mb, poly, off, smooth=1.0):
    """Convex planar polygon ``poly`` (K,3) extruded by vector ``off``."""
    poly = np.asarray(poly, dtype=float)
    _grid(mb, [poly, poly + np.asarray(off, dtype=float)], closed=True, caps=True, smooth=smooth)


def _plate_on(mb, pts, out, gap=0.004, thick=0.012):
    """Thin plate over the convex quad/polygon ``pts`` lifted off a surface along the ``out`` direction."""
    pts = np.asarray(pts, dtype=float)
    n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
    n = _unit(n)
    if np.dot(n, out) < 0:
        n = -n
    _prism(mb, pts + n * gap, n * thick)


def _ribbon(mb, pts, side, up, w, t, caps=True, smooth=40.0):
    """Rectangular-section band along ``pts``: width ``w`` along ``side`` vectors, thickness ``t`` along ``up``."""
    pts, side, up = (np.asarray(a, dtype=float) for a in (pts, side, up))
    if side.ndim == 1:
        side = np.tile(side, (len(pts), 1))
    if up.ndim == 1:
        up = np.tile(up, (len(pts), 1))
    s, u = side * (w / 2), up * (t / 2)
    rings = np.stack([pts - s - u, pts + s - u, pts + s + u, pts - s + u], 1)
    _grid(mb, rings, closed=True, caps=caps, smooth=smooth)


def _tube(mb, pts, r, segs=8, caps=True):
    """Round tube through ``pts`` (parallel-transport frames, no twisting)."""
    pts = np.asarray(pts, dtype=float)
    T = np.gradient(pts, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    _, u, _ = _basis(T[0])
    a = np.linspace(0.0, 2 * np.pi, segs, endpoint=False)
    rings = []
    for p, t in zip(pts, T):
        u = _unit(u - np.dot(u, t) * t)
        v = np.cross(t, u)
        rings.append(p + r * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v))
    _grid(mb, rings, closed=True, caps=caps, smooth=60.0)


def _rrect(ha, hb, r, n=3):
    """Rounded rectangle (half sizes ha, hb, corner radius r) as CCW 2D points."""
    r = max(0.0, min(r, ha * 0.999, hb * 0.999))
    pts = []
    for cx, cy, a0 in ((ha - r, hb - r, 0.0), (-ha + r, hb - r, 90.0), (-ha + r, -hb + r, 180.0),
                       (ha - r, -hb + r, 270.0)):
        for k in range(n + 1):
            a = math.radians(a0 + 90.0 * k / n)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def _rbox(mb, size, pos, r=0.05, axis="x", yaw=0.0, n=3, taper=1.0):
    """Box whose edges parallel to ``axis`` are rounded with radius ``r``; ``taper`` scales the +axis end."""
    hx, hy, hz = (s / 2 for s in size)
    if axis == "x":
        ring2 = _rrect(hy, hz, r, n)
        mk = lambda s, a, b, k: (s * hx, a * k, b * k)  # noqa: E731
    elif axis == "y":
        ring2 = _rrect(hx, hz, r, n)
        mk = lambda s, a, b, k: (a * k, s * hy, b * k)  # noqa: E731
    else:
        ring2 = _rrect(hx, hy, r, n)
        mk = lambda s, a, b, k: (a * k, b * k, s * hz)  # noqa: E731
    rings = [np.array([mk(s, a, b, 1.0 if s < 0 else taper) for a, b in ring2]) for s in (-1.0, 1.0)]
    c, sn = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
    rings = [ring @ Rz.T + np.asarray(pos, dtype=float) for ring in rings]
    _grid(mb, rings, closed=True, caps=True, smooth=50.0)


def _body_ring(x, zb, zt, hw, rb=0.05, rs=0.09, tumble=0.03, crown=0.012):
    """Car-like cross-section at ``x``: flat bottom, rounded sill, slight tumblehome, rounded shoulder, crown."""
    h = max(zt - zb, 1e-3)
    rb, rs = min(rb, 0.3 * h), min(rs, 0.45 * h)
    ht = hw - tumble
    right = []
    for a in (-90, -45, 0):
        t = math.radians(a)
        right.append((hw - rb + rb * math.cos(t), zb + rb + rb * math.sin(t)))
    for a in (0, 30, 60, 90):
        t = math.radians(a)
        right.append((ht - rs + rs * math.cos(t), zt - rs + rs * math.sin(t)))
    right.append((0.4 * max(ht - rs, 0.0), zt + min(crown, 0.1 * h)))
    pts = right + [(-y, z) for y, z in reversed(right)]
    return np.array([(x, y, z) for y, z in pts])


def _arc_beams(mb, cx, cz, rad, a0, a1, y0, y1, t=0.02, n=8):
    """Arc of short beams in the x-z plane (wheel-arch liners, fenders), spanning y0..y1."""
    yc, w = (y0 + y1) / 2, abs(y1 - y0)
    for k in range(n):
        t0 = math.radians(a0 + (a1 - a0) * k / n)
        t1 = math.radians(a0 + (a1 - a0) * (k + 1) / n)
        p0 = (cx + rad * math.cos(t0), yc, cz + rad * math.sin(t0))
        p1 = (cx + rad * math.cos(t1), yc, cz + rad * math.sin(t1))
        mb.beam(p0, p1, w, t)


def _plate(d, x, y, z, facing=1, yellow=False, w=0.52, h=0.11):
    """Korean licence plate on a face pointing along +-x: plate + '12가 3456'-style character blocks."""
    d["veh_plate_yellow" if yellow else "veh_plate_white"].box((0.012, w, h), (x, y, z))
    xt = x + facing * 0.007
    txt = d["veh_plate_text"]
    for k, fy in enumerate((-0.40, -0.31, -0.18, -0.03, 0.07, 0.17, 0.27, 0.37)):
        if k == 2:
            continue  # gap before the hangul syllable
        cw = 0.07 * w if k != 3 else 0.09 * w
        txt.box((0.004, cw, 0.62 * h), (xt, y + fy * w * facing * -1.0, z))
    txt.box((0.004, w * 0.96, 0.006), (xt, y, z + 0.46 * h))  # thin border
    txt.box((0.004, w * 0.96, 0.006), (xt, y, z - 0.46 * h))


def _hyd(m, d, p0, p1, rb, barrel, rod="veh_chrome", eye_axis=(0.0, 1.0, 0.0), frac=0.58):
    """Hydraulic cylinder from ``p0`` (barrel end) to ``p1`` (rod end)."""
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    pm = p0 + (p1 - p0) * frac
    pr = p0 + (p1 - p0) * (frac - 0.06)
    m[barrel].segment(tuple(p0), tuple(pm), rb, segments=14)
    d[barrel].segment(tuple(pm - (pm - p0) * 0.05), tuple(pm + (p1 - p0) * 0.015), rb * 1.12, segments=14)
    d[rod].segment(tuple(pr), tuple(p1), rb * 0.52, segments=12)
    ea = np.asarray(eye_axis, dtype=float) * rb * 1.1
    for q, mat in ((p0, barrel), (p1, barrel)):
        d[mat].segment(tuple(q - ea), tuple(q + ea), rb * 0.9, segments=12)


# ---------------------------------------------------------------------------
# Wheels
# ---------------------------------------------------------------------------


def _car_wheel(m, d, x, y, r, tw, spokes=5):
    """Passenger-car wheel: profiled tyre, alloy rim with spokes, hub, brake disc."""
    side = 1.0 if y > 0 else -1.0
    ax = (0.0, side, 0.0)
    c = np.array([x, y, r])
    rr, hw = 0.66 * r, tw / 2
    prof = [(-hw + 0.015, rr), (-hw, rr + 0.035), (-hw - 0.005, 0.5 * (rr + r)), (-hw + 0.008, r - 0.03),
            (-hw + 0.035, r), (hw - 0.035, r), (hw - 0.008, r - 0.03), (hw + 0.005, 0.5 * (rr + r)),
            (hw, rr + 0.035), (hw - 0.015, rr)]
    _lathe(m["tyre"], prof, c, ax, segs=36, caps=False, smooth=60.0)
    # rim lip, dark barrel, brake disc
    _lathe(d["rim"], [(hw - 0.05, rr - 0.03), (hw - 0.012, rr - 0.025), (hw - 0.012, rr + 0.006),
                      (hw - 0.05, rr + 0.006)], c, ax, segs=32, closed_profile=True)
    _lathe(d["veh_rim_dark"], [(-hw + 0.02, rr), (-hw + 0.03, rr)], c, ax, segs=24)
    _lathe(d["veh_brake"], [(-0.02, 0.0), (-0.02, 0.72 * rr), (0.005, 0.72 * rr), (0.005, 0.0)], c, ax, segs=20)
    d["veh_rim_dark"].box((0.08, 0.05, 0.10), (x - 0.62 * rr * 0.75, y, r + 0.62 * rr * 0.55))  # caliper
    sv = np.array(ax)
    for k in range(spokes):
        for off in (-0.12, 0.12):
            th = 2 * math.pi * k / spokes + off + 0.3
            rad = np.array([math.cos(th), 0.0, math.sin(th)])
            p0 = c + sv * (hw - 0.02) + rad * 0.05
            p1 = c + sv * (hw - 0.04) + rad * (rr - 0.012)
            d["rim"].beam(tuple(p0), tuple(p1), 0.025, 0.03)
    _lathe(d["rim"], [(hw - 0.04, 0.0), (hw - 0.04, 0.065), (hw - 0.012, 0.06), (hw - 0.012, 0.0)], c, ax, segs=20)
    _lathe(d["veh_chrome"], [(hw - 0.012, 0.0), (hw - 0.012, 0.03), (hw - 0.004, 0.025), (hw - 0.004, 0.0)], c, ax,
           segs=12)


def _truck_wheel(m, d, x, y, r, tw, dual=False, disc="veh_wheel_steel"):
    """Commercial-vehicle wheel at outer-face side ``sign(y)``; ``dual`` places two tyres (y = pair centre)."""
    side = 1.0 if y > 0 else -1.0
    ax = np.array([0.0, side, 0.0])
    rr, hw = 0.56 * r, tw / 2
    centres = [y - side * (hw + 0.012), y + side * (hw + 0.012)] if dual else [y]
    prof = [(-hw + 0.015, rr), (-hw, rr + 0.04), (-hw - 0.004, 0.55 * (rr + r)), (-hw + 0.006, r - 0.035),
            (-hw + 0.03, r), (hw - 0.03, r), (hw - 0.006, r - 0.035), (hw + 0.004, 0.55 * (rr + r)),
            (hw, rr + 0.04), (hw - 0.015, rr)]
    for yc in centres:
        c = np.array([x, yc, r])
        _lathe(m["tyre"], prof, c, ax, segs=36, caps=False, smooth=60.0)
        # tread blocks hint: shallow dark grooves
        for a in (-0.3, 0.3):
            _lathe(d["veh_underbody"], [(a * tw - 0.008, r + 0.002), (a * tw + 0.008, r + 0.002)], c, ax, segs=36,
                   caps=False)
    c = np.array([x, centres[-1], r])
    face = hw - (0.06 if dual else 0.09)  # outer disc is dished
    _lathe(d[disc], [(-hw + 0.02, rr + 0.002), (face, rr + 0.002), (face, rr - 0.02), (face - 0.02, 0.0)], c, ax,
           segs=28, caps=False)
    _lathe(d[disc], [(face - 0.012, 0.0), (face - 0.012, rr - 0.015), (face + 0.004, rr - 0.015),
                     (face + 0.004, 0.0)], c, ax, segs=28)
    # hand holes, hub, nuts
    for k in range(8 if r > 0.4 else 5):
        th = 2 * math.pi * (k + 0.5) / (8 if r > 0.4 else 5)
        rad = np.array([math.cos(th), 0.0, math.sin(th)])
        p = c + rad * rr * 0.68 + ax * (face + 0.006)
        d["veh_underbody"].cyl(rr * 0.11, 0.006, tuple(p), axis="Y", segments=10)
    hub_r = rr * 0.38
    _lathe(d["veh_frame_gray"], [(face, 0.0), (face, hub_r), (face + 0.05, hub_r * 0.9), (face + 0.07, hub_r * 0.55),
                                 (face + 0.09, 0.0)], c, ax, segs=18)
    nn = 10 if r > 0.4 else 6
    for k in range(nn):
        th = 2 * math.pi * k / nn
        p = c + np.array([math.cos(th), 0.0, math.sin(th)]) * hub_r * 1.25 + ax * (face + 0.012)
        d["veh_chrome"].cyl(0.016 if r > 0.4 else 0.011, 0.025, tuple(p), axis="Y", segments=6)


# ---------------------------------------------------------------------------
# Passenger cars
# ---------------------------------------------------------------------------

_CARS = {
    "sedan": dict(
        L=4.80, W=1.85, r=0.32, tw=0.225, axles=(1.45, -1.39), tumble=0.17,
        X=(-2.40, -2.35, -2.18, -1.60, 0.0, 1.30, 2.12, 2.35, 2.40),
        ZT=(0.76, 0.90, 0.95, 0.96, 0.93, 0.90, 0.80, 0.73, 0.64),
        ZB=(0.38, 0.29, 0.24, 0.21, 0.20, 0.21, 0.24, 0.29, 0.36),
        HW=(0.86, 0.93, 0.975, 1.0, 1.0, 0.995, 0.965, 0.91, 0.83),
        GX=(-1.62, -1.30, -0.85, -0.25, 0.30, 0.80, 1.30),
        GZ=(0.0, 1.22, 1.40, 1.445, 1.42, 1.20, 0.0),
        roof=(-0.85, 0.30),
        a=(1.30, 1.18, 0.36, 0.25), b=(-0.06, -0.16), c=(-0.98, -1.58, -0.62, -0.88), d=None,
        doors=(1.05, -0.10, -1.02), handles=(0.12, -0.88), spoiler=False, rails=False, cladding=False),
    "suv": dict(
        L=4.65, W=1.90, r=0.36, tw=0.235, axles=(1.425, -1.325), tumble=0.15,
        X=(-2.325, -2.29, -2.20, -1.2, 0.0, 1.2, 1.95, 2.27, 2.325),
        ZT=(0.92, 1.03, 1.06, 1.06, 1.04, 1.01, 0.96, 0.89, 0.80),
        ZB=(0.46, 0.38, 0.33, 0.31, 0.30, 0.31, 0.33, 0.39, 0.45),
        HW=(0.88, 0.94, 0.975, 1.0, 1.0, 0.995, 0.965, 0.92, 0.85),
        GX=(-2.24, -2.16, -1.95, -0.5, 0.45, 0.95, 1.38),
        GZ=(0.0, 1.60, 1.69, 1.72, 1.70, 1.36, 0.0),
        roof=(-2.02, 0.45),
        a=(1.36, 1.24, 0.50, 0.38), b=(-0.10, -0.21), c=(-1.06, -1.17, -1.06, -1.16), d=(-1.88, -2.24, -1.86, -2.10),
        doors=(1.10, -0.16, -1.15), handles=(0.10, -0.95), spoiler=True, rails=True, cladding=True),
    "hatch": dict(
        L=4.00, W=1.75, r=0.31, tw=0.205, axles=(1.18, -1.42), tumble=0.16,
        X=(-2.0, -1.96, -1.86, -1.0, 0.0, 1.0, 1.72, 1.95, 2.0),
        ZT=(0.84, 0.94, 0.97, 0.96, 0.93, 0.89, 0.80, 0.73, 0.64),
        ZB=(0.38, 0.29, 0.24, 0.21, 0.20, 0.21, 0.24, 0.29, 0.36),
        HW=(0.86, 0.93, 0.975, 1.0, 1.0, 0.995, 0.965, 0.91, 0.83),
        GX=(-1.90, -1.80, -1.58, -0.6, 0.15, 0.62, 1.08),
        GZ=(0.0, 1.30, 1.46, 1.50, 1.48, 1.22, 0.0),
        roof=(-1.58, 0.15),
        a=(1.06, 0.95, 0.21, 0.10), b=(-0.20, -0.30), c=(-1.02, -1.86, -0.78, -1.56), d=None,
        doors=(0.95, -0.25, -1.04), handles=(-0.02, -0.92), spoiler=True, rails=False, cladding=False),
}


def car(b: SiteBuilder, pos, yaw, paint="paint_white", kind="sedan", parent=None):
    """Passenger car. ``kind``: 'sedan' | 'suv' | 'hatch'."""
    s = _CARS[kind]
    g = b.group(f"car_{kind}", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    L, W, r, tw = s["L"], s["W"], s["r"], s["tw"]
    X = np.array(s["X"])
    zt_f = lambda x: float(np.interp(x, X, s["ZT"]))  # noqa: E731
    zb_f = lambda x: float(np.interp(x, X, s["ZB"]))  # noqa: E731
    hw_f = lambda x: float(np.interp(x, X, s["HW"])) * W / 2  # noqa: E731
    ra = r + 0.055
    m = b.batches(g, "body", collide=True)
    d = b.batches(g, "detail", collide=False)

    # --- lower body with wheel-arch cut-outs -------------------------------------------------
    xs = set(np.linspace(-L / 2, L / 2, 73).round(4))
    for xa in s["axles"]:
        for sg in (-1, 1):
            xs |= {xa + sg * (ra - 0.002), xa + sg * (ra + 0.002)}
        xs |= set((xa + ra * np.cos(np.linspace(0.15, math.pi - 0.15, 9))).round(4))
    xs = sorted(x for x in xs if -L / 2 <= x <= L / 2)

    def zb_arch(x):
        z = zb_f(x)
        for xa in s["axles"]:
            dx = x - xa
            if abs(dx) < ra:
                z = max(z, r + 0.02 + math.sqrt(ra * ra - dx * dx))
        return z

    rings = [_body_ring(x, zb_arch(x), zt_f(x), hw_f(x)) for x in xs]
    _grid(m[paint], rings, smooth=48.0)
    m["veh_underbody"].box((L - 0.7, W - 0.56, 0.12), (0.0, 0.0, 0.27))
    for xa in s["axles"]:
        for sg in (-1, 1):
            _arc_beams(d["veh_underbody"], xa, r + 0.02, ra - 0.012, 8, 172, sg * (W / 2 - 0.30),
                       sg * (hw_f(xa) - 0.03), n=10)

    # --- wheels -----------------------------------------------------------------------------
    yw = W / 2 - tw / 2 - 0.035
    for xa in s["axles"]:
        for sg in (-1, 1):
            _car_wheel(m, d, xa, sg * yw, r, tw, spokes=5 if kind != "suv" else 6)

    # --- greenhouse (glass) ------------------------------------------------------------------
    GX, GZ = np.array(s["GX"]), np.array(s["GZ"], dtype=float)
    GZ[0], GZ[-1] = zt_f(GX[0]) - 0.02, zt_f(GX[-1]) - 0.02
    tg = s["tumble"]

    def gsec(x):
        zbot = zt_f(x) - 0.02
        zr = max(float(np.interp(x, GX, GZ)), zbot + 0.002)
        dz = zr - zbot
        hwb = hw_f(x) - 0.075
        hwt = hwb - tg * min(1.0, dz / 0.45)
        zc = zbot + max(dz - 0.03, 0.6 * dz)
        return zbot, zr, hwb, hwt, zc

    def G(x, t, sg=1.0, out=0.0):
        zbot, zr, hwb, hwt, zc = gsec(x)
        return np.array([x, sg * (hwb + (hwt + 0.01 - hwb) * t + out), zbot + (zc - zbot) * t])

    gxs = np.linspace(GX[0], GX[-1], 36)
    grings = []
    for x in gxs:
        zbot, zr, hwb, hwt, zc = gsec(x)
        pts = [(hwb, zbot), (hwt + 0.01, zc), (hwt - 0.04, zr), (-(hwt - 0.04), zr), (-(hwt + 0.01), zc),
               (-hwb, zbot)]
        grings.append([(x, yy, zz) for yy, zz in pts])
    _grid(m["car_glass"], grings, smooth=35.0)

    # roof panel
    rx0, rx1 = s["roof"]
    rrings = []
    for x in np.linspace(rx0 - 0.03, rx1 + 0.06, 16):
        zbot, zr, hwb, hwt, zc = gsec(x)
        rrings.append(_body_ring(x, zr - 0.035, zr + 0.012, hwt + 0.018, rb=0.01, rs=0.03, tumble=0.0,
                                 crown=0.006))
    _grid(m[paint], rrings, smooth=40.0)

    # pillars: (bottom-front x, bottom-rear x, top-front x, top-rear x)
    def pillar(spec, mat):
        bf, br, tf, tr = spec
        for sg in (-1.0, 1.0):
            pts = [G(bf, 0.0, sg), G(br, 0.0, sg), G(tr, 1.0, sg), G(tf, 1.0, sg)]
            _plate_on(d[mat], pts, (0.0, sg, 0.0), gap=0.003, thick=0.016)

    pillar(s["a"], paint)
    bf, br = s["b"]
    pillar((bf, br, bf - 0.04, br - 0.03), "veh_trim_black")
    pillar(s["c"], paint if kind != "suv" else "veh_trim_black")
    if s["d"]:
        pillar(s["d"], paint)
    # belt trim + window bottom seal
    for sg in (-1.0, 1.0):
        xb0, xb1 = s["a"][0] - 0.02, (s["d"] or s["c"])[1] + 0.02
        p0, p1 = G(xb0, 0.0, sg, 0.012), G(xb1, 0.0, sg, 0.012)
        d["veh_trim_black" if kind == "suv" else "veh_chrome"].beam(tuple(p0 + (0, 0, 0.01)),
                                                                     tuple(p1 + (0, 0, 0.01)), 0.012, 0.018)
    # wipers
    zw = zt_f(s["a"][0]) + 0.01
    for yy in (0.25, -0.35):
        d["veh_trim_black"].beam((s["a"][0] - 0.06, yy - 0.3, zw + 0.02), (s["a"][0] - 0.12, yy + 0.25, zw + 0.05),
                                 0.025, 0.012)

    # --- doors, handles, mirrors -------------------------------------------------------------
    for sg in (-1.0, 1.0):
        for xd in s["doors"]:
            z0, z1 = zb_arch(xd) + 0.07, zt_f(xd) - 0.09
            d["veh_trim_black"].box((0.006, 0.01, z1 - z0), (xd, sg * (hw_f(xd) + 0.002), (z0 + z1) / 2))
        xs0, xs1 = s["doors"][0], s["doors"][-1]
        d["veh_trim_black"].box((xs0 - xs1, 0.01, 0.006), ((xs0 + xs1) / 2, sg * (W / 2 + 0.002), zb_f(0) + 0.075))
        for xh in s["handles"]:
            d["veh_chrome" if kind == "sedan" else paint].box((0.14, 0.022, 0.03),
                                                              (xh, sg * (hw_f(xh) + 0.01), zt_f(xh) - 0.14))
            d["veh_trim_black"].box((0.15, 0.012, 0.04), (xh, sg * (hw_f(xh) + 0.001), zt_f(xh) - 0.14))
        xm = s["a"][0] - 0.12
        zm = zt_f(xm) + 0.10
        d[paint].sphere(0.1, (xm, sg * (hw_f(xm) + 0.11), zm), segments=12, scale=(0.75, 1.1, 0.62))
        d["veh_trim_black"].box((0.10, 0.07, 0.04), (xm + 0.01, sg * (hw_f(xm) + 0.025), zm - 0.05))
        d["veh_mirror"].box((0.01, 0.17, 0.09), (xm - 0.072, sg * (hw_f(xm) + 0.115), zm))
        d["veh_indicator"].box((0.03, 0.08, 0.01), (xm + 0.035, sg * (hw_f(xm) + 0.15), zm - 0.05))
        # side indicator repeater on front wing
        d["veh_indicator"].box((0.05, 0.006, 0.02), (s["axles"][0] + 0.55, sg * (hw_f(s["axles"][0] + 0.55) + 0.003),
                                                      zt_f(s["axles"][0] + 0.55) - 0.1))

    # --- front --------------------------------------------------------------------------------
    xf = L / 2
    zfb, zft, hwf = zb_f(xf), zt_f(xf), hw_f(xf)
    xh = xf - 0.035
    zh = zt_f(xf - 0.03) - 0.045
    for sg in (-1.0, 1.0):
        yh = sg * (hwf - 0.21)
        d["veh_trim_black"].box((0.05, 0.36, 0.075), (xh - 0.012, yh, zh - 0.006), yaw=sg * 0.30, pitch=0.55)
        d["headlight"].box((0.06, 0.32, 0.065), (xh, yh - sg * 0.008, zh), yaw=sg * 0.30, pitch=0.55)
        d["veh_chrome"].box((0.06, 0.06, 0.05), (xh + 0.006, yh - sg * 0.10, zh), yaw=sg * 0.30, pitch=0.55)
        d["veh_indicator"].box((0.06, 0.07, 0.035), (xh - 0.085, sg * (hw_f(xh - 0.085) - 0.035), zh + 0.01),
                               yaw=sg * 0.95, pitch=0.3)
        d["headlight"].box((0.02, 0.08, 0.04), (xf + 0.004, sg * (hwf - 0.14), zfb + 0.08))  # fog lamp
    zg = zfb + (zft - zfb) * 0.62
    d["veh_trim_black"].box((0.03, 0.80 if kind != "suv" else 0.95, 0.13 if kind != "suv" else 0.20),
                            (xf + 0.002, 0.0, zg))
    for k in range(3):
        d["veh_chrome"].box((0.012, 0.78 if kind != "suv" else 0.93, 0.012),
                            (xf + 0.018, 0.0, zg - 0.04 + 0.04 * k))
    d["veh_trim_black"].box((0.08, hwf * 1.5, 0.07), (xf - 0.03, 0.0, zfb + 0.03))  # lower intake / lip
    _plate(d, xf + 0.01, 0.0, zfb + 0.085, facing=1)
    # hood centre crease highlight
    d["veh_trim_black"].box((0.012, 0.012, 0.012), (xf - 0.02, 0.0, zft - 0.02))

    # --- rear ---------------------------------------------------------------------------------
    xr = -L / 2
    zrb, zrt, hwr = zb_f(xr), zt_f(xr), hw_f(xr)
    xt = xr + 0.06
    for sg in (-1.0, 1.0):
        yt = sg * (hw_f(xt) - 0.20)
        d["taillight"].box((0.12, 0.40, 0.09), (xt, yt, zt_f(xt) - 0.07), yaw=-sg * 0.35)
        d["veh_reverse_lens"].box((0.12, 0.10, 0.03), (xt - 0.005, sg * (hw_f(xt) - 0.32), zt_f(xt) - 0.12),
                                  yaw=-sg * 0.35)
        d["taillight"].box((0.02, 0.10, 0.025), (xr - 0.004, sg * (hwr - 0.12), zrb + 0.07))  # reflector
    if kind != "suv":
        d["taillight"].box((0.02, hwr * 1.1, 0.025), (xr - 0.003, 0.0, zrt - 0.06))
    _plate(d, xr - 0.008, 0.0, zrb + (zrt - zrb) * 0.42, facing=-1)
    d["veh_trim_black"].box((0.08, hwr * 1.4, 0.07), (xr + 0.03, 0.0, zrb + 0.025))  # diffuser
    if kind == "sedan":
        for yy in (-0.45, -0.58):
            d["veh_chrome"].cyl(0.035, 0.12, (xr + 0.03, yy, zrb - 0.03), axis="X", segments=12)
    else:
        d["veh_chrome"].cyl(0.03, 0.12, (xr + 0.03, -0.5, zrb - 0.03), axis="X", segments=12)

    # --- kind-specific extras ------------------------------------------------------------------
    zroof = float(np.interp(-0.2, GX, GZ))
    if s["spoiler"]:
        x0 = s["roof"][0] - 0.02
        zs = float(np.interp(x0, GX, GZ))
        d[paint].box((0.22, 2 * (gsec(x0)[3] + 0.0), 0.035), (x0 - 0.06, 0.0, zs + 0.01), pitch=0.12)
        d["veh_trim_black"].beam((GX[0] + 0.12, -0.25, GZ[0] + 0.25), (GX[0] + 0.03, 0.25, GZ[0] + 0.30), 0.02, 0.012)
    if s["rails"]:
        for sg in (-1.0, 1.0):
            yr = sg * (gsec(-0.5)[3] - 0.07)
            d["veh_alu"].beam((rx0 + 0.05, yr, zroof + 0.065), (rx1 - 0.05, yr, zroof + 0.065), 0.035, 0.025)
            for xx in (rx0 + 0.08, (rx0 + rx1) / 2, rx1 - 0.08):
                d["veh_trim_black"].box((0.08, 0.035, 0.06), (xx, yr, zroof + 0.03))
        d["veh_trim_black"].sphere(0.1, (rx0 + 0.12, 0.0, zroof + 0.02), segments=10, scale=(1.2, 0.35, 0.45))
    else:
        d["veh_trim_black"].sphere(0.1, (rx0 + 0.15, 0.0, zroof + 0.0), segments=10, scale=(1.0, 0.3, 0.4))
    if s["cladding"]:
        for xa in s["axles"]:
            for sg in (-1.0, 1.0):
                _arc_beams(d["veh_trim_black"], xa, r + 0.02, ra + 0.03, 0, 180, sg * (hw_f(xa) - 0.06),
                           sg * (hw_f(xa) + 0.015), t=0.06, n=12)
        for sg in (-1.0, 1.0):
            xa0, xa1 = s["axles"][1] + ra + 0.05, s["axles"][0] - ra - 0.05
            d["veh_trim_black"].box((xa0 - xa1, 0.03, 0.10), ((xa0 + xa1) / 2, sg * (W / 2 + 0.005), zb_f(0) + 0.05))
        d["veh_trim_black"].box((0.06, W * 0.7, 0.10), (xf + 0.0, 0.0, zfb + 0.03))
        d["veh_alu"].box((0.04, W * 0.4, 0.03), (xf + 0.02, 0.0, zfb + 0.0))
    m.build()
    d.build()
    return g


# ---------------------------------------------------------------------------
# 1-ton cargo truck
# ---------------------------------------------------------------------------


def small_truck(b: SiteBuilder, pos, yaw, parent=None, load=True, paint="paint_white"):
    """1-ton semi-cab-over cargo truck with a drop-side bed and dual small rear wheels."""
    g = b.group("small_truck", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    m = b.batches(g, "body", collide=True)
    d = b.batches(g, "detail", collide=False)
    W = 1.74
    xa_f, xa_r, rf, rr = 1.62, -1.0, 0.33, 0.29
    # --- cab ---------------------------------------------------------------------------------
    X = (0.98, 1.02, 2.10, 2.16, 2.44, 2.52, 2.57)
    ZT = (1.93, 1.97, 1.97, 1.95, 1.33, 1.22, 1.10)
    ZB = (0.62, 0.60, 0.60, 0.60, 0.60, 0.62, 0.66)
    HW = (0.85, 0.87, 0.87, 0.87, 0.865, 0.85, 0.82)
    ra = rf + 0.06
    xs = set(np.linspace(X[0], X[-1], 40).round(4))
    xs |= {xa_f - ra + 0.002, xa_f - ra - 0.002, xa_f + ra - 0.002, xa_f + ra + 0.002}
    xs |= set((xa_f + ra * np.cos(np.linspace(0.15, math.pi - 0.15, 9))).round(4))
    xs = sorted(x for x in xs if X[0] <= x <= X[-1])

    def zb_c(x):
        z = float(np.interp(x, X, ZB))
        dx = x - xa_f
        if abs(dx) < ra:
            z = max(z, rf + 0.02 + math.sqrt(ra * ra - dx * dx))
        return z

    zt_c = lambda x: float(np.interp(x, X, ZT))  # noqa: E731
    hw_c = lambda x: float(np.interp(x, X, HW))  # noqa: E731
    tum = 0.05
    _grid(m[paint], [_body_ring(x, zb_c(x), zt_c(x), hw_c(x), rb=0.05, rs=0.12, tumble=tum, crown=0.015)
                     for x in xs], smooth=45.0)
    m["veh_underbody"].box((1.45, W - 0.5, 0.25), (1.75, 0.0, 0.62))
    for sg in (-1, 1):
        _arc_beams(d["veh_underbody"], xa_f, rf + 0.02, ra - 0.012, 5, 175, sg * 0.55, sg * 0.84, n=10)

    def side_y(x, z):
        hw, zb, zt = hw_c(x), zb_c(x), zt_c(x)
        z0, z1 = zb + 0.05, zt - 0.12
        return hw - tum * min(1.0, max(0.0, (z - z0) / max(z1 - z0, 1e-3)))

    # windshield on the sloped front
    p_lo, p_hi = np.array([2.44, 1.33]), np.array([2.16, 1.95])
    nrm = _unit([p_hi[1] - p_lo[1], 0.0, p_lo[0] - p_hi[0]])

    def ws(t, yy):
        q = p_lo + (p_hi - p_lo) * t
        return np.array([q[0], yy, q[1]])

    _plate_on(d["veh_trim_black"], [ws(0.03, -0.80), ws(0.03, 0.80), ws(0.97, 0.76), ws(0.97, -0.76)], nrm, 0.002,
              0.008)
    _plate_on(d["car_glass"], [ws(0.07, -0.76), ws(0.07, 0.76), ws(0.93, 0.72), ws(0.93, -0.72)], nrm, 0.008, 0.008)
    for yy in (0.3, -0.4):
        d["veh_trim_black"].beam(tuple(ws(0.09, yy - 0.3) + nrm * 0.02), tuple(ws(0.30, yy + 0.2) + nrm * 0.02),
                                 0.02, 0.012)
    # side windows (door glass + small rear quarter glass)
    for sg in (-1.0, 1.0):
        def sp(x, z, o=0.006):
            return np.array([x, sg * (side_y(x, z) + o), z])
        xfr = lambda z: 2.44 - (2.44 - 2.16) * (z - 1.33) / (1.95 - 1.33) - 0.06  # noqa: E731
        _plate_on(d["car_glass"], [sp(1.52, 1.27), sp(xfr(1.27), 1.27), sp(xfr(1.86), 1.86), sp(1.52, 1.86)],
                  (0, sg, 0), 0.004, 0.008)
        _plate_on(d["car_glass"], [sp(1.08, 1.30), sp(1.40, 1.30), sp(1.40, 1.84), sp(1.08, 1.84)], (0, sg, 0),
                  0.004, 0.008)
        d["veh_trim_black"].box((0.02, 0.012, 0.95), (1.46, sg * (side_y(1.46, 1.3) + 0.004), 1.32))  # door seam
        d["veh_trim_black"].box((0.02, 0.012, 0.6), (2.40, sg * (side_y(2.40, 0.9) + 0.004), 0.95))
        d["veh_trim_black"].box((0.13, 0.025, 0.035), (1.58, sg * (side_y(1.58, 1.15) + 0.012), 1.15))  # handle
        # mirror on an arm from the A-pillar
        base = np.array([2.20, sg * 0.83, 1.55])
        tip = np.array([2.30, sg * 1.02, 1.62])
        _tube(d["veh_trim_black"], [base, base + (0.08, sg * 0.1, 0.12), tip], 0.012, segs=6)
        d["veh_trim_black"].box((0.06, 0.13, 0.25), (2.30, sg * 1.03, 1.48))
        d["veh_mirror"].box((0.01, 0.11, 0.22), (2.267, sg * 1.03, 1.48))
        # front corner: headlight, indicator, step
        d["headlight"].box((0.08, 0.30, 0.17), (2.53, sg * 0.62, 0.98), yaw=sg * 0.28)
        d["veh_trim_black"].box((0.08, 0.32, 0.19), (2.525, sg * 0.62, 0.98), yaw=sg * 0.28)
        d["veh_indicator"].box((0.06, 0.16, 0.06), (2.53, sg * 0.62, 0.845), yaw=sg * 0.28)
        m["veh_underbody"].box((0.30, 0.22, 0.04), (2.20, sg * 0.70, 0.40))
        d["veh_indicator"].box((0.04, 0.006, 0.025), (2.30, sg * (hw_c(2.3) + 0.003), 0.95))
    d["car_glass"].box((0.01, 1.0, 0.36), (0.972, 0.0, 1.58))
    # grille, bumper, plate
    d["veh_trim_black"].box((0.02, 0.86, 0.20), (2.575, 0.0, 0.97))
    for k in range(4):
        d["veh_frame_gray"].box((0.012, 0.84, 0.012), (2.588, 0.0, 0.90 + 0.045 * k))
    _rbox(m["veh_trim_black"], (0.16, 1.78, 0.24), (2.57, 0.0, 0.56), r=0.05, axis="y")
    _plate(d, 2.655, 0.0, 0.55, facing=1)
    d["headlight"].box((0.02, 0.10, 0.05), (2.652, 0.62, 0.52))
    d["headlight"].box((0.02, 0.10, 0.05), (2.652, -0.62, 0.52))
    # cab roof drip rails & marker
    for sg in (-1.0, 1.0):
        d[paint].box((1.05, 0.03, 0.03), (1.58, sg * (0.87 - tum - 0.09), 1.97))

    # --- chassis -----------------------------------------------------------------------------
    for sg in (-1.0, 1.0):
        m["veh_frame_gray"].box((4.4, 0.07, 0.16), (-0.12, sg * 0.40, 0.55))
    for x in (-2.25, -1.55, -0.45, 0.4, 1.0):
        d["veh_frame_gray"].box((0.06, 0.74, 0.10), (x, 0.0, 0.55))
    d["veh_frame_gray"].segment((xa_r, -0.62, rr), (xa_r, 0.62, rr), 0.06)  # rear axle
    d["veh_frame_gray"].sphere(0.14, (xa_r, 0.0, rr), segments=12, scale=(1.0, 0.8, 0.9))
    d["veh_frame_gray"].segment((xa_r + 0.1, 0.0, rr + 0.02), (1.1, 0.0, 0.45), 0.04)  # propeller shaft
    for sg in (-1.0, 1.0):
        d["veh_frame_gray"].beam((xa_r - 0.6, sg * 0.40, 0.45), (xa_r + 0.6, sg * 0.40, 0.45), 0.06, 0.04)  # spring
    # fuel tank (left), spare tyre (under rear), rear bumper and lights
    _rbox(m["veh_alu"], (0.70, 0.26, 0.26), (0.20, 0.62, 0.47), r=0.08, axis="x")
    d["veh_trim_black"].cyl(0.04, 0.03, (0.40, 0.76, 0.56), axis="Y", segments=10)
    _lathe(d["tyre"], [(-0.07, 0.2), (-0.07, 0.27), (0.07, 0.27), (0.07, 0.2)], (-2.05, 0.0, 0.38), (0, 0, 1),
           segs=20, closed_profile=True)
    m["veh_trim_black"].box((0.08, 1.60, 0.10), (-2.42, 0.0, 0.42))
    for sg in (-1.0, 1.0):
        d["veh_trim_black"].box((0.06, 0.34, 0.14), (-2.45, sg * 0.66, 0.66))
        d["taillight"].box((0.02, 0.14, 0.12), (-2.485, sg * 0.73, 0.66))
        d["veh_indicator"].box((0.02, 0.08, 0.12), (-2.485, sg * 0.61, 0.66))
        d["veh_reverse_lens"].box((0.02, 0.06, 0.12), (-2.485, sg * 0.53, 0.66))
    _plate(d, -2.49, 0.0, 0.64, facing=-1)

    # --- wheels & mudguards ------------------------------------------------------------------
    for sg in (-1.0, 1.0):
        _truck_wheel(m, d, xa_f, sg * 0.73, rf, 0.195)
        _truck_wheel(m, d, xa_r, sg * 0.665, rr, 0.145, dual=True)
        _arc_beams(d["veh_trim_black"], xa_r, rr, rr + 0.07, 10, 170, sg * 0.50, sg * 0.84, t=0.012, n=10)
        d["rubber"].box((0.01, 0.30, 0.22), (xa_r - 0.40, sg * 0.68, 0.24))

    # --- cargo bed ---------------------------------------------------------------------------
    bx0, bx1, zf = -2.52, 0.88, 0.84
    blen, bxc = bx1 - bx0, (bx0 + bx1) / 2
    m["veh_alu"].box((blen, W, 0.05), (bxc, 0.0, zf - 0.025))
    for x in np.linspace(bx0 + 0.15, bx1 - 0.15, 7):
        d["veh_frame_gray"].box((0.05, W - 0.04, 0.08), (x, 0.0, zf - 0.09))
    for sg in (-1.0, 1.0):
        d["veh_frame_gray"].box((blen, 0.06, 0.10), (bxc, sg * (W / 2 - 0.03), zf - 0.08))
    gh = 0.36
    zg = zf + gh / 2

    def gate(size, pos, along):
        m["veh_alu"].box(size, pos)
        lx, ly = (size[0], 0.0) if along == "x" else (0.0, size[1])
        for zz in (zf + 0.12, zf + 0.24):
            d["veh_alu"].box((lx or 0.02, ly or 0.02, 0.025), (pos[0] + (0.0 if along == "x" else
                             math.copysign(0.02, pos[0] - bxc)), pos[1] + (math.copysign(0.02, pos[1])
                             if along == "x" else 0.0), zz))
        d["veh_alu"].box((lx or 0.06, ly or 0.06, 0.045), (pos[0], pos[1], zf + gh - 0.02))

    for sg in (-1.0, 1.0):
        gate((blen, 0.035, gh), (bxc, sg * (W / 2 - 0.018), zg), "x")
        for x in (bx0 + 0.05, bxc, bx1 - 0.05):
            d["veh_frame_gray"].box((0.05, 0.05, gh + 0.02), (x, sg * (W / 2 - 0.01), zg))  # stakes
        for x in np.linspace(bx0 + 0.4, bx1 - 0.4, 4):
            d["veh_frame_gray"].cyl(0.018, 0.10, (x, sg * (W / 2 + 0.005), zf + 0.01), axis="X", segments=8)
        for x in (bx0 + 0.25, bx1 - 0.25):
            d["veh_chrome"].box((0.08, 0.02, 0.05), (x, sg * (W / 2 + 0.008), zf + gh - 0.05))  # latch
    gate((0.035, W, gh), (bx0 + 0.018, 0.0, zg), "y")
    # headboard + protector frame behind the cab
    m["veh_alu"].box((0.04, W, gh + 0.04), (bx1, 0.0, zg + 0.02))
    for sg in (-1.0, 1.0):
        m["steel_pipe"].segment((bx1 + 0.02, sg * 0.84, zf), (bx1 + 0.02, sg * 0.84, 1.66), 0.025)
    d["steel_pipe"].segment((bx1 + 0.02, -0.84, 1.66), (bx1 + 0.02, 0.84, 1.66), 0.025)
    d["steel_pipe"].segment((bx1 + 0.02, -0.84, 1.42), (bx1 + 0.02, 0.84, 1.42), 0.018)
    for yy in np.linspace(-0.6, 0.6, 7):
        d["steel_pipe"].segment((bx1 + 0.02, yy, zf + gh), (bx1 + 0.02, yy, 1.66), 0.012)

    if load:
        rng = np.random.default_rng(7)
        for i in range(4):
            for j in range(3):
                for k in range(2 if i < 3 else 1):
                    x = bx1 - 0.40 - 0.46 * i + rng.uniform(-0.02, 0.02)
                    y = -0.52 + 0.52 * j + rng.uniform(-0.02, 0.02)
                    _rbox(m["cement_bag"], (0.42, 0.50, 0.11), (x, y, zf + 0.058 + 0.112 * k), r=0.045, axis="y",
                          yaw=float(rng.uniform(-0.1, 0.1)), taper=0.94)
        for k in range(5):
            m["euroform"].box((0.60, 1.20, 0.065), (-2.05, 0.0, zf + 0.035 + 0.068 * k))
            d["plywood"].box((0.57, 1.17, 0.002), (-2.05, 0.0, zf + 0.069 + 0.068 * k))
        for k in range(4):
            d["steel_pipe"].segment((-0.55, -0.70 + 0.04 * k, zf + 0.03), (-2.45, -0.70 + 0.04 * k, zf + 0.03), 0.024)
    m.build()
    d.build()
    return g


# ---------------------------------------------------------------------------
# Heavy trucks (shared cab-over cab and chassis parts)
# ---------------------------------------------------------------------------


def _heavy_cab(m, d, xr, xf, W, zb, zr, xa, ra, paint):
    """Flat-front cab-over cab of a heavy Korean construction truck (front axle at ``xa`` under the cab)."""
    X = (xr, xr + 0.05, xf - 0.30, xf - 0.21, xf - 0.05, xf - 0.015, xf)
    ZT = (zr - 0.05, zr, zr, zr - 0.07, 2.02, 1.96, 1.90)
    ZB = (zb + 0.04, zb, zb, zb, zb, zb + 0.02, zb + 0.06)
    HW = tuple(f * W / 2 for f in (0.985, 1.0, 1.0, 1.0, 0.99, 0.975, 0.95))
    tum, rs, rb = 0.07, 0.15, 0.06
    xs = np.linspace(xr, xf, 30)
    zt_c = lambda x: float(np.interp(x, X, ZT))  # noqa: E731
    zb_c = lambda x: float(np.interp(x, X, ZB))  # noqa: E731
    hw_c = lambda x: float(np.interp(x, X, HW))  # noqa: E731
    _grid(m[paint], [_body_ring(x, zb_c(x), zt_c(x), hw_c(x), rb=rb, rs=rs, tumble=tum, crown=0.02) for x in xs],
          smooth=45.0)
    m["veh_underbody"].box((xf - xr - 0.4, W - 0.9, zb - 0.45), ((xf + xr) / 2, 0.0, (zb + 0.45) / 2 + 0.05))

    def side_y(x, z):
        z0, z1 = zb_c(x) + rb, zt_c(x) - rs
        return hw_c(x) - tum * min(1.0, max(0.0, (z - z0) / max(z1 - z0, 1e-3)))

    # windshield
    p_lo, p_hi = np.array([xf - 0.05, 2.02]), np.array([xf - 0.21, zr - 0.07])
    nrm = _unit([p_hi[1] - p_lo[1], 0.0, p_lo[0] - p_hi[0]])

    def ws(t, yy):
        q = p_lo + (p_hi - p_lo) * t
        return np.array([q[0], yy, q[1]])

    hy = W / 2 - 0.16
    _plate_on(d["veh_trim_black"], [ws(0.02, -hy - 0.05), ws(0.02, hy + 0.05), ws(0.98, hy), ws(0.98, -hy)], nrm,
              0.002, 0.008)
    _plate_on(d["car_glass"], [ws(0.06, -hy), ws(0.06, hy), ws(0.94, hy - 0.04), ws(0.94, -hy + 0.04)], nrm, 0.008,
              0.008)
    for yy in (0.45, -0.55):
        d["veh_trim_black"].beam(tuple(ws(0.08, yy - 0.45) + nrm * 0.02), tuple(ws(0.35, yy + 0.3) + nrm * 0.02),
                                 0.025, 0.015)
    # sun visor + roof marker lamps
    d["veh_trim_black"].box((0.34, W - 0.12, 0.03), (xf - 0.12, 0.0, zr + 0.0), pitch=0.18)
    for yy in np.linspace(-0.7, 0.7, 5):
        d["veh_indicator"].box((0.05, 0.12, 0.05), (xf - 0.02, yy, zr + 0.02))
    # grille, bumper, lamps, plate
    gw = W - 0.7
    d["veh_trim_black"].box((0.02, gw, 0.50), (xf + 0.004, 0.0, 1.62))
    for k in range(6):
        d["veh_frame_gray"].box((0.02, gw - 0.04, 0.03), (xf + 0.014, 0.0, 1.42 + 0.08 * k))
    d["veh_trim_black"].box((0.02, gw * 0.7, 0.10), (xf + 0.004, 0.0, 1.95))
    zbmp = zb - 0.12
    _rbox(m["veh_frame_gray"], (0.20, W, 0.36), (xf + 0.06, 0.0, zbmp), r=0.05, axis="y")
    for sg in (-1.0, 1.0):
        d["headlight"].box((0.04, 0.36, 0.15), (xf + 0.16, sg * (W / 2 - 0.30), zbmp + 0.06))
        d["veh_trim_black"].box((0.03, 0.40, 0.19), (xf + 0.148, sg * (W / 2 - 0.30), zbmp + 0.06))
        d["veh_indicator"].box((0.04, 0.14, 0.12), (xf + 0.16, sg * (W / 2 - 0.06), zbmp + 0.06))
        d["headlight"].box((0.03, 0.12, 0.06), (xf + 0.16, sg * (W / 2 - 0.30), zbmp - 0.10))
    _plate(d, xf + 0.17, 0.0, zbmp - 0.04, facing=1, yellow=True)
    d["veh_trim_black"].box((0.06, 0.30, 0.10), (xf + 0.16, 0.0, zbmp + 0.10))  # tow-hook recess
    for sg in (-1.0, 1.0):
        # side glass, door seams, handles, grab rail
        def sp(x, z, o=0.006):
            return np.array([x, sg * (side_y(x, z) + o), z])
        xfr = lambda z: (xf - 0.05) - 0.16 * (z - 2.02) / (zr - 0.07 - 2.02) - 0.08  # noqa: E731
        _plate_on(d["car_glass"], [sp(xf - 1.10, 2.0), sp(xfr(2.0), 2.0), sp(xfr(zr - 0.25), zr - 0.25),
                                   sp(xf - 1.10, zr - 0.25)], (0, sg, 0), 0.004, 0.008)
        _plate_on(d["car_glass"], [sp(xr + 0.12, 2.2), sp(xr + 0.42, 2.2), sp(xr + 0.42, zr - 0.3),
                                   sp(xr + 0.12, zr - 0.3)], (0, sg, 0), 0.004, 0.008)
        for xx in (xf - 1.18, xf - 0.06):
            d["veh_trim_black"].box((0.015, 0.012, zr - zb - 0.35), (xx, sg * (side_y(xx, 1.8) + 0.004),
                                                                        (zr + zb) / 2 - 0.1))
        d["veh_trim_black"].box((0.16, 0.025, 0.04), (xf - 1.02, sg * (side_y(xf - 1.0, 1.85) + 0.012), 1.85))
        d["veh_chrome"].segment((xf - 1.24, sg * (W / 2 + 0.01), 1.35), (xf - 1.24, sg * (W / 2 + 0.01), 2.4), 0.016)
        # mirrors on arms
        base = np.array([xf - 0.28, sg * (W / 2 - 0.05), zr - 0.3])
        _tube(d["veh_trim_black"], [base, base + (0.05, sg * 0.18, 0.05), base + (0.12, sg * 0.30, 0.0)], 0.018,
              segs=6)
        mx, my = xf - 0.16, sg * (W / 2 + 0.30)
        d["veh_trim_black"].box((0.07, 0.24, 0.42), (mx, my, zr - 0.62))
        d["veh_mirror"].box((0.012, 0.21, 0.38), (mx - 0.04, my, zr - 0.62))
        d["veh_trim_black"].box((0.07, 0.20, 0.20), (mx, my, zr - 1.0))
        d["veh_mirror"].box((0.012, 0.17, 0.17), (mx - 0.04, my, zr - 1.0))
        d["veh_trim_black"].segment((mx, my, zr - 0.40), (mx, my, zr - 1.12), 0.012)
        # steps ahead of the front wheel + front mudguard
        sx0, sx1 = xa + ra + 0.04, xf - 0.04
        for zz in (zb - 0.52, zb - 0.22):
            m["veh_trim_black"].box((sx1 - sx0, 0.26, 0.04), ((sx0 + sx1) / 2, sg * (W / 2 - 0.15), zz))
        d["veh_trim_black"].box((0.03, 0.26, 0.62), (sx0, sg * (W / 2 - 0.15), zb - 0.36))
        _arc_beams(d["veh_trim_black"], xa, ra - 0.08, ra + 0.0, 20, 160, sg * (W / 2 - 0.42), sg * (W / 2 - 0.02),
                   t=0.02, n=10)
        d["rubber"].box((0.012, 0.38, 0.40), (xa - ra + 0.02, sg * (W / 2 - 0.22), 0.55))
        d["veh_indicator"].box((0.06, 0.008, 0.035), (xf - 0.35, sg * (hw_c(xf - 0.35) + 0.003), zb + 0.12))
    d["car_glass"].box((0.012, 0.9, 0.35), (xr - 0.004, 0.0, zr - 0.55))
    # front curb-view mirror above the windshield (passenger side)
    d["veh_trim_black"].segment((xf - 0.25, -W / 2 + 0.15, zr + 0.0), (xf + 0.12, -W / 2 + 0.30, zr - 0.05), 0.012)
    d["veh_trim_black"].box((0.18, 0.16, 0.12), (xf + 0.14, -W / 2 + 0.30, zr - 0.12), pitch=0.5)


def _heavy_chassis(m, d, x0, x1, zr0, zr1, axles, r, W):
    """Ladder frame rails, axles, fuel/air tanks, battery box, side guards (between front axle and rear axles)."""
    for sg in (-1.0, 1.0):
        m["veh_frame_gray"].box((x1 - x0, 0.09, zr1 - zr0), ((x0 + x1) / 2, sg * 0.43, (zr0 + zr1) / 2))
        d["veh_frame_gray"].box((x1 - x0, 0.06, 0.012), ((x0 + x1) / 2, sg * 0.40, zr1 - 0.006))
    for x in np.linspace(x0 + 0.2, x1 - 0.3, 7):
        d["veh_frame_gray"].box((0.10, 0.80, 0.16), (x, 0.0, (zr0 + zr1) / 2))
    for xa in axles:
        d["veh_frame_gray"].segment((xa, -0.85, r), (xa, 0.85, r), 0.08, segments=10)
        for sg in (-1.0, 1.0):
            d["veh_frame_gray"].beam((xa - 0.55, sg * 0.43, zr0 - 0.08), (xa + 0.55, sg * 0.43, zr0 - 0.08), 0.09,
                                     0.10)  # leaf spring pack
    for xa in axles[1:]:
        d["veh_frame_gray"].sphere(0.24, (xa, 0.0, r), segments=12, scale=(1.0, 0.75, 0.9))  # diff housing
    d["veh_frame_gray"].segment((axles[1], 0.0, r + 0.05), (axles[0] - 0.8, 0.0, r + 0.25), 0.05)


def _rear_end(m, d, x, W, z):
    """Rear underrun bar (red/white), lamps, yellow plate, mudflaps hanging from cross member."""
    m["veh_frame_gray"].box((0.10, W - 0.2, 0.14), (x, 0.0, z))
    for k in range(8):
        yy = -W / 2 + 0.1 + (W - 0.2) * (k + 0.5) / 8
        d["safety_red" if k % 2 == 0 else "safety_white"].box((0.012, (W - 0.2) / 8, 0.12), (x - 0.056, yy, z))
    for sg in (-1.0, 1.0):
        d["veh_trim_black"].box((0.08, 0.50, 0.16), (x + 0.02, sg * (W / 2 - 0.35), z + 0.2))
        d["taillight"].box((0.02, 0.16, 0.12), (x - 0.025, sg * (W / 2 - 0.20), z + 0.2))
        d["veh_indicator"].box((0.02, 0.12, 0.12), (x - 0.025, sg * (W / 2 - 0.36), z + 0.2))
        d["veh_reverse_lens"].box((0.02, 0.10, 0.12), (x - 0.025, sg * (W / 2 - 0.50), z + 0.2))
    _plate(d, x - 0.02, 0.0, z + 0.24, facing=-1, yellow=True, w=0.44, h=0.22)


def _side_tanks(m, d, x0, x1, W, zc):
    """Aluminium fuel tank (left), battery box + air tanks (right), white side guards below."""
    _rbox(m["veh_alu"], (x1 - x0 - 0.35, 0.55, 0.55), ((x0 + x1) / 2 + 0.1, W / 2 - 0.42, zc), r=0.12, axis="x")
    for xx in ((x0 + x1) / 2 - 0.25, (x0 + x1) / 2 + 0.45):
        d["veh_trim_black"].box((0.04, 0.60, 0.60), (xx, W / 2 - 0.42, zc))
    d["veh_trim_black"].cyl(0.06, 0.05, ((x0 + x1) / 2 + 0.7, W / 2 - 0.42, zc + 0.30), segments=12)
    m["veh_trim_black"].box((0.65, 0.45, 0.45), (x1 - 0.55, -W / 2 + 0.38, zc))
    d["veh_frame_gray"].box((0.68, 0.40, 0.04), (x1 - 0.55, -W / 2 + 0.38, zc + 0.245))
    for zz in (zc - 0.15, zc + 0.1):
        m["veh_frame_gray"].cyl(0.11, 0.85, (x0 + 0.70, -W / 2 + 0.40, zz), axis="X", segments=14)
    for sg in (-1.0, 1.0):
        for zz in (0.50, 0.78):
            d["paint_white"].box((x1 - x0, 0.03, 0.09), ((x0 + x1) / 2, sg * (W / 2 - 0.04), zz))
        for xx in (x0 + 0.1, x1 - 0.1):
            d["veh_frame_gray"].box((0.05, 0.05, 0.45), (xx, sg * (W / 2 - 0.07), 0.72))


# ---------------------------------------------------------------------------
# Ready-mix concrete truck
# ---------------------------------------------------------------------------


def mixer_truck(b: SiteBuilder, pos, yaw, parent=None, cab_paint="paint_white", drum_paint="veh_drum_orange"):
    """Ready-mix concrete truck (6x4, ~6 m3 inclined drum with painted spiral bands)."""
    g = b.group("mixer_truck", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    m = b.batches(g, "body", collide=True)
    d = b.batches(g, "detail", collide=False)
    W, r = 2.49, 0.52
    xa = (3.02, -1.55, -2.90)
    _heavy_cab(m, d, 2.55, 4.24, W, 1.12, 3.12, xa[0], r + 0.08, cab_paint)
    _heavy_chassis(m, d, -3.95, 4.1, 0.92, 1.22, xa, r, W)
    for sg in (-1.0, 1.0):
        _truck_wheel(m, d, xa[0], sg * (W / 2 - 0.17), r, 0.30)
        for x in xa[1:]:
            _truck_wheel(m, d, x, sg * (W / 2 - 0.30), r, 0.28, dual=True)
        # tandem fender + mudflaps
        m["veh_trim_black"].box((xa[1] - xa[2] + 2 * r + 0.3, 0.64, 0.03),
                                ((xa[1] + xa[2]) / 2, sg * (W / 2 - 0.30), 2 * r + 0.12))
        for x in (xa[1] + r + 0.15, xa[2] - r - 0.15):
            d["veh_trim_black"].box((0.03, 0.64, 0.3), (x, sg * (W / 2 - 0.30), 2 * r - 0.03))
        d["rubber"].box((0.012, 0.60, 0.55), (xa[2] - r - 0.2, sg * (W / 2 - 0.30), 0.55))
    _side_tanks(m, d, -0.95, 2.30, W, 0.95)
    _rear_end(m, d, -4.0, W, 0.95)

    # --- water tank behind the cab -----------------------------------------------------------
    _lathe(m["paint_white"], [(-0.65, 0.0), (-0.65, 0.28), (-0.62, 0.33), (0.62, 0.33), (0.65, 0.28), (0.65, 0.0)],
           (2.22, 0.0, 1.74), (0, 1, 0), segs=24)
    for yy in (-0.4, 0.4):
        _lathe(d["veh_frame_gray"], [(yy - 0.03, 0.335), (yy + 0.03, 0.335), (yy + 0.03, 0.345), (yy - 0.03, 0.345)],
               (2.22, 0.0, 1.74), (0, 1, 0), segs=24, closed_profile=True)
    d["veh_frame_gray"].box((0.5, 1.2, 0.12), (2.22, 0.0, 1.32))

    # --- drum ---------------------------------------------------------------------------------
    F = np.array([1.62, 0.0, 2.04])
    R = np.array([-3.12, 0.0, 3.10])
    dax, u, v = _basis(R - F)
    Ld = float(np.linalg.norm(R - F))
    prof = [(0.0, 0.0), (0.0, 0.42), (0.10, 0.56), (1.15, 1.13), (1.32, 1.17), (2.45, 1.17), (2.62, 1.14),
            (4.40, 0.62), (4.48, 0.58), (Ld, 0.54), (Ld, 0.46)]
    _lathe(m[drum_paint], prof, F, dax, segs=40, smooth=40.0)
    pa = np.array([p[0] for p in prof[1:-1]])
    pr = np.array([p[1] for p in prof[1:-1]])
    rad_at = lambda a: float(np.interp(a, pa, pr))  # noqa: E731
    _lathe(d["veh_underbody"], [(Ld - 0.02, 0.0), (Ld - 0.02, 0.45), (Ld + 0.005, 0.45), (Ld + 0.005, 0.0)], F, dax,
           segs=24)
    # mouth rim + visible blade edge inside the opening
    _lathe(d["steel_dark"], [(Ld - 0.06, 0.45), (Ld + 0.01, 0.45), (Ld + 0.01, 0.56), (Ld - 0.06, 0.56)], F, dax,
           segs=28, closed_profile=True)
    blade = [F + dax * (Ld + 0.008) + 0.40 * (math.cos(t) * u + math.sin(t) * v) * (0.3 + 0.7 * t / 5)
             for t in np.linspace(0, 5, 20)]
    _ribbon(d["steel_dark"], blade, dax, np.tile(u, (20, 1)), 0.01, 0.03)
    # painted spiral bands (two-start helix)
    for start in (0.0, math.pi):
        a_s = np.linspace(0.35, 4.35, 90)
        th = start + 2 * math.pi * (a_s - 0.35) / 2.9
        radial = np.cos(th)[:, None] * u + np.sin(th)[:, None] * v
        rr_ = np.array([rad_at(a) for a in a_s]) + 0.006
        pts = F + a_s[:, None] * dax + rr_[:, None] * radial
        # band runs across the axis; side vector = drum axis (slanted band), up = radial
        _ribbon(d["veh_drum_white"], pts, np.tile(dax, (len(pts), 1)), radial, 0.24, 0.01)
    # roller track ring + rollers near the rear pedestal
    a_ring = 3.55
    rring = rad_at(a_ring)
    _lathe(d["steel_dark"], [(a_ring - 0.08, rring), (a_ring + 0.08, rring), (a_ring + 0.08, rring + 0.06),
                             (a_ring - 0.08, rring + 0.06)], F, dax, segs=36, closed_profile=True)
    pc = F + dax * a_ring
    for sg in (-1.0, 1.0):
        q = pc + (rring + 0.16) * _unit(np.array([0.0, sg * 0.75, -0.66]))
        d["steel_dark"].cyl(0.10, 0.14, tuple(q), axis="X", pitch=-math.atan2(dax[2], -dax[0]), segments=14)
    # front gearbox + pedestal (A-frame)
    m["veh_frame_gray"].segment(tuple(F - dax * 0.40), tuple(F + dax * 0.02), 0.30, segments=16)
    m["veh_frame_gray"].box((0.30, 1.40, 0.70), (F[0] + 0.25, 0.0, 1.55))
    for sg in (-1.0, 1.0):
        m["veh_frame_gray"].beam((F[0] + 0.30, sg * 0.75, 1.24), (F[0] + 0.30, sg * 0.25, 2.0), 0.18, 0.16)
    # rear pedestal tower
    xp = -2.52
    for sg in (-1.0, 1.0):
        m["veh_frame_gray"].beam((xp, sg * 0.70, 1.22), (xp - 0.35, sg * 0.55, 3.05), 0.16, 0.16)
        d["veh_frame_gray"].beam((xp, sg * 0.70, 1.9), (xp - 0.35, sg * 0.55, 3.05), 0.08, 0.08)
    d["veh_frame_gray"].box((0.16, 1.30, 0.16), (xp - 0.1, 0.0, 1.95))
    d["veh_frame_gray"].box((0.16, 1.20, 0.14), (xp - 0.38, 0.0, 3.08))

    # --- hopper, chutes, platform, ladder ----------------------------------------------------
    xh, zh = -3.30, 3.72
    m["steel_dark"].frustum(0.30, 0.66, 0.55, (xh, 0.0, zh), segments=4, yaw=math.pi / 4, caps=True)
    d["steel_dark"].frustum(0.66, 0.70, 0.06, (xh, 0.0, zh + 0.30), segments=4, yaw=math.pi / 4)
    for sg in (-1.0, 1.0):
        d["veh_frame_gray"].beam((xp - 0.38, sg * 0.55, 3.08), (xh, sg * 0.32, zh - 0.25), 0.07, 0.07)
    # collecting funnel + main chute (stowed pointing rearwards/down)
    m["steel_dark"].frustum(0.22, 0.34, 0.35, (-3.42, 0.0, 2.72), segments=8)
    c0, c1 = np.array([-3.50, 0.0, 2.52]), np.array([-4.28, 0.0, 2.05])
    m["steel_dark"].beam(tuple(c0), tuple(c1), 0.40, 0.03)
    for sg in (-1.0, 1.0):
        d["steel_dark"].beam(tuple(c0 + (0, sg * 0.20, 0.08)), tuple(c1 + (0, sg * 0.20, 0.08)), 0.025, 0.16)
    d["steel_dark"].segment((-3.5, 0.0, 2.45), (-3.5, 0.0, 2.15), 0.04)
    # extension chutes hooked on the right side of the pedestal
    for k in range(2):
        d["steel_dark"].beam((-2.95 - 0.1 * k, -1.06 - 0.06 * k, 2.0), (-2.95 - 0.1 * k, -1.06 - 0.06 * k, 1.2),
                             0.34, 0.03)
    # platform + handrail by the hopper
    m["steel_dark"].box((0.55, 0.95, 0.04), (-3.62, -0.62, 3.0))
    for yy in (-0.2, -1.05):
        d["steel_pipe"].segment((-3.85, yy, 3.0), (-3.85, yy, 3.85), 0.018)
    d["steel_pipe"].segment((-3.85, -0.2, 3.85), (-3.85, -1.05, 3.85), 0.018)
    d["steel_pipe"].segment((-3.85, -1.05, 3.85), (-3.40, -1.05, 3.85), 0.018)
    d["steel_pipe"].segment((-3.40, -1.05, 3.0), (-3.40, -1.05, 3.85), 0.018)
    # rear ladder (right side)
    lb, lt = np.array([-4.05, -0.62, 0.55]), np.array([-3.88, -0.62, 3.0])
    for dy in (-0.21, 0.21):
        m["steel_pipe"].segment(tuple(lb + (0, dy, 0)), tuple(lt + (0, dy, 0.85)), 0.022)
    for t in np.linspace(0.06, 0.96, 9):
        p = lb + (lt - lb) * t
        d["steel_pipe"].segment(tuple(p + (0, -0.21, 0)), tuple(p + (0, 0.21, 0)), 0.016)
    # water pipe from tank to hopper along the right side
    _tube(d["veh_frame_gray"], [(2.0, -0.40, 1.48), (1.0, -0.82, 1.40), (-2.3, -0.82, 1.40), (-2.95, -0.70, 2.4),
                                (-3.15, -0.45, 3.4), (-3.25, -0.2, 3.55)], 0.03, segs=8)
    m.build()
    d.build()
    return g


# ---------------------------------------------------------------------------
# Dump truck
# ---------------------------------------------------------------------------


def dump_truck(b: SiteBuilder, pos, yaw, parent=None, load=True, cab_paint="paint_white",
               body_paint="veh_dump_body"):
    """25.5-ton class 6x4 dump truck (~15 m3 ribbed box body, top-hinged tailgate, front telescopic hoist)."""
    g = b.group("dump_truck", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    m = b.batches(g, "body", collide=True)
    d = b.batches(g, "detail", collide=False)
    W, r = 2.49, 0.53
    xa = (2.50, -0.85, -2.20)
    _heavy_cab(m, d, 2.02, 3.80, W, 1.12, 3.05, xa[0], r + 0.08, cab_paint)
    _heavy_chassis(m, d, -3.55, 3.70, 0.92, 1.22, xa, r, W)
    for sg in (-1.0, 1.0):
        _truck_wheel(m, d, xa[0], sg * (W / 2 - 0.17), r, 0.30)
        for x in xa[1:]:
            _truck_wheel(m, d, x, sg * (W / 2 - 0.30), r, 0.28, dual=True)
        d["rubber"].box((0.012, 0.60, 0.55), (xa[2] - r - 0.2, sg * (W / 2 - 0.30), 0.55))
    _side_tanks(m, d, -0.1, 1.85, W, 0.95)
    _rear_end(m, d, -3.62, W, 0.95)
    # exhaust stack behind the cab (right)
    d["veh_trim_black"].segment((1.92, -0.95, 1.3), (1.92, -0.95, 3.1), 0.07, segments=12)
    d["veh_frame_gray"].segment((1.92, -0.95, 1.9), (1.92, -0.95, 2.6), 0.10, segments=12)

    # --- dump body ----------------------------------------------------------------------------
    bx0, bx1 = -3.85, 1.55
    zf, hside = 1.48, 1.18
    zt = zf + hside
    wo = 2.40
    blen, bxc = bx1 - bx0, (bx0 + bx1) / 2
    # subframe + cross members + hinge
    for sg in (-1.0, 1.0):
        m["veh_frame_gray"].box((blen - 0.3, 0.12, 0.14), (bxc + 0.1, sg * 0.45, 1.29))
    for x in np.linspace(bx0 + 0.2, bx1 - 0.2, 9):
        d[body_paint].box((0.10, wo - 0.04, 0.12), (x, 0.0, zf - 0.07))
    d["veh_frame_gray"].segment((bx0 + 0.35, -0.6, 1.32), (bx0 + 0.35, 0.6, 1.32), 0.07)
    m[body_paint].box((blen, wo, 0.05), (bxc, 0.0, zf - 0.005))
    # side walls with box-section ribs and rails
    for sg in (-1.0, 1.0):
        yw = sg * (wo / 2 - 0.02)
        m[body_paint].box((blen, 0.04, hside), (bxc, yw, zf + hside / 2))
        _rbox(m[body_paint], (blen + 0.04, 0.10, 0.10), (bxc, sg * (wo / 2 + 0.02), zt - 0.04), r=0.03, axis="x")
        d[body_paint].box((blen, 0.08, 0.14), (bxc, sg * (wo / 2 + 0.01), zf + 0.02))
        for x in np.linspace(bx0 + 0.35, bx1 - 0.35, 8):
            d[body_paint].box((0.10, 0.07, hside - 0.12), (x, sg * (wo / 2 + 0.02), zf + hside / 2))
        d[body_paint].box((blen - 0.1, 0.05, 0.08), (bxc, sg * (wo / 2 + 0.01), zf + hside * 0.55))
        # lamps & reflectors on the body corners
        d["veh_indicator"].box((0.06, 0.02, 0.05), (bxc, sg * (wo / 2 + 0.06), zf + 0.02))
        d["taillight"].box((0.02, 0.06, 0.12), (bx0 - 0.04, sg * (wo / 2 - 0.05), zt - 0.12))
    # inner floor wear plate
    d["veh_dump_worn"].box((blen - 0.1, wo - 0.1, 0.01), (bxc, 0.0, zf + 0.025))
    # front wall + canopy over the cab back
    zfw = zt + 0.30
    m[body_paint].box((0.06, wo, zfw - zf), (bx1 - 0.03, 0.0, (zf + zfw) / 2))
    m[body_paint].box((0.42, wo, 0.05), (bx1 + 0.17, 0.0, zfw), pitch=-0.10)
    for zz in (zf + 0.4, zf + 0.85):
        d[body_paint].box((0.07, wo, 0.08), (bx1 + 0.02, 0.0, zz))
    for yy in (-0.7, 0.0, 0.7):
        d[body_paint].box((0.07, 0.08, zfw - zf - 0.1), (bx1 + 0.02, yy, (zf + zfw) / 2))
    # tailgate (top-hinged) with frame, ribs, hinge pins, locking hooks
    m[body_paint].box((0.05, wo - 0.04, hside + 0.02), (bx0 - 0.02, 0.0, zf + hside / 2 + 0.01))
    _rbox(d[body_paint], (0.10, wo + 0.06, 0.10), (bx0 - 0.04, 0.0, zt - 0.02), r=0.03, axis="y")
    for yy in (-0.75, 0.0, 0.75):
        d[body_paint].box((0.07, 0.08, hside - 0.1), (bx0 - 0.055, yy, zf + hside / 2))
    d[body_paint].box((0.07, wo - 0.1, 0.08), (bx0 - 0.055, 0.0, zf + hside * 0.5))
    for sg in (-1.0, 1.0):
        d["veh_frame_gray"].cyl(0.05, 0.12, (bx0 - 0.06, sg * (wo / 2 + 0.02), zt + 0.06), axis="Y", segments=12)
        d["veh_frame_gray"].box((0.12, 0.10, 0.12), (bx0 - 0.02, sg * (wo / 2 - 0.15), zf + 0.02))
    # front telescopic hoist cylinder (between cab and body)
    for k, (z0, z1, rc) in enumerate(((1.25, 1.95, 0.16), (1.95, 2.45, 0.13), (2.45, 2.85, 0.10))):
        (m if k == 0 else d)["veh_frame_gray" if k == 0 else "veh_chrome"].cyl(rc, z1 - z0, (1.78, 0.0, (z0 + z1) / 2),
                                                                             segments=18)
    d["veh_frame_gray"].box((0.25, 0.40, 0.14), (1.72, 0.0, zfw - 0.06))
    # rolled tarpaulin on the front top edge
    d["veh_tarp"].cyl(0.11, wo - 0.1, (bx1 - 0.05, 0.0, zfw + 0.15), axis="Y", segments=14)
    for sg in (-1.0, 1.0):
        d["veh_frame_gray"].box((0.08, 0.06, 0.20), (bx1 - 0.05, sg * (wo / 2 - 0.02), zfw + 0.08))
    # mudguards over the tandem (attached to the body)
    for sg in (-1.0, 1.0):
        d["veh_trim_black"].box((xa[1] - xa[2] + 2 * r + 0.3, 0.64, 0.03), ((xa[1] + xa[2]) / 2,
                                sg * (W / 2 - 0.30), 2 * r + 0.10))
    if load:
        # heaped dirt load
        rings = []
        rng = np.random.default_rng(3)
        bump = rng.uniform(-0.04, 0.04, (16, 9))
        for i, x in enumerate(np.linspace(bx0 + 0.08, bx1 - 0.10, 16)):
            fx = (x - bx0) / blen
            top = zt - 0.08 + 0.42 * math.sin(math.pi * min(1.0, 0.15 + fx * 0.85))
            ys = np.linspace(-1.0, 1.0, 9)
            pts = [(x, wo / 2 - 0.06, zf + 0.05)]
            for j, yn in enumerate(ys[::-1]):
                zz = zt - 0.12 + (top - zt + 0.12) * (1 - yn * yn) + bump[i, j]
                pts.append((x, yn * (wo / 2 - 0.06), zz))
            pts.append((x, -(wo / 2 - 0.06), zf + 0.05))
            rings.append(pts)
        _grid(m["dirt"], rings, closed=True, caps=True, smooth=60.0)
        for k in range(14):
            x = float(rng.uniform(bx0 + 0.5, bx1 - 0.6))
            yy = float(rng.uniform(-0.7, 0.7))
            d["concrete_old"].box(tuple(rng.uniform(0.12, 0.3, 3)), (x, yy, zt + 0.05 + rng.uniform(0, 0.15)),
                                  yaw=float(rng.uniform(0, 3)), pitch=float(rng.uniform(-0.5, 0.5)))
    m.build()
    d.build()
    return g


# ---------------------------------------------------------------------------
# Crawler excavators
# ---------------------------------------------------------------------------

_EXC = {
    # ~3.5 t mini excavator with dozer blade and rubber tracks (default; matches the old footprint)
    "mini": dict(
        tl=0.80, tr=0.225, tg=0.60, tw=0.35, st=0.045, pitch=0.085, rubber=True, nroll=3, ncar=1, rr=0.06, rc=0.05,
        cb=(0.24, 0.50), cbx=0.55, sb=(0.50, 0.62, 0.52),
        hz0=0.62, hbase=0.90, tail=1.12, hfront=0.72, hw=0.725, cwx=-0.62, cwtop=1.24,
        hood=(-0.80, -0.30, -0.72, 0.72, 1.36), cab=(-0.32, 0.60, -0.02, 0.71, 2.30), tank=(-0.30, 0.58, -0.72, -0.34,
                                                                                            1.20),
        by=-0.20, bw=0.20, bd=(0.22, 0.28, 0.20), aw=0.16, ad=(0.18, 0.20, 0.14),
        pivot=(0.75, 1.02), bend=(1.74, 1.99), tip=(2.65, 1.62), pin=(3.00, 0.66), bs=0.5, bkw=0.60,
        bcyl=((0.95, 0.72), 0.62), cylr=(0.05, 0.042, 0.036), twin_boom_cyl=False, blade=True, rails=False),
    # ~20-22 t crawler excavator, steel triple-grouser shoes
    "20t": dict(
        tl=1.825, tr=0.46, tg=1.10, tw=0.60, st=0.075, pitch=0.19, rubber=False, nroll=7, ncar=2, rr=0.11, rc=0.09,
        cb=(0.46, 0.95), cbx=0.95, sb=(0.95, 1.06, 1.0),
        hz0=1.06, hbase=1.42, tail=2.75, hfront=1.25, hw=1.35, cwx=-1.92, cwtop=2.38,
        hood=(-1.95, -0.42, -1.33, 1.33, 2.42), cab=(-0.42, 1.22, 0.32, 1.33, 3.02), tank=(-0.42, 1.18, -1.33, -0.40,
                                                                                           2.12),
        by=-0.04, bw=0.56, bd=(0.62, 0.88, 0.52), aw=0.44, ad=(0.52, 0.60, 0.40),
        pivot=(1.05, 1.95), bend=(3.20, 4.45), tip=(5.40, 4.30), pin=(6.05, 1.30), bs=1.0, bkw=1.10,
        bcyl=((1.62, 1.32), 0.62), cylr=(0.095, 0.085, 0.075), twin_boom_cyl=True, blade=False, rails=True),
}


def _crawler(m, d, D, yc, paint):
    """One crawler track side: shoes around idler/sprocket, rollers, track frame."""
    tl, tr, tw, st, pitch = D["tl"], D["tr"], D["tw"], D["st"], D["pitch"]
    Rp = tr - st / 2
    per = 4 * tl + 2 * math.pi * Rp
    n = int(round(per / pitch))
    step = per / n
    shoe_mat = "rubber" if D["rubber"] else "veh_track_steel"
    for k in range(n):
        s = k * step
        if s < 2 * tl:
            c, t, o = (-tl + s, Rp), (1.0, 0.0), (0.0, -1.0)
        elif s < 2 * tl + math.pi * Rp:
            ph = -math.pi / 2 + (s - 2 * tl) / Rp
            c, t, o = (tl + Rp * math.cos(ph), tr + Rp * math.sin(ph)), (-math.sin(ph), math.cos(ph)), \
                (math.cos(ph), math.sin(ph))
        elif s < 4 * tl + math.pi * Rp:
            c, t, o = (tl - (s - 2 * tl - math.pi * Rp), tr + Rp), (-1.0, 0.0), (0.0, 1.0)
        else:
            ph = math.pi / 2 + (s - 4 * tl - math.pi * Rp) / Rp
            c, t, o = (-tl + Rp * math.cos(ph), tr + Rp * math.sin(ph)), (-math.sin(ph), math.cos(ph)), \
                (math.cos(ph), math.sin(ph))
        if s < 2 * tl:
            c = (c[0], st / 2)
        p = -math.atan2(t[1], t[0])
        m[shoe_mat].box((step * 0.93, tw, st), (c[0], yc, c[1]), pitch=p)
        if D["rubber"]:
            dy = tw * 0.22 * (1 if k % 2 else -1)
            gz = st * 0.5
            m["rubber"].box((step * 0.5, tw * 0.5, gz), (c[0] + o[0] * (st + gz) / 2, yc + dy,
                                                         c[1] + o[1] * (st + gz) / 2), pitch=p)
        else:
            gz = st * 0.45
            m[shoe_mat].box((step * 0.16, tw, gz), (c[0] + o[0] * (st + gz) / 2, yc, c[1] + o[1] * (st + gz) / 2),
                            pitch=p)
            d["veh_track_steel"].box((step * 0.3, 0.06, st * 0.6), (c[0] - o[0] * st * 0.6, yc, c[1] - o[1] * st * 0.6),
                                     pitch=p)  # link / guide lug
    ax = (0.0, 1.0, 0.0)
    ri = tr - st - 0.004
    # idler (front) & sprocket (rear)
    _lathe(m["veh_exc_dark"], [(-tw * 0.3, 0.0), (-tw * 0.3, ri * 0.92), (-tw * 0.12, ri), (tw * 0.12, ri),
                               (tw * 0.3, ri * 0.92), (tw * 0.3, 0.0)], (tl, yc, tr), ax, segs=24)
    _lathe(m["veh_exc_dark"], [(-tw * 0.25, 0.0), (-tw * 0.25, ri * 0.85), (tw * 0.25, ri * 0.85), (tw * 0.25, 0.0)],
           (-tl, yc, tr), ax, segs=24)
    nt = 11 if not D["rubber"] else 13
    for k in range(nt):
        th = 2 * math.pi * k / nt
        p0 = (-tl + ri * 0.8 * math.cos(th), yc, tr + ri * 0.8 * math.sin(th))
        p1 = (-tl + (ri + st * 0.3) * math.cos(th), yc, tr + (ri + st * 0.3) * math.sin(th))
        d["veh_exc_dark"].beam(p0, p1, tw * 0.18, ri * 0.22)
    sgn = 1.0 if yc < 0 else -1.0  # inner side points towards the machine centre
    _lathe(d["veh_frame_gray"], [(0.0, 0.0), (0.0, ri * 0.6), (tw * 0.35, ri * 0.5), (tw * 0.6, ri * 0.3),
                                 (tw * 0.6, 0.0)], (-tl, yc + sgn * tw * 0.2, tr), (0.0, sgn, 0.0), segs=18)
    # rollers
    rr, rc = D["rr"], D["rc"]
    for x in np.linspace(-tl + tr * 0.95, tl - tr * 0.95, D["nroll"]):
        _lathe(d["veh_exc_dark"], [(-tw * 0.3, 0.0), (-tw * 0.3, rr), (-tw * 0.1, rr * 0.85), (tw * 0.1, rr * 0.85),
                                   (tw * 0.3, rr), (tw * 0.3, 0.0)], (x, yc, st + rr), ax, segs=14)
    for x in np.linspace(-tl * 0.45, tl * 0.45, D["ncar"]) if D["ncar"] > 1 else (0.0,):
        d["veh_exc_dark"].cyl(rc, tw * 0.35, (x, yc, 2 * tr - st - rc), axis="Y", segments=14)
    # track frame
    z0, z1 = st + 2 * rr + 0.02, 2 * tr - st - 2 * rc - 0.02
    if z1 - z0 < 0.05:
        z0, z1 = tr * 0.55, tr * 1.45
    m[paint if not D["rubber"] else "veh_exc_dark"].box((2 * tl - tr * 0.6, tw * 0.55, z1 - z0),
                                                        (0.0, yc, (z0 + z1) / 2))
    _rbox(m["veh_exc_dark"], (2 * tl + 0.2, tw * 0.75, z1 - z0 + 0.06), (0.0, yc, (z0 + z1) / 2), r=0.03, axis="x",
          taper=0.97)


def _boom_loft(mb, pts, depths, width, y, samples=7, chamfer=0.25):
    """Box-section boom/arm through 2D (x, z) polyline points with depth profile (chamfered octagon section)."""
    pts = [np.array(p, dtype=float) for p in pts]
    path, dep = [], []
    for i in range(len(pts) - 1):
        for t in np.linspace(0.0, 1.0, samples, endpoint=(i == len(pts) - 2)):
            path.append(pts[i] + (pts[i + 1] - pts[i]) * t)
            dep.append(depths[i] + (depths[i + 1] - depths[i]) * t)
    path = np.array(path)
    T = np.gradient(path, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    rings = []
    for p, t, h in zip(path, T, dep):
        n = np.array([-t[1], t[0]])
        hh, hw = h / 2, width / 2
        c = chamfer * min(hh, hw)
        ring2 = [(hh, hw - c), (hh - c, hw), (-hh + c, hw), (-hh, hw - c), (-hh, -hw + c), (-hh + c, -hw),
                 (hh - c, -hw), (hh, -hw + c)]
        rings.append([(p[0] + n[0] * a, y + bb, p[1] + n[1] * a) for a, bb in ring2])
    _grid(mb, rings, smooth=30.0)
    return path, T


def _bucket(m, d, pin, y, s, width, paint):
    """Digging bucket hanging from ``pin`` (x, z), curled with the bottom on the ground; teeth point back-up."""
    c = np.array([pin[0] + 0.22 * s, pin[1] - 0.62 * s])
    R = 0.62 * s
    angs = np.radians(np.linspace(105, -132, 22))
    arc = np.array([c + R * np.array([math.cos(a), math.sin(a)]) for a in angs])
    pts = np.array([(p[0], y, p[1]) for p in arc])
    up = np.array([(math.cos(a), 0.0, math.sin(a)) for a in angs])
    _ribbon(m[paint], pts, (0.0, 1.0, 0.0), up, width, 0.035 * s + 0.01)
    for sg in (-1.0, 1.0):
        poly = [(p[0], y + sg * width / 2, p[1]) for p in arc]
        _prism(m[paint], poly, (0.0, sg * 0.03 * s, 0.0))
        # ears at the pin
        d[paint].box((0.35 * s, 0.03 * s, 0.35 * s), (pin[0] + 0.12 * s, y + sg * (0.22 * width + 0.02), pin[1] - 0.02))
    # cutting lip + teeth
    lip = arc[-1]
    a_l = angs[-1]
    tdir = np.array([math.sin(a_l), 0.0, -math.cos(a_l)])
    d["veh_exc_dark"].beam((lip[0], y - width / 2, lip[1]), (lip[0], y + width / 2, lip[1]), 0.06 * s, 0.05 * s)
    nt = 5 if s > 0.7 else 4
    for k in range(nt):
        yy = y - width / 2 + width * (k + 0.5) / nt
        p0 = np.array([lip[0], yy, lip[1]])
        p1 = p0 + tdir * 0.20 * s
        d["veh_exc_dark"].beam(tuple(p0), tuple(p1), 0.07 * s, 0.05 * s)
        d["veh_exc_dark"].beam(tuple(p1 - tdir * 0.02), tuple(p1 + tdir * 0.05 * s), 0.05 * s, 0.025 * s)
    # wear strips on the bottom
    for k in (-1, 0, 1):
        sub = [pts[i] + up[i] * 0.03 * s + np.array([0.0, k * width * 0.3, 0.0]) for i in range(9, 18)]
        _ribbon(d["veh_exc_dark"], sub, (0.0, 1.0, 0.0), up[9:18], 0.04 * s + 0.01, 0.02 * s)
    return np.array([pin[0] + 0.32 * s, pin[1] + 0.10 * s])


def excavator(b: SiteBuilder, pos, yaw, parent=None, size="mini", paint="veh_exc_yellow"):
    """Crawler excavator with the bucket resting on the ground ahead (+x).

    ``size``: 'mini' (~3.5 t, dozer blade, rubber tracks; default) | '20t' (20-22 t class, steel shoes)."""
    D = _EXC[size]
    ex = b.group("excavator" if size == "mini" else f"excavator_{size}", pos=pos, yaw=yaw, parent=parent,
                 on_ground=True)
    m = b.batches(ex, "body", collide=True)
    d = b.batches(ex, "detail", collide=False)
    big = size != "mini"
    # --- undercarriage ------------------------------------------------------------------------
    for sg in (-1.0, 1.0):
        _crawler(m, d, D, sg * D["tg"], paint)
    cb0, cb1 = D["cb"]
    m["veh_exc_dark"].box((2 * D["cbx"], 2 * (D["tg"] - D["tw"] * 0.3), cb1 - cb0), (0.0, 0.0, (cb0 + cb1) / 2))
    for sg in (-1.0, 1.0):
        d["veh_exc_dark"].beam((sg * D["cbx"] * 0.9, -D["tg"], cb0 + 0.05), (sg * D["cbx"] * 0.4, D["tg"], cb0 + 0.05),
                               0.12 * D["tr"] / 0.46 + 0.04, 0.10)
    z0, z1, rsb = D["sb"]
    _lathe(m["veh_exc_dark"], [(z0, 0.0), (z0, rsb), (z1, rsb), (z1, 0.0)], (0, 0, 0), (0, 0, 1), segs=28)
    if D["blade"]:
        xb = D["tl"] + D["tr"] + 0.12
        angs = np.radians(np.linspace(-60, 40, 9))
        bc = np.array([xb + 0.40, 0.25])
        pts = [(bc[0] - 0.42 * math.cos(a), 0.0, bc[1] + 0.42 * math.sin(a)) for a in angs]
        ups = [(-math.cos(a), 0.0, math.sin(a)) for a in angs]
        _ribbon(m[paint], pts, (0.0, 1.0, 0.0), ups, 2 * (D["tg"] + D["tw"] / 2) + 0.02, 0.035)
        d["veh_exc_dark"].box((0.05, 2 * (D["tg"] + D["tw"] / 2), 0.04), (pts[0][0] + 0.01, 0.0, pts[0][2] - 0.01))
        for yy in (-0.45, 0.45):
            m[paint].beam((xb + 0.05, yy, 0.22), (D["cbx"] - 0.05, yy * 0.8, 0.38), 0.10, 0.12)
        _hyd(m, d, (D["cbx"] - 0.05, 0.0, 0.48), (xb + 0.08, 0.0, 0.36), 0.035, paint)

    # --- upper structure ----------------------------------------------------------------------
    hz0, hb, tail, hf, hw = D["hz0"], D["hbase"], D["tail"], D["hfront"], D["hw"]
    xt = -math.sqrt(max(tail * tail - hw * hw, 0.0))
    a0 = math.atan2(hw, xt)
    plan = [(hf, -hw), (hf, hw), (xt, hw)]
    for a in np.linspace(a0, 2 * math.pi - a0, 14)[1:-1]:
        plan.append((tail * math.cos(a), tail * math.sin(a)))
    plan.append((xt, -hw))
    _prism(m[paint], [(x, y, hz0) for x, y in plan], (0.0, 0.0, hb - hz0), smooth=30.0)
    # counterweight
    cwx = D["cwx"]
    cw = [(cwx, hw + 0.01)]
    a_c = math.atan2(hw + 0.01, -math.sqrt(max((tail + 0.02) ** 2 - (hw + 0.01) ** 2, 0.0)))
    cw.append((-math.sqrt(max((tail + 0.02) ** 2 - (hw + 0.01) ** 2, 0.0)), hw + 0.01))
    for a in np.linspace(a_c, 2 * math.pi - a_c, 14)[1:-1]:
        cw.append(((tail + 0.02) * math.cos(a), (tail + 0.02) * math.sin(a)))
    cw.append((cw[1][0], -hw - 0.01))
    cw.append((cwx, -hw - 0.01))
    _prism(m[paint], [(x, y, hz0 - 0.02) for x, y in cw], (0.0, 0.0, D["cwtop"] - hz0 + 0.02), smooth=30.0)
    d["veh_exc_dark"].box((0.02, 0.5 * hw, 0.03), (-tail - 0.012, 0.0, D["cwtop"] - 0.12))
    for sg in (-1.0, 1.0):
        d["taillight"].box((0.03, 0.10, 0.05), (-tail * 0.97, sg * hw * 0.5, D["cwtop"] - 0.12), yaw=sg * 0.25)
    # engine hood with louvres + exhaust
    hx0, hx1, hy0, hy1, htop = D["hood"]
    _rbox(m[paint], (hx1 - hx0, hy1 - hy0, htop - hb + 0.02), ((hx0 + hx1) / 2, (hy0 + hy1) / 2, (hb + htop) / 2 - 0.01),
          r=0.08 * (hw / 0.725) ** 0.5, axis="y")
    for sg in (-1.0, 1.0):
        for k in range(6):
            xx = hx0 + (hx1 - hx0) * (0.2 + 0.1 * k)
            d["veh_exc_dark"].box((0.025 * (hw / 0.725), 0.01, (htop - hb) * 0.5),
                                  (xx, sg * (hw + 0.004), (hb + htop) / 2))
    ex_r = 0.05 if big else 0.03
    d["veh_exc_dark"].segment(((hx0 + hx1) / 2, -hw * 0.55, htop), ((hx0 + hx1) / 2, -hw * 0.55, htop + 0.35 * hw),
                              ex_r, segments=10)
    if big:
        d["veh_exc_dark"].cyl(0.12, 0.3, (hx0 + 0.45, hw * 0.45, htop + 0.12), segments=14)  # pre-cleaner
    # right-front tank / tool box
    tx0, tx1, ty0, ty1, ttop = D["tank"]
    _rbox(m[paint], (tx1 - tx0, ty1 - ty0, ttop - hb + 0.02), ((tx0 + tx1) / 2, (ty0 + ty1) / 2, (hb + ttop) / 2 - 0.01),
          r=0.04, axis="x")
    d["veh_exc_dark"].box((0.01, (ty1 - ty0) * 0.5, (ttop - hb) * 0.4), (tx1 + 0.006, (ty0 + ty1) / 2, (hb + ttop) / 2))
    d["veh_exc_dark"].box((0.12, (ty1 - ty0) * 0.3, 0.012), (tx1 - 0.15, (ty0 + ty1) / 2, ttop + 0.006))
    d["headlight"].box((0.04, 0.14 * hw, 0.09 * hw), (tx1 - 0.05, (ty0 + ty1) / 2, ttop + 0.06 * hw))
    d["veh_exc_dark"].box((0.06, 0.16 * hw, 0.11 * hw), (tx1 - 0.08, (ty0 + ty1) / 2, ttop + 0.06 * hw))
    # cab: glass shell + frame + roof
    cx0, cx1, cy0, cy1, ctop = D["cab"]
    ch = 0.06 * (hw / 0.725)
    cplan = [(cx0, cy0), (cx1, cy0), (cx1, cy1 - ch), (cx1 - ch, cy1), (cx0, cy1)]
    _prism(m["car_glass"], [(x, y, hb) for x, y in cplan], (0.0, 0.0, ctop - hb - 0.05))
    fr, fz = 0.035 * (hw / 0.725) ** 0.6, ctop - hb
    fm = d["veh_exc_dark"]
    for x, y in cplan:
        fm.box((fr * 1.4, fr * 1.4, fz), (x, y, hb + fz / 2))
    for i in range(len(cplan)):
        (x0_, y0_), (x1_, y1_) = cplan[i], cplan[(i + 1) % len(cplan)]
        for zz in (hb + 0.02, hb + fz * 0.42, ctop - 0.06):
            fm.beam((x0_, y0_, zz), (x1_, y1_, zz), fr, fr)
    xdoor = cx0 + (cx1 - cx0) * 0.38
    fm.box((fr * 1.4, fr * 1.4, fz), (xdoor, cy1, hb + fz / 2))
    _plate_on(d[paint], [(cx0, cy1, hb + 0.02), (xdoor, cy1, hb + 0.02), (xdoor, cy1, hb + fz * 0.42),
                         (cx0, cy1, hb + fz * 0.42)], (0, 1, 0), 0.003, 0.012)
    _plate_on(d[paint], [(cx0, cy0, hb + 0.02), (cx0 + (cx1 - cx0) * 0.45, cy0, hb + 0.02),
                         (cx0 + (cx1 - cx0) * 0.45, cy0, ctop - 0.06), (cx0, cy0, ctop - 0.06)], (0, -1, 0), 0.003, 0.012)
    _rbox(m[paint], (cx1 - cx0 + 0.06, cy1 - cy0 + 0.06, 0.07), ((cx0 + cx1) / 2, (cy0 + cy1) / 2, ctop - 0.01),
          r=0.025, axis="x")
    fm.segment((cx0 + 0.15, cy1 + 0.04, hb + 0.25 * fz), (cx0 + 0.15, cy1 + 0.04, hb + 0.75 * fz), 0.012)  # grab
    fm.beam((cx1 + 0.01, (cy0 + cy1) / 2 - 0.15, hb + fz * 0.55), (cx1 + 0.01, (cy0 + cy1) / 2 + 0.1, hb + fz * 0.85),
            0.02, 0.012)  # wiper
    for yy in (cy0 + 0.12, cy1 - 0.15):
        d["headlight"].box((0.04, 0.10 * hw, 0.07 * hw), (cx1 - 0.02, yy, ctop + 0.05))
        fm.box((0.06, 0.12 * hw, 0.09 * hw), (cx1 - 0.05, yy, ctop + 0.05))
    d["veh_indicator"].frustum(0.06 * hw / 0.725 ** 0.5, 0.045 * hw / 0.725 ** 0.5, 0.1 * hw ** 0.5,
                               (cx0 + 0.2, (cy0 + cy1) / 2, ctop + 0.07 * hw ** 0.5), segments=12)  # beacon
    # step + mirrors
    d["veh_exc_dark"].box((0.30 * hw, 0.25 * hw, 0.03), (cx0 + 0.3 * hw, hw + 0.1 * hw, hz0 + 0.02))
    mp = (cx1 - 0.05, cy1 + 0.02, ctop - 0.2)
    fm.segment(mp, (mp[0] + 0.05, mp[1] + 0.15 * hw, mp[2]), 0.01)
    fm.box((0.03, 0.12 * hw, 0.16 * hw), (mp[0] + 0.05, mp[1] + 0.2 * hw, mp[2] - 0.05))
    d["veh_mirror"].box((0.005, 0.10 * hw, 0.14 * hw), (mp[0] + 0.03, mp[1] + 0.2 * hw, mp[2] - 0.05))
    if D["rails"]:
        zr_ = ttop + 0.95
        rail = [(tx1 - 0.05, ty0 + 0.04, zr_), (tx0 + 0.05, ty0 + 0.04, zr_)]
        for p in rail + [((tx0 + tx1) / 2, ty0 + 0.04, zr_)]:
            d["steel_dark"].segment((p[0], p[1], ttop), p, 0.022)
        d["steel_dark"].segment(rail[0], rail[1], 0.022)
        d["steel_dark"].segment((tx1 - 0.05, ty0 + 0.04, zr_), (tx1 - 0.05, ty1 - 0.05, zr_), 0.022)
        d["steel_dark"].segment((tx1 - 0.05, ty1 - 0.05, ttop), (tx1 - 0.05, ty1 - 0.05, zr_), 0.022)
        d["steel_dark"].segment((hx0 + 0.1, -hw + 0.06, htop), (hx0 + 0.1, -hw + 0.06, htop + 0.7), 0.022)
        d["steel_dark"].segment((hx0 + 0.1, -hw + 0.06, htop + 0.7), (tx0 + 0.05, ty0 + 0.04, zr_), 0.022)
        fm.segment((tx1 - 0.05, ty0 + 0.04, zr_), (tx1 + 0.1, ty0 - 0.1, zr_ + 0.25), 0.015)
        fm.box((0.03, 0.25, 0.35), (tx1 + 0.12, ty0 - 0.12, zr_ + 0.2), yaw=-0.5)
        d["veh_mirror"].box((0.005, 0.22, 0.32), (tx1 + 0.10, ty0 - 0.12, zr_ + 0.2), yaw=-0.5)

    # --- front attachment: boom, arm, bucket, cylinders --------------------------------------
    y = D["by"]
    pv, bd_, tip, pin = (np.array(D[k], dtype=float) for k in ("pivot", "bend", "tip", "pin"))
    bw, aw = D["bw"], D["aw"]
    s = D["bs"]
    # boom foot bracket
    for sg in (-1.0, 1.0):
        m[paint].box((0.55 * s + 0.15, 0.05 * s + 0.02, pv[1] - hb + 0.15 * s),
                     (pv[0] - 0.05, y + sg * (bw / 2 + 0.03 * s), (pv[1] + hb) / 2 + 0.05 * s))
    d["veh_frame_gray"].segment((pv[0], y - bw / 2 - 0.06, pv[1]), (pv[0], y + bw / 2 + 0.06, pv[1]), 0.07 * s + 0.02)
    path, T = _boom_loft(m[paint], [pv, bd_, tip], D["bd"], bw, y)
    arm_dir = _unit(tip - pin)
    atop = tip + arm_dir * 0.62 * s + np.array([-arm_dir[1], arm_dir[0]]) * 0.0
    _boom_loft(m[paint], [atop, tip, pin], D["ad"], aw, y, samples=5)
    for q in (bd_, tip, pin):
        d["veh_frame_gray"].segment((q[0], y - max(bw, aw) / 2 - 0.04, q[1]), (q[0], y + max(bw, aw) / 2 + 0.04, q[1]),
                                    0.05 * s + 0.02, segments=12)
    seg1 = bd_ - pv
    n1 = _unit(np.array([-seg1[1], seg1[0]]))  # upward normal of the lower boom segment
    rb_, ra_, rk_ = D["cylr"]
    (bcx, bcz), bt = D["bcyl"]
    att = pv + seg1 * bt - n1 * D["bd"][1] * 0.5
    ys_boom = (y - bw / 2 - rb_ * 1.2, y + bw / 2 + rb_ * 1.2) if D["twin_boom_cyl"] else (y,)
    for yy in ys_boom:
        _hyd(m, d, (bcx, yy, bcz), (att[0], yy, att[1]), rb_, paint)
    # arm cylinder on top of the boom
    a_base = pv + seg1 * 0.72 + n1 * (D["bd"][1] * 0.5 + 0.05 * s)
    _hyd(m, d, (a_base[0], y, a_base[1]), (atop[0], y, atop[1]), ra_, paint)
    d[paint].box((0.25 * s, bw * 0.6, 0.12 * s), (a_base[0], y, a_base[1] - 0.05 * s))
    # bucket + linkage + bucket cylinder
    link = _bucket(m, d, pin, y, s, D["bkw"], paint)
    na = np.array([arm_dir[1], -arm_dir[0]])  # arm normal pointing away from the machine
    if na[0] < 0:
        na = -na
    k_base = tip + arm_dir * 0.35 * s + na * (D["ad"][1] * 0.5 + 0.04 * s)
    _hyd(m, d, (k_base[0], y, k_base[1]), (link[0], y, link[1]), rk_, paint)
    hl = pin + arm_dir * 0.42 * s
    for sg in (-1.0, 1.0):
        d["veh_exc_dark"].beam((hl[0], y + sg * aw * 0.4, hl[1]), (link[0], y + sg * aw * 0.4, link[1]), 0.03 * s + 0.01,
                               0.08 * s)
        d["veh_exc_dark"].beam((link[0], y + sg * aw * 0.55, link[1]),
                               (pin[0] + 0.32 * s, y + sg * aw * 0.55, pin[1] - 0.12 * s), 0.03 * s + 0.01, 0.10 * s)
    # hoses along the boom, work light on the boom
    hose = [np.array([p[0], y + bw * 0.25, p[1]]) + np.array([n1[0], 0, n1[1]]) * (D["bd"][0] * 0.5 + 0.03)
            for p in path[2:-2:2]]
    if len(hose) > 2:
        for dy in (0.0, -bw * 0.5):
            _tube(d["rubber"], [h + (0, dy, 0) for h in hose], 0.018 * s + 0.008, segs=6)
    lp = pv + seg1 * 0.35
    d["headlight"].box((0.04, 0.10 * s + 0.04, 0.08 * s + 0.04), (lp[0] + 0.05, y + bw / 2 + 0.06, lp[1] + 0.05))
    fm.box((0.08, 0.12 * s + 0.04, 0.10 * s + 0.04), (lp[0] + 0.02, y + bw / 2 + 0.06, lp[1] + 0.05))
    m.build()
    d.build()
    return ex


# ---------------------------------------------------------------------------
# Preview layout (scripts/preview_assets.py)
# ---------------------------------------------------------------------------


def preview(b: SiteBuilder, parent: str):
    """Lay out every vehicle on flat ground (all facing +x) and return camera views."""
    car(b, (0.0, 0.0, 0.0), 0.0, "paint_white", "sedan", parent=parent)
    car(b, (0.0, 3.0, 0.0), 0.0, "paint_black", "suv", parent=parent)
    car(b, (0.0, 6.0, 0.0), 0.0, "paint_silver", "hatch", parent=parent)
    car(b, (-6.0, 0.0, 0.0), 0.0, "paint_navy", "sedan", parent=parent)
    car(b, (-6.0, 3.0, 0.0), 0.0, "paint_gray", "suv", parent=parent)
    car(b, (-6.0, 6.0, 0.0), 0.0, "paint_blue", "hatch", parent=parent)
    small_truck(b, (0.0, 10.0, 0.0), 0.0, parent=parent, load=True)
    small_truck(b, (0.0, 13.0, 0.0), 0.0, parent=parent, load=False, paint="veh_cab_blue")
    mixer_truck(b, (14.0, 0.0, 0.0), 0.0, parent=parent)
    dump_truck(b, (14.0, 4.5, 0.0), 0.0, parent=parent, load=True)
    dump_truck(b, (14.0, 9.0, 0.0), 0.0, parent=parent, load=False)
    excavator(b, (14.0, 14.0, 0.0), 0.0, parent=parent)
    excavator(b, (12.0, 20.0, 0.0), 0.0, parent=parent, size="20t")
    return [
        ((-9.0, -10.0, 9.0), (8.0, 8.0, 0.5)),     # overview
        ((5.2, -3.6, 1.9), (0.0, 2.6, 0.7)),       # cars, front three-quarter (close-up)
        ((-5.5, 7.0, 3.2), (0.0, 11.0, 0.9)),      # 1-ton trucks from the rear (bed, load, dual wheels)
        ((23.0, -5.5, 4.0), (14.0, 4.0, 1.8)),     # mixer + dump trucks, front three-quarter
        ((5.5, 12.0, 3.2), (14.0, 4.5, 1.8)),      # dump + mixer rear (tailgates, hopper, chute, ladder)
        ((22.0, 11.0, 4.5), (15.0, 18.0, 1.5)),    # mini + 20 t excavators
    ]
