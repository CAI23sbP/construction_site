"""Height field for the 50 m x 50 m area: flat streets / building pads, rough site ground and vacant lots.

All functions work on scalars and numpy arrays alike (site-local metres, ground reference z = 0).
"""

from __future__ import annotations

import numpy as np

HALF = 25.0

# site fence rectangle (inside = active construction area)
SITE = (-10.9, 19.0, -6.8, 19.5)

# (x0, x1, y0, y1, blend) areas forced flat at z = 0 (smoothly blended over `blend` metres)
FLAT_ZONES = [
    (-25.0, 25.0, -25.0, -6.8, 0.6),  # main road, both sidewalks, shop row across the street
    (-25.0, -10.9, -25.0, 13.0, 0.6),  # west alley + houses along it
    (-15.0, -10.9, 13.0, 25.0, 0.6),  # alley north end
    (-7.4, 7.0, -3.2, 9.0, 1.5),  # villa pad incl. scaffolding ring
    (-10.9, -7.0, -2.0, 10.0, 1.0),  # site office / hoist yard
    (6.6, 19.0, -6.8, 9.5, 1.0),  # east material yard, crane base, heavy-vehicle gate
    (-10.9, 19.0, -6.8, -4.6, 1.2),  # gate apron / front yard strip
    (11.5, 19.0, 9.0, 19.5, 1.0),  # rebar yard + haul road along the east fence
    (5.0, 9.5, 10.6, 13.6, 1.0),  # excavator stand
    (3.0, 13.0, 14.6, 18.6, 1.0),  # dump-truck loading stand
    (19.0, 25.0, -6.8, -0.8, 1.0),  # informal dirt-lot parking (east, by the street)
    (19.0, 25.0, 9.0, 16.5, 0.8),  # east house pad
    (-9.0, 1.0, 19.5, 25.0, 0.8),  # north house pad
]

# rough, un-built vacant lots outside the fence (x0, x1, y0, y1)
ROUGH_LOTS = [
    (-25.0, -15.0, 13.0, 25.0),  # half-demolished house plot (north-west)
    (1.0, 13.5, 19.5, 25.0),  # north vacant lot
    (13.5, 25.0, 16.5, 25.0),  # north-east corner lot
    (19.0, 25.0, -0.8, 9.0),  # east vacant lot
]

# (x, y, height, sigma): soil mounds (+) and dug pits (-)
MOUNDS = [
    (-6.0, 12.8, 1.1, 1.8),
    (1.0, 13.2, 0.6, 1.3),
    (-3.5, 16.8, 1.3, 1.6),  # topsoil stockpile
    (3.4, 12.0, -0.8, 1.1),  # excavation pit next to the excavator
    (8.5, 22.4, 1.1, 1.5),
    (22.4, 22.0, 1.3, 1.4),
    (22.0, 4.2, 0.6, 1.1),
    (-20.5, 21.5, 0.7, 1.3),
]


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _rect_mask(x, y, x0, x1, y0, y1, blend):
    """1 inside the rectangle, smoothly -> 0 within `blend` outside of it."""
    dx = np.maximum(np.maximum(x0 - x, x - x1), 0.0)
    dy = np.maximum(np.maximum(y0 - y, y - y1), 0.0)
    return 1.0 - _smoothstep(0.0, blend, np.sqrt(dx * dx + dy * dy))


def _noise(x, y, seed=0):
    """Deterministic smooth pseudo-noise in about [-1, 1] (sum of rotated sinusoids)."""
    rng = np.random.default_rng(seed)
    out = 0.0
    total = 0.0
    for k, wavelength in enumerate((9.0, 5.5, 3.2, 1.7)):
        ang = rng.uniform(0, np.pi)
        phase = rng.uniform(0, 2 * np.pi)
        amp = 1.0 / (k + 1)
        f = 2 * np.pi / wavelength
        out = out + amp * np.sin(f * (np.cos(ang) * x + np.sin(ang) * y) + phase)
        total += amp
    return out / total


def flatness(x, y):
    f = np.zeros_like(np.asarray(x, dtype=float))
    for x0, x1, y0, y1, blend in FLAT_ZONES:
        f = np.maximum(f, _rect_mask(x, y, x0, x1, y0, y1, blend))
    return f


def height(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    inside = _rect_mask(x, y, *SITE, 1.5)
    rough = np.zeros_like(x)
    for x0, x1, y0, y1 in ROUGH_LOTS:
        rough = np.maximum(rough, _rect_mask(x, y, x0, x1, y0, y1, 1.0))
    amp = 0.08 * inside + 0.30 * rough * (1.0 - inside)
    h = amp * _noise(x, y, seed=3) + 0.025 * _noise(x * 3.1, y * 3.1, seed=7)
    for mx, my, mh, ms in MOUNDS:
        h = h + mh * np.exp(-((x - mx) ** 2 + (y - my) ** 2) / (2 * ms * ms))
    # fade to 0 at the map border so the mesh meets the outer ground plane
    edge = _smoothstep(HALF, HALF - 1.0, np.maximum(np.abs(x), np.abs(y)))
    return h * (1.0 - flatness(x, y)) * edge


def height_at(x: float, y: float, radius: float = 0.0) -> float:
    """Ground height at a point; with ``radius`` > 0, the max over a small footprint (avoids floating)."""
    if radius <= 0:
        return float(height(x, y))
    xs = np.array([x, x - radius, x + radius, x, x])
    ys = np.array([y, y, y, y - radius, y + radius])
    return float(np.max(height(xs, ys)))


def vertex_colors(x, y, h):
    """Dirt colours: compacted site soil, drier tops, weedy patches and gravel parking on the lots."""
    inside = _rect_mask(x, y, *SITE, 0.8)
    n1 = _noise(x * 1.7, y * 1.7, seed=11)
    n2 = _noise(x * 0.9, y * 0.9, seed=13)
    dirt = np.array([0.42, 0.33, 0.24])
    compact = np.array([0.36, 0.30, 0.24])
    dry = np.array([0.56, 0.47, 0.36])
    weeds = np.array([0.27, 0.31, 0.15])
    gravel = np.array([0.40, 0.39, 0.36])

    base = dirt[None, :] * (1.0 - inside[:, None]) + compact[None, :] * inside[:, None]
    base = base * (1.0 + 0.12 * n1[:, None])
    dry_w = np.clip(h / 1.2, 0.0, 1.0) * 0.7
    base = base * (1.0 - dry_w[:, None]) + dry[None, :] * dry_w[:, None]
    weed_w = np.clip((n2 - 0.25) * 2.5, 0.0, 0.8) * (1.0 - inside) * (1.0 - np.clip(h, 0, 1))
    base = base * (1.0 - weed_w[:, None]) + weeds[None, :] * weed_w[:, None]
    park = _rect_mask(x, y, 19.4, 25.0, -6.8, -1.0, 0.6)
    base = base * (1.0 - park[:, None]) + gravel[None, :] * park[:, None] * (1.0 + 0.08 * n1[:, None])
    # display colours are shown unlit-ish bright under the dome light; keep them dark-ish
    return np.clip(base * 0.62, 0.0, 1.0)


def build_mesh(resolution: float = 0.2):
    """Return (points[N,3], normals[N,3], colors[N,3], face_indices[M*3]) for the terrain grid."""
    n = int(round(2 * HALF / resolution)) + 1
    lin = np.linspace(-HALF, HALF, n)
    gx, gy = np.meshgrid(lin, lin, indexing="xy")
    gh = height(gx, gy)
    dhdy, dhdx = np.gradient(gh, resolution)
    normals = np.stack([-dhdx, -dhdy, np.ones_like(gh)], axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    points = np.stack([gx, gy, gh], axis=-1).reshape(-1, 3)

    idx = np.arange(n * n).reshape(n, n)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    faces = np.stack([a, b, d, a, d, c], axis=-1).reshape(-1)

    colors = vertex_colors(points[:, 0], points[:, 1], points[:, 2])
    return points.astype(np.float32), normals.reshape(-1, 3).astype(np.float32), colors.astype(np.float32), faces
