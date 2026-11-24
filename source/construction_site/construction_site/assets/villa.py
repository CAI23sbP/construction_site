"""Five-storey RC villa under construction (piloti parking on 1F, frame topped out to 5F).

Footprint x in [-6, 5], y in [-1, 8] (site frame), front (+ parking) faces south (-y).

State of works:
    1F  piloti: columns, stair/elevator core, parking bays, open for driving through
    2F  brick facade + glazed windows (south/east), concrete walls north/west
    3F  brick facade, window openings not yet glazed
    4F  concrete block infill, open window holes
    5F  columns in euroform, shoring props + roof deck formwork (west half), rebar mat on deck,
        starter bars on the east columns, temporary guard rails
Outside: system scaffolding with dust netting (south + east faces), material hoist on the west face.
"""

from __future__ import annotations

from .builder import SiteBuilder

X0, X1, Y0, Y1 = -6.0, 5.0, -1.0, 8.0
COLS_X = (-5.8, -2.4, 1.2, 4.8)
COLS_Y = (-0.8, 3.6, 7.8)
FLOOR_H = 2.9
SLAB_T = 0.2
GROUND_TOP = 0.05
CORE = (-6.0, -2.6, 4.4, 8.0)  # stair + elevator core (x0, x1, y0, y1)


def level(k: int) -> float:
    """Top-of-slab height of floor k (1 = ground floor)."""
    return GROUND_TOP + (k - 1) * FLOOR_H


def _columns(b, g, z0, h, material="concrete"):
    for x in COLS_X:
        for y in COLS_Y:
            b.box(g, "column", (0.45, 0.45, h), (x, y, z0 + h / 2), material)


def _slab_with_beams(b, g, k):
    top = level(k)
    cx, cy = (X0 + X1) / 2, (Y0 + Y1) / 2
    b.box(g, "slab", (X1 - X0 + 0.2, Y1 - Y0 + 0.2, SLAB_T), (cx, cy, top - SLAB_T / 2), "concrete")
    # drop beams along the column lines
    for y in COLS_Y:
        b.box(g, "beam", (X1 - X0, 0.35, 0.35), (cx, y, top - SLAB_T - 0.175), "concrete")
    for x in COLS_X:
        b.box(g, "beam", (0.35, Y1 - Y0, 0.35), (x, cy, top - SLAB_T - 0.175), "concrete")
    # slab edge band (slightly proud, reads as floor line on the facade)
    b.box(g, "edge", (X1 - X0 + 0.26, 0.06, 0.32), (cx, Y0 - 0.13, top - 0.16), "concrete_dark", collide=False)


def _core(b, g, z0, h, ground_floor):
    cx0, cx1, cy0, cy1 = CORE
    t = 0.2
    # interior walls of the core (with door on the south wall)
    b.wall(g, "core_wall", (cx0, cy0 + t / 2), (cx1, cy0 + t / 2), z0, h, t, "concrete",
           openings=[(2.3, 1.1, 0.0, 2.1)])
    b.wall(g, "core_wall", (cx1 - t / 2, cy0), (cx1 - t / 2, cy1), z0, h, t, "concrete")
    # elevator shaft partition
    b.wall(g, "core_wall", (cx0, 6.2), (cx0 + 1.8, 6.2), z0, h, t, "concrete")
    if ground_floor:
        # piloti: the core needs its own outer walls
        b.wall(g, "core_wall", (cx0 + t / 2, cy0), (cx0 + t / 2, cy1), z0, h, t, "concrete")
        b.wall(g, "core_wall", (cx0, cy1 - t / 2), (cx1, cy1 - t / 2), z0, h, t, "concrete",
               openings=[(2.5, 1.2, 0.0, 2.2)])
        # entrance canopy
        b.box(g, "canopy", (1.8, 1.0, 0.12), (cx0 + 2.3, cy0 - 0.5, z0 + 2.4), "concrete_dark")


def _facade(b, g, k, south, east, north_west, glazed):
    """Exterior walls of floor k. ``south``/``east``/``north_west`` are wall materials (None = no wall)."""
    z0, h, t = level(k), FLOOR_H - SLAB_T, 0.2
    glass = "glass" if glazed else None
    win_s = [(2.1, 1.8, 0.9, 2.2), (5.6, 1.8, 0.9, 2.2), (9.0, 1.5, 0.9, 2.2)]
    win_e = [(2.2, 1.2, 0.9, 2.1), (6.6, 1.2, 0.9, 2.1)]
    win_n = [(4.9, 0.9, 1.2, 2.1), (8.0, 0.9, 1.2, 2.1)]
    win_w = [(2.4, 1.2, 0.9, 2.1)]
    if south:
        b.wall(g, "wall_s", (X0, Y0 + t / 2), (X1, Y0 + t / 2), z0, h, t, south, win_s, glass)
    if east:
        b.wall(g, "wall_e", (X1 - t / 2, Y0), (X1 - t / 2, Y1), z0, h, t, east, win_e, glass)
    if north_west:
        b.wall(g, "wall_n", (X0, Y1 - t / 2), (X1, Y1 - t / 2), z0, h, t, north_west, win_n, glass)
        b.wall(g, "wall_w", (X0 + t / 2, Y0), (X0 + t / 2, Y1), z0, h, t, north_west, win_w, glass)


def _ground_floor(b, g):
    cx, cy = (X0 + X1) / 2, (Y0 + Y1) / 2
    b.box(g, "ground_slab", (X1 - X0 + 0.4, Y1 - Y0 + 0.4, 0.15), (cx, cy, GROUND_TOP - 0.075), "concrete")
    # chamfer ramp along the open (south) side so wheeled robots roll straight in
    b.ramp(g, "edge_ramp", (cx, Y0 - 0.2 - 0.45, 0.0), (cx, Y0 - 0.2, GROUND_TOP), X1 - X0 + 0.4, "concrete")
    b.ramp(g, "edge_ramp", (X1 + 0.2 + 0.45, 2.0, 0.0), (X1 + 0.2, 2.0, GROUND_TOP), 4.0, "concrete")
    _columns(b, g, GROUND_TOP, FLOOR_H - SLAB_T)
    _core(b, g, GROUND_TOP, FLOOR_H - SLAB_T, ground_floor=True)
    # parking bay lines under the piloti
    for x in (-2.4, 0.1, 2.6, 4.9):
        b.box(g, "bay_line", (0.1, 4.6, 0.005), (x, 1.3, GROUND_TOP + 0.003), "line_white", collide=False)
    b.box(g, "bay_line", (7.3, 0.1, 0.005), (1.25, 3.6, GROUND_TOP + 0.003), "line_white", collide=False)
    # wheel stops
    for x in (-1.15, 1.35, 3.75):
        b.box(g, "wheel_stop", (0.9, 0.15, 0.1), (x, 3.2, GROUND_TOP + 0.05), "concrete_dark")


def _top_floor_works(b, g):
    """5F: euroform on columns, shoring + deck formwork, rebar, guard rails."""
    z0 = level(5)
    h = FLOOR_H - SLAB_T
    deck_bottom = level(6) - SLAB_T
    # columns: west two lines cast, east two lines boxed in euroform
    for x in COLS_X:
        for y in COLS_Y:
            if x < 0:
                b.box(g, "column", (0.45, 0.45, h), (x, y, z0 + h / 2), "concrete")
            else:
                b.box(g, "column_form", (0.62, 0.62, h), (x, y, z0 + h / 2), "euroform")
                for dx in (-0.12, 0.12):
                    for dy in (-0.12, 0.12):
                        b.cyl(g, "starter", 0.011, 1.0, (x + dx, y + dy, z0 + h + 0.5), "rebar", collide=False)
    _core(b, g, z0, h, ground_floor=False)
    # shoring props under the deck (west half)
    xs = [-5.3 + 0.9 * i for i in range(6)]
    ys = [-0.3 + 1.0 * j for j in range(8)]
    for x in xs:
        for y in ys:
            if CORE[0] <= x <= CORE[1] and CORE[2] <= y <= CORE[3]:
                continue
            b.cyl(g, "prop", 0.03, deck_bottom - 0.14 - z0, (x, y, (z0 + deck_bottom - 0.14) / 2), "steel_pipe")
    # timber joists + coated plywood deck
    for x in xs:
        b.box(g, "joist", (0.09, Y1 - Y0, 0.09), (x, (Y0 + Y1) / 2, deck_bottom - 0.095), "timber")
    deck_x0, deck_x1 = X0, -0.6
    b.box(g, "deck", (deck_x1 - deck_x0, Y1 - Y0 + 0.2, 0.02),
          ((deck_x0 + deck_x1) / 2, (Y0 + Y1) / 2, deck_bottom - 0.04), "plywood")
    # edge forms around the deck
    b.box(g, "edge_form", (deck_x1 - deck_x0, 0.03, 0.25), ((deck_x0 + deck_x1) / 2, Y0 - 0.1, deck_bottom + 0.1),
          "plywood")
    # bottom rebar mat on the deck (two directions)
    for i in range(int((deck_x1 - deck_x0 - 0.3) / 0.3) + 1):
        x = deck_x0 + 0.15 + 0.3 * i
        b.cyl(g, "rebar_y", 0.008, Y1 - Y0 - 0.2, (x, (Y0 + Y1) / 2, deck_bottom + 0.03), "rebar", axis="Y",
              collide=False)
    for j in range(int((Y1 - Y0 - 0.3) / 0.3) + 1):
        y = Y0 + 0.15 + 0.3 * j
        b.cyl(g, "rebar_x", 0.008, deck_x1 - deck_x0 - 0.2, ((deck_x0 + deck_x1) / 2, y, deck_bottom + 0.046),
              "rebar", axis="X", collide=False)
    # temporary guard rails on the open slab edges (north + west; south/east have scaffolding)
    for z in (z0 + 0.5, z0 + 1.1):
        b.cyl(g, "guard_rail", 0.024, X1 - X0, ((X0 + X1) / 2, Y1 + 0.05, z), "safety_yellow", axis="X")
        b.cyl(g, "guard_rail", 0.024, Y1 - Y0, (X0 - 0.05, (Y0 + Y1) / 2, z), "safety_yellow", axis="Y")
    for x in (X0 + 2.0 * i for i in range(6)):
        b.cyl(g, "guard_post", 0.025, 1.2, (x, Y1 + 0.05, z0 + 0.6), "safety_yellow")
    for y in (Y0 + 2.25 * i for i in range(5)):
        b.cyl(g, "guard_post", 0.025, 1.2, (X0 - 0.05, y, z0 + 0.6), "safety_yellow")
    # materials staged on the slab
    b.box(g, "rebar_stock", (3.0, 0.4, 0.12), (2.5, 2.2, z0 + 0.06), "rebar")
    b.box(g, "form_stack", (1.2, 0.6, 0.5), (2.6, 5.6, z0 + 0.25), "euroform")
    b.box(g, "plywood_stack", (2.44, 1.22, 0.2), (1.4, 0.6, z0 + 0.1), "plywood")


def _scaffold_run(b, g, start, end, outward, top_z, levels, bay=1.83, depth=0.9, gap=0.3, net_from=2.0):
    """System scaffold along an axis-aligned facade line from ``start`` to ``end``.

    ``outward``: unit (nx, ny) pointing away from the building. Ground level is kept open (no low
    ledgers) so robots can pass between the standards.
    """
    (sx, sy), (ex, ey) = start, end
    nx, ny = outward
    length = abs(ex - sx) + abs(ey - sy)
    ux, uy = (ex - sx) / length, (ey - sy) / length
    n_bays = max(1, round(length / bay))
    bay = length / n_bays
    r = 0.024

    def pt(a, d):  # a: distance along facade, d: distance out from the facade
        return (sx + ux * a + nx * d, sy + uy * a + ny * d)

    rows = (gap, gap + depth)
    for i in range(n_bays + 1):
        for d in rows:
            x, y = pt(i * bay, d)
            b.cyl(g, "standard", r, top_z, (x, y, top_z / 2), "steel_pipe")
            b.box(g, "base_jack", (0.15, 0.15, 0.04), (x, y, 0.02), "steel_dark", collide=False)
    for z in levels:
        for d in rows:
            p0, p1 = pt(0, d), pt(length, d)
            b.segment(g, "ledger", (p0[0], p0[1], z), (p1[0], p1[1], z), r, "steel_pipe")
        p0, p1 = pt(0, gap + depth), pt(length, gap + depth)
        b.segment(g, "guard_rail", (p0[0], p0[1], z + 1.0), (p1[0], p1[1], z + 1.0), r, "steel_pipe")
        b.segment(g, "mid_rail", (p0[0], p0[1], z + 0.5), (p1[0], p1[1], z + 0.5), r, "steel_pipe", collide=False)
        for i in range(n_bays + 1):
            p0, p1 = pt(i * bay, gap), pt(i * bay, gap + depth)
            b.segment(g, "transom", (p0[0], p0[1], z), (p1[0], p1[1], z), r, "steel_pipe")
        for i in range(n_bays):
            c = pt((i + 0.5) * bay, gap + depth / 2)
            size = (bay - 0.05, depth - 0.1, 0.04) if abs(ux) > 0.5 else (depth - 0.1, bay - 0.05, 0.04)
            b.box(g, "deck", size, (c[0], c[1], z + r + 0.02), "steel_pipe")
    # diagonal braces on the outer face, alternating
    for i in range(n_bays):
        for k in range(len(levels) - 1):
            a0, a1 = (i * bay, (i + 1) * bay) if (i + k) % 2 == 0 else ((i + 1) * bay, i * bay)
            p0, p1 = pt(a0, gap + depth + 0.05), pt(a1, gap + depth + 0.05)
            b.segment(g, "brace", (p0[0], p0[1], levels[k]), (p1[0], p1[1], levels[k + 1]), r * 0.8, "steel_pipe",
                      collide=False)
    # dust netting on the outer face (visual only)
    c = pt(length / 2, gap + depth + 0.12)
    net_h = top_z - net_from
    size = (length, 0.01, net_h) if abs(ux) > 0.5 else (0.01, length, net_h)
    b.box(g, "netting", size, (c[0], c[1], net_from + net_h / 2), "netting", collide=False)


def _hoist(b, g):
    """Construction material hoist: lattice mast tied to the west face + cage at ground level."""
    mx, my = X0 - 0.9, 1.6
    H = level(6) + 2.0
    s = 0.45
    for dx in (-s / 2, s / 2):
        for dy in (-s / 2, s / 2):
            b.cyl(g, "mast_chord", 0.03, H, (mx + dx, my + dy, H / 2), "safety_yellow")
    for k in range(int(H / 1.5)):
        z = 0.75 + 1.5 * k
        b.box(g, "mast_lacing", (s, s, 0.04), (mx, my, z), "safety_yellow", collide=False)
    for k in range(2, 6):
        b.segment(g, "tie", (mx + s / 2, my, level(k) - 0.4), (X0, my, level(k) - 0.4), 0.03, "steel_dark",
                  collide=False)
    # cage parked at the bottom, landing gate
    b.box(g, "cage", (1.5, 2.2, 2.3), (mx - 1.0, my, 0.25 + 1.15), "paint_gray")
    b.box(g, "cage_door", (0.03, 1.6, 2.0), (mx - 1.77, my, 1.3), "safety_yellow", collide=False)
    b.box(g, "base_frame", (2.8, 2.8, 0.25), (mx - 0.6, my, 0.125), "steel_dark")
    for y in (my - 1.3, my + 1.3):
        b.box(g, "base_fence", (2.6, 0.04, 1.8), (mx - 0.6, y, 0.9 + 0.25), "steel_pipe", collide=False)


def build_villa(b: SiteBuilder, parent=None):
    g = b.group("Villa", parent=parent)
    gf = b.group("F1_piloti", parent=g)
    _ground_floor(b, gf)
    finishes = {
        2: ("brick_facade", "brick_facade", "concrete", True),
        3: ("brick_facade", "brick_facade", "concrete", False),
        4: ("block", "block", "block", False),
    }
    for k in range(2, 6):
        fg = b.group(f"F{k}", parent=g)
        _slab_with_beams(b, fg, k)
        if k in finishes:
            _columns(b, fg, level(k), FLOOR_H - SLAB_T)
            _core(b, fg, level(k), FLOOR_H - SLAB_T, ground_floor=False)
            _facade(b, fg, k, *finishes[k])
        else:
            _top_floor_works(b, fg)

    sc = b.group("Scaffolding", parent=g)
    levels = [level(k) for k in range(2, 6)] + [level(6) - 0.2]
    top = level(6) + 1.2
    _scaffold_run(b, sc, (X0 - 0.3, Y0), (X1 + 1.2, Y0), (0.0, -1.0), top, levels)
    _scaffold_run(b, sc, (X1, Y0 - 1.2), (X1, Y1 + 0.3), (1.0, 0.0), top, levels)
    _hoist(b, b.group("Hoist", parent=g))
    return g
