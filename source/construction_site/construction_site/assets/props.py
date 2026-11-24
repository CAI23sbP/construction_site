"""Reusable props: vehicles, site equipment, stacked materials and street furniture.

Every function builds in a local frame (x forward, z up, ground at z = 0) inside a new group.
"""

from __future__ import annotations

import math
import random

from .builder import SiteBuilder

# ---------------------------------------------------------------------------
# Vehicles
# ---------------------------------------------------------------------------


def _wheel(b, g, x, y, r, w, collide=True):
    b.cyl(g, "tyre", r, w, (x, y, r), "tyre", axis="Y", collide=collide)
    side = 1 if y > 0 else -1
    b.cyl(g, "rim", r * 0.6, 0.02, (x, y + side * (w / 2 + 0.005), r), "rim", axis="Y", collide=False)


def car(b: SiteBuilder, pos, yaw, paint="paint_white", kind="sedan", parent=None):
    """Passenger car. ``kind``: 'sedan' | 'suv' | 'hatch'."""
    g = b.group(f"car_{kind}", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    spec = {
        #        L     W     r     body_z0 body_z1 roof_z  cab_x0  cab_x1  wind_x  rear_x
        "sedan": (4.80, 1.85, 0.32, 0.30, 0.92, 1.44, -1.30, 0.40, 1.35, -2.00),
        "suv": (4.65, 1.90, 0.36, 0.36, 1.02, 1.72, -2.20, 0.45, 1.30, -2.28),
        "hatch": (4.00, 1.75, 0.31, 0.30, 0.90, 1.50, -1.80, 0.30, 1.15, -1.95),
    }[kind]
    L, W, r, z0, z1, zr, cx0, cx1, wx, rx = spec
    wb = L * 0.3
    for x in (wb, -wb):
        for y in (W / 2 - 0.13, -W / 2 + 0.13):
            _wheel(b, g, x, y, r, 0.22)
    b.box(g, "body", (L, W, z1 - z0), (0.0, 0.0, (z0 + z1) / 2), paint)
    for x in (L / 2 + 0.02, -L / 2 - 0.02):
        b.box(g, "bumper", (0.1, W - 0.02, 0.22), (x, 0.0, z0 + 0.12), "steel_dark")
    # greenhouse: glass box + roof + sloped front/rear glass
    b.box(g, "cabin", (cx1 - cx0, W - 0.24, zr - z1), ((cx0 + cx1) / 2, 0.0, (z1 + zr) / 2), "car_glass")
    b.box(g, "roof", (cx1 - cx0 + 0.1, W - 0.2, 0.06), ((cx0 + cx1) / 2, 0.0, zr + 0.01), paint)
    b.beam(g, "windshield", (wx, 0.0, z1 + 0.01), (cx1, 0.0, zr - 0.01), W - 0.26, 0.04, "car_glass")
    if rx < cx0 - 0.05:
        b.beam(g, "rear_glass", (cx0, 0.0, zr - 0.01), (rx, 0.0, z1 + 0.01), W - 0.26, 0.04, "car_glass")
    # pillars so the glass box reads as a cabin
    for y in (W / 2 - 0.13, -W / 2 + 0.13):
        b.box(g, "pillar", (0.08, 0.04, zr - z1), ((cx0 + cx1) / 2, y, (z1 + zr) / 2), paint, collide=False)
    # lights, grille, mirrors
    for y in (W / 2 - 0.28, -W / 2 + 0.28):
        b.box(g, "headlight", (0.04, 0.38, 0.1), (L / 2 + 0.005, y, z1 - 0.14), "headlight", collide=False)
        b.box(g, "taillight", (0.04, 0.34, 0.1), (-L / 2 - 0.005, y, z1 - 0.12), "taillight", collide=False)
        b.box(g, "mirror", (0.08, 0.14, 0.09), (cx1 - 0.05, math.copysign(W / 2 + 0.06, y), z1 + 0.1), paint,
              collide=False)
    b.box(g, "grille", (0.03, 0.7, 0.14), (L / 2 + 0.005, 0.0, z1 - 0.24), "steel_dark", collide=False)
    b.box(g, "plate", (0.02, 0.52, 0.11), (L / 2 + 0.06, 0.0, z0 + 0.12), "safety_white", collide=False)
    b.box(g, "plate", (0.02, 0.52, 0.11), (-L / 2 - 0.06, 0.0, z0 + 0.3), "safety_white", collide=False)
    return g


def small_truck(b: SiteBuilder, pos, yaw, parent=None, load=True):
    """1-ton cab-over pickup truck with a drop-side bed."""
    g = b.group("small_truck", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    L, W = 5.1, 1.74
    for x in (1.85, -1.2):
        for y in (0.72, -0.72):
            _wheel(b, g, x, y, 0.3, 0.2)
    b.box(g, "chassis", (4.6, 0.9, 0.2), (-0.1, 0.0, 0.5), "steel_dark")
    # cab
    b.box(g, "cab", (1.25, W, 1.35), (1.92, 0.0, 1.27), "paint_white")
    b.box(g, "cab_roof", (1.1, W - 0.06, 0.12), (1.88, 0.0, 2.0), "paint_white")
    b.box(g, "windshield", (0.04, W - 0.2, 0.62), (2.55, 0.0, 1.6), "car_glass", collide=False)
    for y in (W / 2 + 0.005, -W / 2 - 0.005):
        b.box(g, "side_window", (0.55, 0.02, 0.5), (2.12, y, 1.6), "car_glass", collide=False)
        b.box(g, "mirror", (0.06, 0.1, 0.25), (2.5, math.copysign(W / 2 + 0.12, y), 1.55), "steel_dark",
              collide=False)
    b.box(g, "bumper", (0.12, W, 0.2), (2.58, 0.0, 0.65), "steel_dark")
    for y in (0.6, -0.6):
        b.box(g, "headlight", (0.03, 0.3, 0.12), (2.555, y, 0.85), "headlight", collide=False)
    # bed with drop sides
    b.box(g, "bed", (3.6, W, 0.08), (-0.75, 0.0, 0.84), "paint_gray")
    for y in (W / 2 - 0.02, -W / 2 + 0.02):
        b.box(g, "gate", (3.6, 0.04, 0.38), (-0.75, y, 1.07), "paint_silver")
    b.box(g, "gate", (0.04, W, 0.38), (-2.55, 0.0, 1.07), "paint_silver")
    b.box(g, "guard", (0.06, W, 0.75), (1.07, 0.0, 1.25), "paint_silver")
    if load:
        for i in range(3):
            for j in range(2):
                b.box(g, "bag", (0.5, 0.4, 0.12), (-0.2 - 0.55 * i, -0.25 + 0.5 * j, 0.94), "cement_bag")
        b.box(g, "panels", (1.2, 0.6, 0.3), (-1.9, 0.0, 1.03), "euroform")
    return g


def mixer_truck(b: SiteBuilder, pos, yaw, parent=None):
    """Ready-mix concrete truck (three axles, inclined drum)."""
    g = b.group("mixer_truck", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    W = 2.45
    for x in (3.05, -1.55, -2.95):
        for y in (1.0, -1.0):
            _wheel(b, g, x, y, 0.52, 0.36)
    b.box(g, "chassis", (7.6, 1.0, 0.35), (-0.2, 0.0, 0.95), "steel_dark")
    for x in (3.05, -2.25):
        for y in (1.0, -1.0):
            b.box(g, "fender", (1.3 if x > 0 else 2.6, 0.42, 0.06), (x, y, 1.12), "steel_dark", collide=False)
    # cab
    b.box(g, "cab", (1.7, W, 1.9), (3.4, 0.0, 2.1), "paint_white")
    b.box(g, "cab_roof", (1.5, W - 0.1, 0.3), (3.3, 0.0, 3.2), "paint_white")
    b.box(g, "windshield", (0.04, W - 0.25, 0.85), (4.26, 0.0, 2.45), "car_glass", collide=False)
    for y in (W / 2 + 0.005, -W / 2 - 0.005):
        b.box(g, "side_window", (0.7, 0.02, 0.7), (3.7, y, 2.5), "car_glass", collide=False)
    b.box(g, "bumper", (0.15, W, 0.35), (4.28, 0.0, 0.95), "steel_dark")
    b.box(g, "grille", (0.03, 1.2, 0.55), (4.26, 0.0, 1.55), "steel_dark", collide=False)
    for y in (0.95, -0.95):
        b.box(g, "headlight", (0.03, 0.28, 0.16), (4.36, y, 1.05), "headlight", collide=False)
        b.box(g, "taillight", (0.03, 0.2, 0.12), (-4.0, y, 1.0), "taillight", collide=False)
    # water tank, drum, hopper, chute
    b.cyl(g, "water_tank", 0.35, 1.0, (2.25, 0.0, 1.55), "paint_silver", axis="Y")
    b.box(g, "drum_frame", (0.3, 1.6, 1.2), (1.75, 0.0, 1.7), "steel_dark")
    b.segment(g, "drum", (1.55, 0.0, 2.15), (-2.6, 0.0, 2.95), 1.15, "mixer_drum")
    for t in (0.3, 0.65):
        p0 = (1.55 + t * (-4.15) + 0.12, 0.0, 2.15 + t * 0.8 + 0.023)
        p1 = (1.55 + t * (-4.15) - 0.12, 0.0, 2.15 + t * 0.8 - 0.023)
        b.segment(g, "stripe", p0, p1, 1.16, "safety_white", collide=False)
    b.segment(g, "drum_neck", (-2.6, 0.0, 2.95), (-3.25, 0.0, 3.1), 0.65, "mixer_drum")
    b.box(g, "hopper", (0.6, 0.8, 0.5), (-3.45, 0.0, 3.25), "steel_dark")
    b.beam(g, "chute", (-3.5, 0.0, 2.4), (-4.4, 0.0, 1.9), 0.4, 0.06, "steel_dark")
    b.box(g, "rear_frame", (0.3, 1.4, 1.6), (-3.55, 0.0, 1.9), "steel_dark")
    return g


def excavator(b: SiteBuilder, pos, yaw, parent=None):
    """Mini excavator; boom reaching forward (+x) with the bucket on the ground ~3 m ahead."""
    ex = b.group("excavator", pos=pos, yaw=yaw, parent=parent, on_ground=True)

    def link(name, p0, p1, y, thickness, width, material, cylinder=False):
        if cylinder:
            return b.segment(ex, name, (p0[0], y, p0[1]), (p1[0], y, p1[1]), thickness, material)
        return b.beam(ex, name, (p0[0], y, p0[1]), (p1[0], y, p1[1]), width, thickness, material)

    for y in (-0.6, 0.6):
        b.box(ex, "track", (1.6, 0.35, 0.45), (0.0, y, 0.225), "rubber")
        for x in (-0.8, 0.8):
            b.cyl(ex, "track_end", 0.225, 0.35, (x, y, 0.225), "rubber", axis="Y")
        for x in (-0.5, 0.0, 0.5):
            b.cyl(ex, "roller", 0.09, 0.37, (x, y, 0.12), "steel_pipe", axis="Y", collide=False)
    b.box(ex, "frame", (1.4, 0.85, 0.3), (0.0, 0.0, 0.35), "concrete_dark")
    b.box(ex, "blade", (0.08, 1.6, 0.35), (1.18, 0.0, 0.2), "safety_yellow")
    b.cyl(ex, "swing_bearing", 0.55, 0.12, (0.0, 0.0, 0.56), "concrete_dark")
    b.box(ex, "house", (1.7, 1.45, 0.55), (-0.1, 0.0, 0.895), "safety_yellow")
    b.box(ex, "counterweight", (0.35, 1.45, 0.6), (-1.05, 0.0, 0.92), "concrete_dark")
    b.box(ex, "hood", (0.85, 0.6, 0.25), (-0.45, -0.38, 1.295), "safety_yellow")
    b.cyl(ex, "exhaust", 0.04, 0.4, (-0.3, -0.55, 1.6), "rubber", collide=False)
    b.box(ex, "cab", (0.95, 0.72, 1.1), (0.15, 0.33, 1.72), "glass")
    b.box(ex, "cab_roof", (1.05, 0.8, 0.07), (0.15, 0.33, 2.305), "safety_yellow")
    for x in (-0.32, 0.62):
        for y in (-0.02, 0.68):
            b.box(ex, "cab_pillar", (0.05, 0.05, 1.1), (x, y, 1.72), "safety_yellow", collide=False)
    y = -0.2
    pivot, elbow, boom_tip, bucket_pin = (0.75, 1.0), (1.74, 1.99), (2.65, 1.57), (2.98, 0.6)
    b.box(ex, "boom_mount", (0.35, 0.35, 0.4), (0.7, y, 0.95), "safety_yellow")
    link("boom", pivot, elbow, y, 0.26, 0.22, "safety_yellow")
    link("boom", elbow, boom_tip, y, 0.24, 0.22, "safety_yellow")
    link("arm", boom_tip, bucket_pin, y, 0.2, 0.18, "safety_yellow")
    link("boom_cylinder", (0.85, 0.75), (1.55, 1.6), y, 0.055, 0.0, "steel_pipe", cylinder=True)
    link("arm_cylinder", (1.74, 2.12), (2.7, 1.72), y, 0.045, 0.0, "steel_pipe", cylinder=True)
    link("bucket_cylinder", (2.75, 1.5), (3.05, 0.75), y, 0.04, 0.0, "steel_pipe", cylinder=True)
    bk = b.group("bucket", pos=(bucket_pin[0], y, bucket_pin[1]), parent=ex)
    b.box(bk, "back", (0.06, 0.6, 0.5), (0.18, 0.0, -0.22), "safety_yellow", pitch=-0.35)
    b.box(bk, "floor", (0.42, 0.6, 0.06), (0.05, 0.0, -0.46), "safety_yellow", pitch=0.2)
    for sy in (-0.3, 0.3):
        b.box(bk, "side", (0.42, 0.03, 0.45), (0.08, sy, -0.26), "safety_yellow")
    for k in range(5):
        b.box(bk, "tooth", (0.1, 0.05, 0.04), (-0.18, -0.24 + 0.12 * k, -0.5), "steel_pipe", pitch=0.2,
              collide=False)
    return ex


# ---------------------------------------------------------------------------
# Site equipment
# ---------------------------------------------------------------------------


def site_office(b: SiteBuilder, pos, yaw, parent=None):
    """Container site office (3 x 6 m) on sleepers with door, windows, AC unit and steps (+y = front)."""
    g = b.group("site_office", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    L, W, H, z0 = 6.0, 2.6, 2.6, 0.2
    for x in (-2.5, 0.0, 2.5):
        b.box(g, "sleeper", (0.25, W + 0.2, z0), (x, 0.0, z0 / 2), "concrete_dark")
    b.box(g, "body", (L, W, H), (0.0, 0.0, z0 + H / 2), "container")
    b.box(g, "roof_trim", (L + 0.06, W + 0.06, 0.12), (0.0, 0.0, z0 + H + 0.06), "container_trim")
    b.box(g, "base_trim", (L + 0.06, W + 0.06, 0.15), (0.0, 0.0, z0 + 0.075), "container_trim")
    f = W / 2 + 0.01
    b.box(g, "door", (0.9, 0.03, 2.0), (-1.9, f, z0 + 1.05), "door")
    for x in (-0.3, 1.6):
        b.box(g, "window", (1.2, 0.03, 0.9), (x, f, z0 + 1.55), "glass")
        b.box(g, "window", (1.2, 0.03, 0.9), (x, -f, z0 + 1.55), "glass")
    b.box(g, "ac_unit", (0.8, 0.3, 0.6), (2.4, f + 0.16, z0 + 0.3), "safety_white")
    for k in range(2):
        b.box(g, "step", (1.0, 0.3, 0.1), (-1.9, f + 0.16 + 0.3 * (1 - k), 0.1 * (k + 1)), "steel_dark")
    b.box(g, "sign", (1.6, 0.03, 0.4), (0.6, f + 0.01, z0 + 2.3), "sign_green", collide=False)
    return g


def portable_toilet(b: SiteBuilder, pos, yaw, parent=None):
    g = b.group("toilet", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    b.box(g, "body", (1.1, 1.1, 2.2), (0.0, 0.0, 1.1), "toilet")
    b.box(g, "roof", (1.15, 1.15, 0.08), (0.0, 0.0, 2.24), "safety_white")
    b.box(g, "door", (0.03, 0.75, 1.9), (0.565, 0.0, 1.0), "safety_white", collide=False)
    return g


def water_tank(b: SiteBuilder, pos, parent=None):
    g = b.group("water_tank", pos=pos, parent=parent, on_ground=True)
    b.box(g, "stand", (1.2, 1.2, 0.3), (0.0, 0.0, 0.15), "pallet")
    b.cyl(g, "tank", 0.55, 1.2, (0.0, 0.0, 0.9), "water_tank")
    b.cyl(g, "lid", 0.2, 0.08, (0.0, 0.0, 1.54), "water_tank", collide=False)
    return g


def notice_board(b: SiteBuilder, pos, yaw, parent=None):
    """Safety notice board (two posts, yellow header, white panels)."""
    g = b.group("notice_board", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    for x in (-0.9, 0.9):
        b.cyl(g, "post", 0.04, 2.2, (x, 0.0, 1.1), "steel_pipe")
    b.box(g, "board", (2.0, 0.05, 1.1), (0.0, 0.0, 1.45), "safety_white")
    b.box(g, "header", (2.0, 0.06, 0.25), (0.0, 0.0, 2.1), "sign_board")
    for i in range(3):
        b.box(g, "poster", (0.55, 0.02, 0.75), (-0.62 + 0.62 * i, -0.035, 1.42), "sign_green", collide=False)
    return g


def traffic_cone(b: SiteBuilder, pos, parent=None, dynamic=False):
    g = b.group("cone", pos=pos, parent=parent, mass=1.5 if dynamic else None, on_ground=True)
    b.box(g, "base", (0.36, 0.36, 0.03), (0.0, 0.0, 0.015), "rubber")
    b.cone(g, "body", 0.15, 0.68, (0.0, 0.0, 0.37), "safety_orange")
    b.cyl(g, "band", 0.086, 0.08, (0.0, 0.0, 0.42), "safety_white", collide=False)
    return g


def drum(b: SiteBuilder, pos, parent=None, dynamic=False):
    g = b.group("drum", pos=pos, parent=parent, mass=8.0 if dynamic else None, on_ground=True)
    for k in range(4):
        b.cyl(g, "band", 0.29, 0.22, (0.0, 0.0, 0.11 + 0.22 * k), "safety_orange" if k % 2 == 0 else "safety_white")
    return g


def water_barrier(b: SiteBuilder, pos, yaw, color="safety_red", parent=None):
    """Plastic water-filled road barrier (~1.2 m long)."""
    g = b.group("water_barrier", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    b.box(g, "base", (1.2, 0.5, 0.35), (0.0, 0.0, 0.175), color)
    b.box(g, "top", (1.15, 0.25, 0.45), (0.0, 0.0, 0.57), color)
    return g


def wheelbarrow(b: SiteBuilder, pos, yaw, parent=None):
    g = b.group("wheelbarrow", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    b.cyl(g, "wheel", 0.18, 0.08, (0.55, 0.0, 0.18), "rubber", axis="Y")
    b.box(g, "tray", (0.75, 0.55, 0.25), (0.15, 0.0, 0.5), "paint_blue")
    for y in (-0.22, 0.22):
        b.cyl(g, "handle", 0.02, 1.3, (-0.05, y, 0.42), "steel_pipe", axis="X", pitch=0.2)
        b.box(g, "leg", (0.03, 0.03, 0.32), (-0.25, y, 0.16), "steel_pipe")
    return g


# ---------------------------------------------------------------------------
# Stacked materials
# ---------------------------------------------------------------------------


def pallet(b: SiteBuilder, pos, yaw=0.0, parent=None, on_ground=True):
    """1.1 x 1.1 wooden pallet; returns (group, top height)."""
    p = b.group("pallet", pos=pos, yaw=yaw, parent=parent, on_ground=on_ground)
    for y in (-0.48, 0.0, 0.48):
        b.box(p, "runner", (1.1, 0.12, 0.1), (0.0, y, 0.05), "pallet")
    for i in range(6):
        b.box(p, "deck", (0.13, 1.1, 0.025), (-0.48 + i * 0.192, 0.0, 0.1125), "pallet", collide=False)
    b.box(p, "deck_collider", (1.1, 1.1, 0.025), (0.0, 0.0, 0.1125), "pallet")
    return p, 0.125


def brick_pallet(b, pos, yaw=0.0, parent=None):
    p, top = pallet(b, pos, yaw, parent)
    b.box(p, "bricks", (1.0, 1.0, 0.75), (0.0, 0.0, top + 0.375), "brick")
    for y in (-0.3, 0.3):
        b.box(p, "strap", (1.02, 0.03, 0.77), (0.0, y, top + 0.375), "rubber", collide=False)
    return p


def block_pallet(b, pos, yaw=0.0, parent=None, layers=4):
    """Hollow concrete blocks (390 x 190 x 190) stacked."""
    p, top = pallet(b, pos, yaw, parent)
    for k in range(layers):
        b.box(p, "blocks", (1.04, 1.0, 0.19), (0.0, 0.0, top + 0.095 + 0.195 * k), "block")
    return p


def cement_pallet(b, pos, yaw=0.0, parent=None, layers=5, rng=None):
    rng = rng or random.Random(0)
    p, top = pallet(b, pos, yaw, parent)
    for layer in range(layers):
        for i in range(2):
            for j in range(2):
                x = -0.26 + 0.52 * i + (0.03 if layer % 2 else 0.0)
                y = -0.23 + 0.46 * j
                b.box(p, "bag", (0.5, 0.44, 0.12), (x, y, top + 0.06 + layer * 0.12), "cement_bag",
                      yaw=rng.uniform(-0.06, 0.06))
    return p


def jumbo_bag(b, pos, yaw=0.0, parent=None, fill="sand"):
    """1 m^3 bulk bag (톤백) with lifting loops; ``fill`` is the material visible on top."""
    g = b.group("jumbo_bag", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    b.box(g, "bag", (0.95, 0.95, 0.9), (0.0, 0.0, 0.45), "jumbo_bag")
    b.box(g, "fill", (0.85, 0.85, 0.06), (0.0, 0.0, 0.92), fill, collide=False)
    for x in (-0.42, 0.42):
        for y in (-0.42, 0.42):
            b.box(g, "loop", (0.05, 0.05, 0.25), (x, y, 1.0), "jumbo_bag", collide=False)
    return g


def euroform_stack(b, pos, yaw=0.0, parent=None, panels=10):
    """Euroform panels (600 x 1200) stacked flat on timber bearers."""
    g = b.group("euroform_stack", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    for x in (-0.45, 0.45):
        b.box(g, "bearer", (0.09, 0.7, 0.09), (x, 0.0, 0.045), "timber")
    for k in range(panels):
        z = 0.09 + 0.065 * k + 0.0325
        b.box(g, "panel", (1.2, 0.6, 0.063), (0.01 * (k % 2), 0.0, z), "euroform")
    b.box(g, "face", (1.18, 0.58, 0.004), (0.0, 0.0, 0.09 + 0.065 * panels + 0.002), "plywood", collide=False)
    return g


def plywood_stack(b, pos, yaw=0.0, parent=None, height=0.45):
    g = b.group("plywood_stack", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    for x in (-0.9, 0.0, 0.9):
        b.box(g, "bearer", (0.09, 1.2, 0.09), (x, 0.0, 0.045), "timber")
    b.box(g, "sheets", (2.44, 1.22, height), (0.0, 0.0, 0.09 + height / 2), "plywood")
    return g


def timber_stack(b, pos, yaw=0.0, parent=None, layers=4, count=6, length=3.6):
    """Stack of 90 x 90 lumber (각재) with spacers."""
    g = b.group("timber_stack", pos=pos, yaw=yaw, parent=parent, on_ground=True)
    for x in (-length / 3, length / 3):
        b.box(g, "bearer", (0.09, 0.12 * count + 0.1, 0.09), (x, 0.0, 0.045), "timber")
    for k in range(layers):
        b.box(g, "layer", (length, 0.11 * count, 0.09), (0.0, 0.0, 0.135 + 0.09 * k), "timber")
    return g


def pipe_bundle(b, pos, yaw=0.0, parent=None, length=3.0, rows=3, radius=0.03, material="steel_pipe",
                name="pipe_bundle"):
    """Bundle of lying pipes / props / rebar along local x, on two sleepers."""
    g = b.group(name, pos=pos, yaw=yaw, parent=parent, on_ground=True)
    width = (2 * rows + 1) * radius * 2.1
    for x in (-length / 3, length / 3):
        b.box(g, "sleeper", (0.1, width + 0.2, 0.1), (x, 0.0, 0.05), "timber")
    for layer in range(rows):
        n = 2 * rows - layer
        for j in range(n):
            y = (j - (n - 1) / 2) * 2.1 * radius
            b.cyl(g, "bar", radius, length, (0.0, y, 0.1 + radius + layer * 1.8 * radius), material, axis="X")
    return g


def shoring_props_bundle(b, pos, yaw=0.0, parent=None):
    """Steel shoring props (동바리) lying in a rack."""
    g = pipe_bundle(b, pos, yaw, parent, length=3.2, rows=3, radius=0.03, material="steel_pipe",
                    name="props_bundle")
    for x in (-1.2, 1.2):
        for y in (-0.3, 0.3):
            b.box(g, "rack_post", (0.05, 0.05, 0.6), (x, y, 0.3), "safety_yellow")
    return g


def sand_pile(b, pos, radius=1.4, height=0.9, material="sand", parent=None):
    g = b.group("pile", pos=pos, parent=parent, on_ground=True)
    b.cone(g, "pile", radius, height, (0.0, 0.0, height / 2 - 0.05), material)
    return g


def rubble_heap(b, pos, radius=1.8, count=40, seed=0, parent=None):
    """Demolition debris: concrete chunks, bricks and a slab piece on a dirt cone."""
    rng = random.Random(seed)
    g = b.group("rubble", pos=pos, parent=parent, on_ground=True)
    b.cone(g, "base", radius, radius * 0.45, (0.0, 0.0, radius * 0.225 - 0.05), "concrete_old")
    for _ in range(count):
        r = radius * math.sqrt(rng.random())
        a = rng.uniform(0, 2 * math.pi)
        x, y = r * math.cos(a), r * math.sin(a)
        z = max(0.0, radius * 0.45 * (1 - r / radius)) + 0.05
        s = rng.uniform(0.15, 0.5)
        mat = rng.choice(["concrete_old", "concrete_old", "brick", "block", "concrete_dark"])
        b.box(g, "chunk", (s, s * rng.uniform(0.5, 1.0), s * rng.uniform(0.3, 0.7)), (x, y, z), mat,
              yaw=rng.uniform(0, math.pi), pitch=rng.uniform(-0.5, 0.5), roll=rng.uniform(-0.5, 0.5))
    b.box(g, "slab_piece", (1.2, 0.8, 0.12), (radius * 0.6, 0.0, 0.2), "concrete_old", yaw=0.4, pitch=0.25)
    return g


def tree(b, pos, height=4.5, crown=1.4, parent=None, collide_crown=False):
    g = b.group("tree", pos=pos, parent=parent, on_ground=True)
    b.cyl(g, "trunk", 0.12, height * 0.6, (0.0, 0.0, height * 0.3), "bark")
    b.sphere(g, "crown", crown, (0.0, 0.0, height - crown * 0.6), "foliage", collide=collide_crown)
    b.sphere(g, "crown", crown * 0.75, (crown * 0.5, 0.2, height - crown * 0.9), "foliage", collide=False)
    b.sphere(g, "crown", crown * 0.7, (-crown * 0.4, -0.3, height - crown * 1.0), "foliage", collide=False)
    return g


# ---------------------------------------------------------------------------
# Street furniture
# ---------------------------------------------------------------------------


def utility_pole(b: SiteBuilder, pos, yaw=0.0, parent=None, transformer=False, lamp=True):
    """Concrete utility pole (~10 m) with cross-arms, insulators, optional transformer and street lamp.
    Returns the world-frame (local to site) positions of the three wire attachment points."""
    g = b.group("utility_pole", pos=pos, yaw=yaw, parent=parent)
    H = 10.0
    b.cyl(g, "pole", 0.17, 3.0, (0.0, 0.0, 1.5), "concrete")
    b.cyl(g, "pole", 0.14, H - 3.0, (0.0, 0.0, 3.0 + (H - 3.0) / 2), "concrete")
    for z in (9.4, 8.6):
        b.box(g, "crossarm", (0.09, 2.0, 0.09), (0.0, 0.0, z), "steel_dark", collide=False)
        for y in (-0.85, 0.0, 0.85):
            b.cyl(g, "insulator", 0.05, 0.15, (0.0, y, z + 0.12), "safety_white", collide=False)
    if transformer:
        for y in (-0.45, 0.45):
            b.cyl(g, "transformer", 0.28, 0.9, (0.38, y, 7.0), "paint_silver", collide=False)
        b.box(g, "bracket", (0.5, 1.2, 0.08), (0.2, 0.0, 6.5), "steel_dark", collide=False)
    if lamp:
        # street lamp reaching out over the road (local -y)
        b.segment(g, "lamp_arm", (0.0, 0.0, 7.6), (0.0, -1.6, 8.0), 0.035, "steel_pipe", collide=False)
        b.box(g, "lamp", (0.22, 0.55, 0.1), (0.0, -1.75, 7.98), "steel_dark", collide=False)
        b.box(g, "lamp_glass", (0.18, 0.45, 0.02), (0.0, -1.75, 7.92), "headlight", collide=False)
    # number plate & step bolts
    b.box(g, "tag", (0.02, 0.18, 0.3), (0.15, 0.0, 2.0), "sign_board", collide=False)
    c, s = math.cos(yaw), math.sin(yaw)
    return [(pos[0] - s * y, pos[1] + c * y, 9.55) for y in (-0.85, 0.0, 0.85)]


def wire(b: SiteBuilder, p0, p1, parent=None, sag=0.35, segments=4):
    """Overhead cable as a few straight pieces following a parabolic sag (visual only)."""
    g = parent or b.root
    pts = []
    for i in range(segments + 1):
        t = i / segments
        pts.append(tuple(a + (c - a) * t for a, c in zip(p0, p1)))
        pts[-1] = (pts[-1][0], pts[-1][1], pts[-1][2] - 4 * sag * t * (1 - t))
    for a, c in zip(pts[:-1], pts[1:]):
        b.segment(g, "wire", a, c, 0.012, "rubber", collide=False)


def fire_hydrant(b: SiteBuilder, pos, parent=None):
    g = b.group("hydrant", pos=pos, parent=parent)
    b.cyl(g, "body", 0.11, 0.7, (0.0, 0.0, 0.35), "safety_red")
    b.sphere(g, "cap", 0.12, (0.0, 0.0, 0.7), "safety_red", collide=False)
    b.cyl(g, "nozzle", 0.05, 0.36, (0.0, 0.0, 0.5), "safety_red", axis="Y", collide=False)
    return g


def bollard(b: SiteBuilder, pos, parent=None):
    g = b.group("bollard", pos=pos, parent=parent)
    b.cyl(g, "body", 0.1, 0.85, (0.0, 0.0, 0.425), "paint_gray")
    b.cyl(g, "band", 0.102, 0.06, (0.0, 0.0, 0.7), "tactile", collide=False)
    return g
