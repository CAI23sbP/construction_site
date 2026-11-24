"""Primitive builder: shared materials and colliding USD shapes under one root prim."""

from __future__ import annotations

import math

import isaacsim.core.utils.prims as prim_utils
from pxr import Gf, Sdf, UsdShade

import isaaclab.sim as sim_utils
from isaaclab.sim import schemas
from isaaclab.sim.utils import bind_physics_material, bind_visual_material

# name: (diffuse rgb, roughness, metallic[, opacity])
MATERIALS = {
    # ground & street
    "dirt": ((0.40, 0.31, 0.22), 1.0, 0.0),
    "gravel": ((0.36, 0.35, 0.33), 0.95, 0.0),
    "asphalt": ((0.075, 0.075, 0.08), 0.9, 0.0),
    "asphalt_patch": ((0.11, 0.11, 0.115), 0.9, 0.0),
    "curb": ((0.58, 0.58, 0.56), 0.85, 0.0),
    "paver": ((0.50, 0.40, 0.37), 0.9, 0.0),
    "paver_gray": ((0.52, 0.52, 0.50), 0.9, 0.0),
    "tactile": ((0.85, 0.68, 0.08), 0.7, 0.0),
    "line_white": ((0.88, 0.88, 0.86), 0.7, 0.0),
    "line_yellow": ((0.90, 0.68, 0.06), 0.7, 0.0),
    "manhole": ((0.12, 0.12, 0.12), 0.5, 0.7),
    # structure
    "concrete": ((0.52, 0.52, 0.50), 0.9, 0.0),
    "concrete_old": ((0.42, 0.41, 0.38), 0.95, 0.0),
    "concrete_dark": ((0.30, 0.30, 0.29), 0.9, 0.0),
    "block": ((0.47, 0.47, 0.45), 0.95, 0.0),
    "brick": ((0.50, 0.20, 0.13), 0.9, 0.0),
    "brick_facade": ((0.45, 0.17, 0.11), 0.85, 0.0),
    "mortar": ((0.70, 0.68, 0.63), 0.9, 0.0),
    "glass": ((0.10, 0.16, 0.20), 0.05, 0.4),
    "window_frame": ((0.22, 0.22, 0.23), 0.4, 0.6),
    "rebar": ((0.30, 0.17, 0.10), 0.6, 0.6),
    "euroform": ((0.62, 0.63, 0.62), 0.45, 0.6),
    "plywood": ((0.78, 0.42, 0.12), 0.6, 0.0),
    "timber": ((0.62, 0.48, 0.30), 0.85, 0.0),
    "steel_pipe": ((0.66, 0.67, 0.69), 0.45, 0.35),
    "steel_dark": ((0.22, 0.22, 0.24), 0.5, 0.8),
    "netting": ((0.12, 0.38, 0.22), 0.9, 0.0, 0.55),
    # site equipment & materials
    "pallet": ((0.52, 0.40, 0.25), 0.85, 0.0),
    "cement_bag": ((0.66, 0.62, 0.52), 0.95, 0.0),
    "jumbo_bag": ((0.86, 0.86, 0.83), 0.9, 0.0),
    "sand": ((0.66, 0.54, 0.34), 1.0, 0.0),
    "fence_panel": ((0.82, 0.83, 0.82), 0.6, 0.3),
    "fence_band": ((0.10, 0.36, 0.22), 0.6, 0.2),
    "fence_post": ((0.30, 0.30, 0.32), 0.5, 0.7),
    "container": ((0.80, 0.80, 0.78), 0.6, 0.3),
    "container_trim": ((0.15, 0.25, 0.45), 0.6, 0.3),
    "door": ((0.70, 0.70, 0.68), 0.6, 0.3),
    "toilet": ((0.15, 0.40, 0.75), 0.6, 0.0),
    "water_tank": ((0.10, 0.30, 0.65), 0.5, 0.0),
    "sign_board": ((0.95, 0.80, 0.10), 0.6, 0.0),
    "sign_green": ((0.10, 0.45, 0.25), 0.6, 0.0),
    "safety_orange": ((0.95, 0.35, 0.05), 0.6, 0.0),
    "safety_white": ((0.85, 0.85, 0.85), 0.6, 0.0),
    "safety_red": ((0.80, 0.08, 0.06), 0.6, 0.0),
    "safety_yellow": ((0.95, 0.72, 0.05), 0.55, 0.2),
    "rubber": ((0.04, 0.04, 0.04), 0.9, 0.0),
    "foliage": ((0.18, 0.30, 0.10), 1.0, 0.0),
    "bark": ((0.28, 0.20, 0.13), 1.0, 0.0),
    # vehicles
    "paint_white": ((0.86, 0.86, 0.85), 0.25, 0.3),
    "paint_black": ((0.03, 0.03, 0.035), 0.2, 0.5),
    "paint_silver": ((0.55, 0.56, 0.58), 0.25, 0.8),
    "paint_gray": ((0.25, 0.26, 0.28), 0.25, 0.6),
    "paint_navy": ((0.07, 0.10, 0.22), 0.25, 0.5),
    "paint_blue": ((0.12, 0.25, 0.55), 0.3, 0.4),
    "car_glass": ((0.04, 0.05, 0.06), 0.05, 0.5),
    "tyre": ((0.03, 0.03, 0.03), 0.95, 0.0),
    "rim": ((0.60, 0.60, 0.62), 0.3, 0.9),
    "headlight": ((0.95, 0.95, 0.90), 0.1, 0.3),
    "taillight": ((0.65, 0.04, 0.03), 0.2, 0.0),
    "mixer_drum": ((0.92, 0.48, 0.10), 0.5, 0.2),
}


def quat_from_euler(roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0) -> tuple[float, float, float, float]:
    """(w, x, y, z) for intrinsic Z-Y-X (yaw, then pitch, then roll)."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


class SiteBuilder:
    """Spawns shapes with shared visual materials and one high-friction physics material."""

    def __init__(self, root: str, ground_height=None):
        self.root = root
        self.looks = f"{root}/Looks"
        self.physics_material = f"{self.looks}/physics_ground"
        self.ground_height = ground_height or (lambda x, y: 0.0)
        self._counter: dict[str, int] = {}
        for name, spec in MATERIALS.items():
            color, roughness, metallic = spec[:3]
            if len(spec) > 3:
                self._translucent_material(f"{self.looks}/{name}", color, roughness, spec[3])
                continue
            mat_cfg = sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=roughness, metallic=metallic)
            mat_cfg.func(f"{self.looks}/{name}", mat_cfg)
        phys_cfg = sim_utils.RigidBodyMaterialCfg(static_friction=0.9, dynamic_friction=0.8, restitution=0.0)
        phys_cfg.func(self.physics_material, phys_cfg)

    @staticmethod
    def _translucent_material(path, color, roughness, opacity):
        """OmniPBR with opacity enabled (UsdPreviewSurface opacity is ignored by the RTX real-time renderer)."""
        mat_cfg = sim_utils.MdlFileCfg(mdl_path="OmniPBR.mdl")
        mat_cfg.func(path, mat_cfg)
        shader = UsdShade.Shader(prim_utils.get_prim_at_path(f"{path}/Shader"))
        shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
        shader.CreateInput("opacity_constant", Sdf.ValueTypeNames.Float).Set(opacity)

    # -- prims -------------------------------------------------------------

    def _path(self, parent: str, name: str) -> str:
        key = f"{parent}/{name}"
        idx = self._counter.get(key, 0)
        self._counter[key] = idx + 1
        return f"{key}_{idx:02d}"

    def group(self, name, pos=(0.0, 0.0, 0.0), yaw=0.0, parent=None, mass: float | None = None, on_ground=False):
        """Create an Xform group. ``on_ground`` adds the terrain height at (x, y) to z.
        If ``mass`` is given, the group becomes one dynamic rigid body made of its child colliders."""
        parent = parent or self.root
        if on_ground:
            pos = (pos[0], pos[1], pos[2] + self.ground_height(pos[0], pos[1]))
        path = self._path(parent, name)
        prim_utils.create_prim(path, prim_type="Xform", translation=pos, orientation=quat_from_euler(yaw=yaw))
        if mass is not None:
            schemas.define_rigid_body_properties(path, sim_utils.RigidBodyPropertiesCfg())
            schemas.define_mass_properties(path, sim_utils.MassPropertiesCfg(mass=mass))
        return path

    def _spawn(self, parent, name, cfg, pos, quat, material, collide):
        path = self._path(parent, name)
        cfg.func(path, cfg, translation=pos, orientation=quat)
        mesh = f"{path}/geometry/mesh"
        bind_visual_material(mesh, f"{self.looks}/{material}")
        if collide:
            bind_physics_material(mesh, self.physics_material)
        return path

    @staticmethod
    def _collision(collide):
        return sim_utils.CollisionPropertiesCfg() if collide else None

    def box(self, parent, name, size, pos, material, yaw=0.0, pitch=0.0, roll=0.0, collide=True):
        cfg = sim_utils.CuboidCfg(size=tuple(size), collision_props=self._collision(collide))
        return self._spawn(parent, name, cfg, pos, quat_from_euler(roll, pitch, yaw), material, collide)

    def cyl(self, parent, name, radius, height, pos, material, axis="Z", yaw=0.0, pitch=0.0, roll=0.0,
            collide=True):
        cfg = sim_utils.CylinderCfg(radius=radius, height=height, axis=axis,
                                    collision_props=self._collision(collide))
        return self._spawn(parent, name, cfg, pos, quat_from_euler(roll, pitch, yaw), material, collide)

    def cone(self, parent, name, radius, height, pos, material, collide=True):
        cfg = sim_utils.ConeCfg(radius=radius, height=height, collision_props=self._collision(collide))
        return self._spawn(parent, name, cfg, pos, (1.0, 0.0, 0.0, 0.0), material, collide)

    def sphere(self, parent, name, radius, pos, material, collide=True):
        cfg = sim_utils.SphereCfg(radius=radius, collision_props=self._collision(collide))
        return self._spawn(parent, name, cfg, pos, (1.0, 0.0, 0.0, 0.0), material, collide)

    # -- composite helpers -------------------------------------------------

    @staticmethod
    def _orient(p0, p1):
        dx, dy, dz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        yaw = math.atan2(dy, dx)
        pitch = -math.atan2(dz, math.hypot(dx, dy))
        return length, yaw, pitch

    def segment(self, parent, name, p0, p1, radius, material, collide=True):
        """Cylinder between two 3D points."""
        length, yaw, pitch = self._orient(p0, p1)
        mid = tuple((a + b) / 2 for a, b in zip(p0, p1))
        return self.cyl(parent, name, radius, length, mid, material, axis="X", yaw=yaw, pitch=pitch,
                        collide=collide)

    def beam(self, parent, name, p0, p1, width, thickness, material, collide=True):
        """Box between two 3D points (long axis along p0->p1)."""
        length, yaw, pitch = self._orient(p0, p1)
        mid = tuple((a + b) / 2 for a, b in zip(p0, p1))
        return self.box(parent, name, (length, width, thickness), mid, material, yaw=yaw, pitch=pitch,
                        collide=collide)

    def ramp(self, parent, name, p_low, p_high, width, material, thickness=0.12):
        """Plate whose *top surface* runs from ``p_low`` to ``p_high`` (centre-line points)."""
        length, yaw, pitch = self._orient(p_low, p_high)
        slope = -pitch
        # up-normal of the plate
        n = (-math.sin(slope) * math.cos(yaw), -math.sin(slope) * math.sin(yaw), math.cos(slope))
        mid = tuple((a + b) / 2 - nn * thickness / 2 for a, b, nn in zip(p_low, p_high, n))
        return self.box(parent, name, (length, width, thickness), mid, material, yaw=yaw, pitch=pitch)

    def wall(self, parent, name, start, end, z0, height, thickness, material, openings=(), glass=None,
             collide=True):
        """Axis-aligned wall from ``start`` to ``end`` (x, y) with openings.

        ``openings``: (center offset along wall from start, width, sill, head) — heights relative to z0.
        ``glass``: material for a pane filling window openings (sill > 0).
        """
        (x0, y0), (x1, y1) = start, end
        along_x = abs(x1 - x0) >= abs(y1 - y0)
        total = abs(x1 - x0) if along_x else abs(y1 - y0)
        sign = 1.0 if (x1 - x0 if along_x else y1 - y0) >= 0 else -1.0

        def place(a0, a1, zb, zt, mat, thick=thickness, coll=collide):
            if a1 - a0 < 1e-3 or zt - zb < 1e-3:
                return
            c = (a0 + a1) / 2 * sign
            pos = (x0 + c, y0, z0 + (zb + zt) / 2) if along_x else (x0, y0 + c, z0 + (zb + zt) / 2)
            size = (a1 - a0, thick, zt - zb) if along_x else (thick, a1 - a0, zt - zb)
            self.box(parent, name, size, pos, mat, collide=coll)

        cursor = 0.0
        for c, w, sill, head in sorted(openings):
            a0, a1 = c - w / 2, c + w / 2
            place(cursor, a0, 0.0, height, material)
            place(a0, a1, 0.0, sill, material)
            place(a0, a1, head, height, material)
            if glass is not None and sill > 0:
                place(a0, a1, sill, head, glass, thick=0.04)
            cursor = a1
        place(cursor, total, 0.0, height, material)
