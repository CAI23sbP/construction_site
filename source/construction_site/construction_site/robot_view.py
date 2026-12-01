"""Onboard camera viewer for the parked Jackal: RGB and semantic segmentation side by side.

The Clearpath Jackal USD carries a Bumblebee stereo camera (left / right, 0.25 m ahead of ``base_link`` at
0.22 m height, looking forward), a SICK LMS1xx 2D lidar and an IMU. :class:`JackalCameraViewer` wraps the
left stereo camera prim in an Isaac Lab :class:`~isaaclab.sensors.Camera` (``rgba`` + ``semantic_segmentation``)
and shows both images plus a class legend in a "Jackal Camera" window (GUI only). Needs ``--enable_cameras``
and semantic labels on the scene (:func:`construction_site.semantics.label_scene`)::

    label_scene()
    viewer = JackalCameraViewer()       # BEFORE sim.reset()
    sim.reset()
    viewer.open_window()
    while ...:
        sim.step(); viewer.update(dt)   # after each rendered step

The sensor is one extra render product (~+30-40 % frame time at 480x300).
"""

from __future__ import annotations

import ast

import numpy as np
import omni.usd
from pxr import Gf, UsdGeom

import isaaclab.sim as sim_utils  # noqa: F401  (ensures Isaac Lab is initialised)
from isaaclab.sensors import Camera, CameraCfg

from construction_site.semantics import CLASS_COLORS

JACKAL_PRIM = "/World/envs/env_0/Jackal"
STEREO = "base_link/bumblebee_stereo_camera_frame"
JACKAL_CAMERAS = {
    "left": f"{STEREO}/bumblebee_stereo_left_frame/bumblebee_stereo_left_camera",
    "right": f"{STEREO}/bumblebee_stereo_right_frame/bumblebee_stereo_right_camera",
}
JACKAL_LIDAR = "base_link/sick_lms1xx_lidar_frame/Lidar"
JACKAL_IMU = "base_link/com_frame/imu_sensor"


def jackal_camera_path(side: str = "left", robot_prim: str = JACKAL_PRIM) -> str:
    return f"{robot_prim}/{JACKAL_CAMERAS[side]}"


class JackalCameraViewer:
    def __init__(self, robot_prim: str = JACKAL_PRIM, side: str = "left", width: int = 480, height: int = 300,
                 near_clip: float = 0.05, far_clip: float = 1000.0):
        self.robot_prim = robot_prim
        self.width, self.height = width, height
        stage = omni.usd.get_context().get_stage()
        self.paths = {s: jackal_camera_path(s, robot_prim) for s in JACKAL_CAMERAS}
        for path in self.paths.values():
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                raise RuntimeError(f"Jackal camera not found: {path}")
            # the stock clipping range starts too far out for objects right in front of a 0.2 m-high camera
            UsdGeom.Camera(prim).GetClippingRangeAttr().Set(Gf.Vec2f(near_clip, far_clip))
        self.camera_path = self.paths[side]
        # spawn=None: wrap the camera prim that ships with the robot (it moves with base_link)
        self.camera = Camera(CameraCfg(
            prim_path=self.camera_path, spawn=None, update_period=0, width=width, height=height,
            data_types=["rgb", "semantic_segmentation"], colorize_semantic_segmentation=True,
            semantic_filter="class:*",
            semantic_segmentation_mapping={f"class:{k}": v for k, v in CLASS_COLORS.items()},
        ))
        self._window = None
        self._legend_key = None

    # ------------------------------------------------------------------ UI
    def open_window(self):
        import omni.ui as ui

        self._rgb_provider = ui.ByteImageProvider()
        self._seg_provider = ui.ByteImageProvider()
        w, h = self.width, self.height
        self._window = ui.Window("Jackal Camera", width=2 * w + 40, height=h + 190)
        with self._window.frame:
            with ui.VStack(spacing=4):
                ui.Label(f"Jackal Bumblebee stereo (left)  |  {self.camera_path.split('/')[-1]}", height=18)
                with ui.HStack(spacing=6, height=h + 20):
                    with ui.VStack(spacing=2):
                        ui.Label("RGB", height=16)
                        ui.ImageWithProvider(self._rgb_provider, width=w, height=h)
                    with ui.VStack(spacing=2):
                        ui.Label("Semantic segmentation (class)", height=16)
                        ui.ImageWithProvider(self._seg_provider, width=w, height=h)
                self._legend_frame = ui.Frame(height=110)
        return self._window

    def _rebuild_legend(self, id_to_labels: dict):
        import omni.ui as ui

        entries = []
        for key, val in id_to_labels.items():
            label = val.get("class", "") if isinstance(val, dict) else str(val)
            try:
                rgba = ast.literal_eval(key) if isinstance(key, str) else key
            except (ValueError, SyntaxError):
                continue
            if label and label not in ("BACKGROUND", "UNLABELLED"):
                entries.append((label, rgba))
        entries.sort()
        with self._legend_frame:
            with ui.VGrid(column_width=150, row_height=20):
                for label, (r, g, b, *_rest) in entries:
                    with ui.HStack(spacing=4):
                        ui.Rectangle(width=14, height=14,
                                     style={"background_color": ui.color(r / 255, g / 255, b / 255, 1.0)})
                        ui.Label(label)

    # ------------------------------------------------------------------ per frame
    def update(self, dt: float):
        self.camera.update(dt)
        if self._window is None or not self._window.visible:
            return
        out = self.camera.data.output
        w, h = self.width, self.height
        rgb = out["rgb"][0].cpu().numpy()
        rgba = np.concatenate([rgb[..., :3], np.full((h, w, 1), 255, np.uint8)], axis=-1)
        self._rgb_provider.set_data_array(np.ascontiguousarray(rgba), [w, h])
        seg = out["semantic_segmentation"][0].cpu().numpy().astype(np.uint8)
        seg = seg.copy()
        seg[..., 3] = 255
        self._seg_provider.set_data_array(np.ascontiguousarray(seg), [w, h])
        info = self.camera.data.info[0].get("semantic_segmentation", {}) if self.camera.data.info else {}
        id_to_labels = info.get("idToLabels", {}) if isinstance(info, dict) else {}
        key = tuple(sorted(map(str, id_to_labels.items())))
        if id_to_labels and key != self._legend_key:
            self._legend_key = key
            self._rebuild_legend(id_to_labels)

    def save_png(self, out_dir: str):
        """Write the current RGB / segmentation frames to ``out_dir`` (jackal_rgb.png, jackal_seg.png)."""
        import os

        from PIL import Image

        os.makedirs(out_dir, exist_ok=True)
        out = self.camera.data.output
        Image.fromarray(out["rgb"][0].cpu().numpy()[..., :3].astype(np.uint8)).save(f"{out_dir}/jackal_rgb.png")
        Image.fromarray(out["semantic_segmentation"][0].cpu().numpy()[..., :3].astype(np.uint8)).save(
            f"{out_dir}/jackal_seg.png")
        return self.camera.data.info[0].get("semantic_segmentation", {}).get("idToLabels", {})
