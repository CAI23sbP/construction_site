"""Render a module's preview layout headlessly (for asset development).

The module must define ``preview(b: SiteBuilder, parent: str) -> list[tuple[eye, target]]`` that builds its
assets under ``parent`` (flat ground at z = 0) and returns the camera views to render.

    python scripts/preview_assets.py --module construction_site.assets.vehicles --out /tmp/prev
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--module", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--width", type=int, default=960)
parser.add_argument("--height", type=int, default=600)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import importlib
import importlib.util
import os
import time

import numpy as np
import torch
from PIL import Image

import isaaclab.sim as sim_utils
from isaaclab.sensors import Camera, CameraCfg

from construction_site.assets.builder import SiteBuilder


def main():
    os.makedirs(args.out, exist_ok=True)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 60))
    ground = sim_utils.CuboidCfg(size=(120.0, 120.0, 0.2), collision_props=sim_utils.CollisionPropertiesCfg(),
                                 visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.30, 0.27, 0.20)))
    ground.func("/World/ground", ground, translation=(0.0, 0.0, -0.1))
    sun = sim_utils.DistantLightCfg(intensity=1500.0, color=(1.0, 0.96, 0.9), angle=0.5)
    sun.func("/World/sun", sun, orientation=(0.88, 0.25, 0.35, 0.2))
    sky = sim_utils.DomeLightCfg(intensity=350.0, color=(0.75, 0.82, 0.95))
    sky.func("/World/sky", sky)

    t0 = time.time()
    if args.module.endswith(".py"):
        spec = importlib.util.spec_from_file_location("preview_module", args.module)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(args.module)
    b = SiteBuilder("/World/Preview")
    views = mod.preview(b, b.group("Assets"))
    print(f"[preview] built in {time.time() - t0:.1f}s", flush=True)

    cam = Camera(CameraCfg(prim_path="/World/PreviewCam", update_period=0, height=args.height, width=args.width,
                           data_types=["rgb"],
                           spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.05, 3000.0))))
    sim.reset()
    for i, (eye, target) in enumerate(views):
        cam.set_world_poses_from_view(torch.tensor([eye], dtype=torch.float32, device=sim.device),
                                      torch.tensor([target], dtype=torch.float32, device=sim.device))
        for _ in range(12):
            sim.render()
        cam.update(0.0)
        img = cam.data.output["rgb"][0].cpu().numpy()[..., :3].astype(np.uint8)
        path = os.path.join(args.out, f"view_{i:02d}.png")
        Image.fromarray(img).save(path)
        print(f"[preview] saved {path}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
