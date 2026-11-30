"""Headless sanity check of the full construction block.

Reports build time, prim counts, walking lanes blocked by props, crane cycle and Jackal drift, and saves a few
overview renders::

    python scripts/check_site.py --out /tmp/site_check
"""

import argparse
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="/tmp/site_check")
parser.add_argument("--seconds", type=float, default=30.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
app = AppLauncher(args).app

import numpy as np
import torch
from PIL import Image
from pxr import Usd, UsdGeom

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import Camera, CameraCfg

from construction_site.assets.crane import TowerCraneAnimator
from construction_site.scenes import ConstructionSiteSceneCfg

SITE = "/World/envs/env_0/ConstructionSite"
# walking lanes of the animated workers and the Jackal parking spot (x0, x1, y0, y1)
LANES = {
    "worker1": (-2.9, 4.9, -3.45, -2.75),
    "worker1_gate": (4.25, 4.95, -5.6, -2.75),
    "worker2": (6.55, 7.15, -2.9, 7.8),
    "worker3_v": (-7.3, -6.7, -3.9, 0.0),
    "worker3_h": (-7.3, -3.8, -3.9, -3.3),
    "jackal": (5.85, 6.55, -4.95, -4.25),
}
VIEWS = {
    "aerial": ((-38, -40, 42), (2, 3, 2)),
    "top": ((2, 2.5, 85), (2, 2.6, 0)),
    "east": ((30, -12, 14), (12, 6, 3)),
    "north": ((4, 34, 20), (4, 10, 2)),
    "street": ((-20, -12.5, 2.0), (5, -8, 1.5)),
    "front": ((9, -8, 2.5), (2, -2, 1.5)),
}


def main():
    os.makedirs(args.out, exist_ok=True)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 60))
    t0 = time.time()
    scene = InteractiveScene(ConstructionSiteSceneCfg(num_envs=1))
    print(f"[check] scene built in {time.time() - t0:.1f}s", flush=True)
    cam = Camera(CameraCfg(prim_path="/World/CheckCam", update_period=0, height=720, width=1280, data_types=["rgb"],
                           spawn=sim_utils.PinholeCameraCfg(focal_length=16.0, clipping_range=(0.05, 3000.0))))
    sim.reset()
    crane = TowerCraneAnimator()
    st = crane.stage
    prims = list(Usd.PrimRange(st.GetPrimAtPath(SITE)))
    meshes = [p for p in prims if p.IsA(UsdGeom.Mesh)]
    faces = sum(len(UsdGeom.Mesh(p).GetFaceVertexCountsAttr().Get() or []) for p in meshes)
    print(f"[check] site prims: {len(prims)}  meshes: {len(meshes)}  faces: {faces / 1e6:.2f} M", flush=True)
    for g in st.GetPrimAtPath(SITE).GetChildren():
        n = sum(1 for _ in Usd.PrimRange(g))
        print(f"[check]   {g.GetName():24s} {n:6d} prims", flush=True)

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    blocked = 0
    for g in st.GetPrimAtPath(SITE).GetChildren():
        if g.GetName().split("_")[0] in ("Terrain", "Looks", "Street", "Neighbourhood", "SiteFence", "TowerCrane"):
            continue
        for c in g.GetChildren():
            r = cache.ComputeWorldBound(c).ComputeAlignedRange()
            mn, mx = r.GetMin(), r.GetMax()
            if r.IsEmpty() or mn[2] > 1.9:
                continue
            for ln, (x0, x1, y0, y1) in LANES.items():
                if mn[0] < x1 and mx[0] > x0 and mn[1] < y1 and mx[1] > y0:
                    blocked += 1
                    print(f"[check] LANE {ln} overlaps {g.GetName()}/{c.GetName()} x[{mn[0]:.2f},{mx[0]:.2f}] "
                          f"y[{mn[1]:.2f},{mx[1]:.2f}] z[{mn[2]:.2f},{mx[2]:.2f}]", flush=True)
    print(f"[check] lane overlaps: {blocked}", flush=True)

    jk = scene["jackal"]
    dt = sim.get_physics_dt()
    p0 = None
    t_step = time.time()
    steps = int(args.seconds / dt)
    for step in range(steps):
        scene.write_data_to_sim()  # zero wheel velocity targets keep the Jackal parked
        sim.step()
        scene.update(dt)
        crane.update(dt)
        if step == int(1.0 / dt):
            p0 = jk.data.root_pos_w[0].clone()
        if step % int(5 / dt) == 0:
            c = crane.cranes[0]
            print(f"[check] t={step * dt:5.1f} slew={c['slew'].Get():7.1f} trolley={c['trolley'].Get()[0]:5.2f} "
                  f"rope={c['ropes'].Get()[2]:5.2f}", flush=True)
        if step == int(8 / dt):
            for k, (e, tg) in VIEWS.items():
                cam.set_world_poses_from_view(torch.tensor([e], dtype=torch.float32, device=sim.device),
                                              torch.tensor([tg], dtype=torch.float32, device=sim.device))
                for _ in range(10):
                    sim.render()
                cam.update(dt)
                Image.fromarray(cam.data.output["rgb"][0].cpu().numpy()[..., :3].astype(np.uint8)).save(
                    os.path.join(args.out, f"{k}.png"))
    sim_time = time.time() - t_step
    drift = (jk.data.root_pos_w[0] - p0).norm().item()
    print(f"[check] sim speed: {steps * dt / sim_time:.2f}x real time (rendering every step, incl. snapshots)",
          flush=True)
    print(f"[check] jackal drift after settling: {drift * 100:.1f} cm", flush=True)
    print("[check] DONE", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
