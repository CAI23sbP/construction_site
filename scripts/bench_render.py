"""Measure frame time of the full block (physics + crane + render of one 1280x720 view).

    python scripts/bench_render.py --dt 0.0083333 --render_interval 1
    python scripts/bench_render.py --dt 0.0166667 --render_interval 2 --rendering_mode performance
"""

import argparse
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--dt", type=float, default=1 / 60)
parser.add_argument("--render_interval", type=int, default=2)
parser.add_argument("--frames", type=int, default=240)
parser.add_argument("--no_people", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = True
if not args.no_people:
    args.kit_args = (getattr(args, "kit_args", "") or "") + (
        " --enable omni.kit.scripting --enable omni.anim.graph.core --enable omni.anim.people")
app = AppLauncher(args).app

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import Camera, CameraCfg

from construction_site.assets.crane import TowerCraneAnimator
from construction_site.scenes import ConstructionSiteSceneCfg

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=args.dt, render_interval=args.render_interval))
scene = InteractiveScene(ConstructionSiteSceneCfg(num_envs=1))
people = None
if not args.no_people:
    from construction_site.people import ConstructionPeople

    people = ConstructionPeople()
cam = Camera(CameraCfg(prim_path="/World/BenchCam", update_period=0, height=720, width=1280, data_types=["rgb"],
                       spawn=sim_utils.PinholeCameraCfg(focal_length=16.0, clipping_range=(0.05, 3000.0))))
sim.reset()
crane = TowerCraneAnimator()
dt = sim.get_physics_dt()
results = {}
for name, (eye, tgt) in {"aerial": ((-38, -40, 42), (2, 3, 2)), "ground": ((10.5, -8.0, 2.0), (0.0, 2.0, 4.0))}.items():
    cam.set_world_poses_from_view(torch.tensor([eye], dtype=torch.float32, device=sim.device),
                                  torch.tensor([tgt], dtype=torch.float32, device=sim.device))
    times = []
    for f in range(args.frames):
        t0 = time.perf_counter()
        for k in range(args.render_interval):  # one rendered frame = N physics steps, render on the last
            scene.write_data_to_sim()
            sim.step(render=(k == args.render_interval - 1))
            scene.update(dt)
            crane.update(dt)
            if people is not None:
                people.update(dt)
        cam.update(dt)
        times.append(time.perf_counter() - t0)
    t = np.array(times[30:]) * 1000
    results[name] = (t.mean(), np.percentile(t, 95))
sim_per_frame = dt * args.render_interval
for k, (m, p95) in results.items():
    print(f"[bench] {k:7s} frame {m:6.1f} ms (p95 {p95:6.1f})  -> {1000 / m:5.1f} FPS, "
          f"{sim_per_frame * 1000 / m:4.2f}x real time", flush=True)
os._exit(0)
