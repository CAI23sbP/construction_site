"""View the 50 m construction block (working tower crane, parked Jackal, walking workers); optional USD export.

Usage:
    python scripts/view_site.py                       # open GUI
    python scripts/view_site.py --dynamic_clutter     # cones/drums are pushable rigid bodies
    python scripts/view_site.py --headless --export   # write data/construction_site.usd and exit
    python scripts/view_site.py --no_people           # without the animated workers

With people enabled (default in GUI mode), three workers walk around the site and a
"Construction Site Cameras" window switches the viewport between the site view and a
third-person follow camera for each worker.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Construction site viewer.")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--dynamic_clutter", action="store_true", help="Make cones and drums dynamic.")
parser.add_argument("--no_people", action="store_true", help="Do not spawn the animated workers.")
parser.add_argument("--export", nargs="?", const="", default=None, help="Export the site to USD and exit.")
parser.add_argument("--physics_hz", type=float, default=60.0, help="Physics rate (one render per displayed frame).")
parser.add_argument("--max_substeps", type=int, default=4,
                    help="Max physics steps per rendered frame when rendering cannot keep up with real time.")
parser.add_argument("--no_realtime", action="store_true", help="Run as fast as possible instead of real time.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if not args_cli.no_people and args_cli.export is None:
    # the animation-graph / scripting USD schemas must be registered at startup, so enable the
    # people-simulation extensions on the Kit command line (enabling them later is too late)
    args_cli.kit_args = (getattr(args_cli, "kit_args", "") or "") + (
        " --enable omni.kit.scripting --enable omni.anim.graph.core --enable omni.anim.people"
    )
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os
import time

import omni.usd

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene

from construction_site import CONSTRUCTION_SITE_DATA_DIR
from construction_site.scenes import ConstructionSiteSceneCfg


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / args_cli.physics_hz))
    sim.set_camera_view(eye=(38.0, -42.0, 30.0), target=(2.0, 2.0, 4.0))

    scene_cfg = ConstructionSiteSceneCfg(num_envs=args_cli.num_envs)
    scene_cfg.site.spawn.dynamic_clutter = args_cli.dynamic_clutter
    scene = InteractiveScene(scene_cfg)

    people = None
    if not args_cli.no_people and args_cli.export is None:
        from construction_site.people import ConstructionPeople

        people = ConstructionPeople()

    sim.reset()
    from construction_site.assets.crane import TowerCraneAnimator

    crane = TowerCraneAnimator()
    print(f"[INFO] Construction site ready ({len(crane.cranes)} tower crane(s)).", flush=True)

    if args_cli.export is not None:
        out = args_cli.export or os.path.join(CONSTRUCTION_SITE_DATA_DIR, "construction_site.usd")
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        omni.usd.get_context().get_stage().Export(out)
        print(f"[INFO] Exported stage to: {out}", flush=True)
        # simulation_app.close() can hang in headless mode; nothing left to clean up here
        os._exit(0)

    if people is not None and not args_cli.headless:
        people.build_ui()

    # Real-time paced loop. Rendering (~10 ms/frame) dominates; a physics-only step costs ~2 ms. So each displayed
    # frame renders once, and when rendering falls behind real time, extra render-free physics steps catch up
    # (up to --max_substeps). When ahead, sleep so the crane / people move at their true speed.
    dt = sim.get_physics_dt()
    sim_t, wall0 = 0.0, time.perf_counter()
    stat_t, stat_frames, stat_steps, stat_sim = time.perf_counter(), 0, 0, 0.0
    while simulation_app.is_running():
        lag = time.perf_counter() - wall0 - sim_t
        if lag > 0.5:  # paused / stalled (e.g. timeline stopped, window dragged): resync instead of fast-forwarding
            wall0 += lag
            lag = 0.0
        n = 1 if args_cli.no_realtime else max(1, min(args_cli.max_substeps, int(lag / dt) + 1))
        for k in range(n):
            scene.write_data_to_sim()  # zero wheel velocity targets keep the Jackal parked
            sim.step(render=(k == n - 1))
            scene.update(dt)
            crane.update(dt)
            if people is not None:
                people.update(dt)
            sim_t += dt
        stat_frames, stat_steps, stat_sim = stat_frames + 1, stat_steps + n, stat_sim + n * dt
        now = time.perf_counter()
        if now - stat_t >= 10.0:
            print(f"[INFO] {stat_frames / (now - stat_t):5.1f} FPS | {stat_sim / (now - stat_t):4.2f}x real time | "
                  f"{stat_steps / stat_frames:3.1f} physics steps/frame", flush=True)
            stat_t, stat_frames, stat_steps, stat_sim = now, 0, 0, 0.0
        ahead = sim_t - (time.perf_counter() - wall0)
        if ahead > 0 and not args_cli.no_realtime:
            time.sleep(ahead)


if __name__ == "__main__":
    main()
    simulation_app.close()
