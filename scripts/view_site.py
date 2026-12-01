"""View the 50 m construction block (working tower crane, parked Jackal, walking workers); optional USD export.

Usage:
    python scripts/view_site.py                       # open GUI
    python scripts/view_site.py --dynamic_clutter     # cones/drums are pushable rigid bodies
    python scripts/view_site.py --headless --export   # write data/construction_site.usd and exit
    python scripts/view_site.py --no_people           # without the animated workers

With people enabled (default in GUI mode), three workers walk around the site and a
"Construction Site Cameras" window switches the viewport between the site view and a
third-person follow camera for each worker. A "Jackal Camera" window shows the robot's onboard stereo
camera (left) as RGB and semantic segmentation side by side (--no_robot_view to skip; it costs one extra
render per frame). The camera window also gets buttons to put either stereo camera in the main viewport.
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
parser.add_argument("--no_robot_view", action="store_true", help="Do not open the Jackal onboard camera window.")
parser.add_argument("--snapshot", default=None, help="Save PNGs (main viewport, Jackal RGB/seg) here after 8 s.")
parser.add_argument("--exit_after_snapshot", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if not args_cli.no_people and args_cli.export is None:
    # the animation-graph / scripting USD schemas must be registered at startup, so enable the
    # people-simulation extensions on the Kit command line (enabling them later is too late)
    args_cli.kit_args = (getattr(args_cli, "kit_args", "") or "") + (
        " --enable omni.kit.scripting --enable omni.anim.graph.core --enable omni.anim.people"
    )
robot_view_on = not args_cli.no_robot_view and args_cli.export is None
if robot_view_on and args_cli.headless:
    args_cli.enable_cameras = True  # the Jackal camera is an Isaac Lab Camera sensor (RGB + segmentation)
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app
if robot_view_on and not args_cli.headless:
    # The GUI experience already renders and ships Replicator, so only flag cameras as enabled (--enable_cameras
    # would swap in isaaclab.python.rendering.kit).
    import carb

    carb.settings.get_settings().set_bool("/isaaclab/cameras_enabled", True)

import os
import time

import omni.usd

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene

from construction_site import CONSTRUCTION_SITE_DATA_DIR
from construction_site.scenes import ConstructionSiteSceneCfg


def _snapshot(out_dir: str, robot_view=None):
    from omni.kit.viewport.utility import capture_viewport_to_file, get_viewport_from_window_name

    os.makedirs(out_dir, exist_ok=True)
    for win, name in (("Viewport", "main"),):
        vp = get_viewport_from_window_name(win)
        if vp is not None:
            capture_viewport_to_file(vp, os.path.join(out_dir, f"{name}.png"))
            print(f"[INFO] snapshot {win} -> {out_dir}/{name}.png", flush=True)
    if robot_view is not None:
        labels = robot_view.save_png(out_dir)
        print(f"[INFO] snapshot Jackal RGB/seg -> {out_dir}  classes: {labels}", flush=True)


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

    robot_view = None
    if not args_cli.no_robot_view and args_cli.export is None:
        from construction_site.robot_view import JackalCameraViewer
        from construction_site.semantics import label_scene

        print(f"[INFO] semantic classes: {dict(label_scene())}", flush=True)
        robot_view = JackalCameraViewer()  # must exist before sim.reset() so the sensor initialises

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

    if robot_view is not None and not args_cli.headless:
        robot_view.open_window()
    if people is not None and not args_cli.headless:
        extra = []
        if robot_view is not None:
            extra = [(f"Jackal camera ({side}, main viewport)", path) for side, path in robot_view.paths.items()]
        people.build_ui(extra_views=extra)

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
        if robot_view is not None:
            robot_view.update(dt * n)
        if args_cli.snapshot and sim_t >= 8.0:
            _snapshot(args_cli.snapshot, robot_view)
            args_cli.snapshot = None
            if args_cli.exit_after_snapshot:
                for _ in range(5):  # let the async viewport capture finish
                    simulation_app.update()
                os._exit(0)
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
