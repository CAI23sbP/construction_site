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

import omni.usd

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene

from construction_site import CONSTRUCTION_SITE_DATA_DIR
from construction_site.scenes import ConstructionSiteSceneCfg


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 120))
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

    while simulation_app.is_running():
        scene.write_data_to_sim()  # zero wheel velocity targets keep the Jackal parked
        sim.step()
        scene.update(sim.get_physics_dt())
        crane.update(sim.get_physics_dt())
        if people is not None:
            people.update(sim.get_physics_dt())


if __name__ == "__main__":
    main()
    simulation_app.close()
