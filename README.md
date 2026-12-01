# construction_site

Procedural **50 m x 50 m** Korean redevelopment block with a villa under construction, for Isaac Lab
(Isaac Sim 4.5). Everything is generated from code; detail geometry is merged per material into a few
meshes (`SiteBuilder.batches`), so the whole block is ~2.3k prims / ~0.5 M faces. Only the Jackal robot
and the animated people are streamed from NVIDIA's public asset server.
Intended for wheeled mobile robots.

- **Villa (centre)**: 5-storey RC villa. 1F piloti parking with column guards and an edge ramp, red-brick
  2F–4F with framed windows and security bars, and 5F formwork with column cages, slab rebar and shoring.
  System scaffolding (S + E) has planks, toe boards, rails, braces and dust netting. The material hoist
  is on the W face.
- **Tower crane** (`assets/crane.py`): flat-top crane with a 24 m mast and 25 m jib, cab, counterweights,
  winch, trolley and a hook with a rebar bundle. `TowerCraneAnimator` runs a continuous cycle: lift in the
  rebar yard, slew, lower onto the 5F slab, return. The hook sways with slew and trolley acceleration.
- **Site**: EGI fence with two gates (light gate 1, heavy gate 2 with a wheel wash).
  - Office, toilet, hoist yard, material yard, front yard.
  - Crane base, rebar processing yard, generator, distribution board, gas cage, skips.
  - North earthworks: 20 t excavator, loaded dump truck, pit, stockpiles, rubble.
- **Street & neighbourhood**: 2-lane road with parking bays and crosswalk, both sidewalks, west alley,
  poles and wires. Across the street and around the site are shops, old red-brick houses and
  half-demolished houses. There are also vacant lots, parked cars and a ready-mix truck.
- **Robot**: Clearpath Jackal parked inside gate 1 (`robots.JACKAL_CFG`, wheel joints `*_wheel_joint`).
  It does not move until you command wheel velocities. Onboard sensors from the stock USD: Bumblebee stereo
  camera (left/right), SICK LMS1xx 2D lidar, IMU.
- **Jackal camera window** (`robot_view.py`): the GUI shows the left stereo camera as RGB and
  **semantic segmentation** side by side with a class legend. Classes are set by `semantics.label_scene()`
  (ground, road, sidewalk, building, building_construction, scaffolding, crane, fence, pole, sign, barrier,
  vegetation, car, truck, construction_vehicle, material, equipment, site_facility, rubble, person, **hard_hat**,
  robot),
  with fixed colours (`semantics.CLASS_COLORS`). The helmet is a separate mesh in the character assets, so
  `hard_hat` is its own class (a worker without a helmet is all `person`). `--no_robot_view` turns it off; it costs one extra render
  (GUI about 60 → 33 FPS, still 1.00x real time).
- **People** (`people.py`, omni.anim.people): 2 workers with hard hats and 1 without walk loops.
  The no-hat worker's asset ships a helmet; `Person(hard_hat=False)` hides that mesh.
  The GUI has a camera window: site view or a 3rd-person follow camera per worker.

## Install
```bash
conda activate env_isaaclab
pip install -e ~/construction_site/source/construction_site
```

## Run
```bash
python ~/construction_site/scripts/view_site.py                     # GUI: crane + workers + camera window
python ~/construction_site/scripts/view_site.py --no_people
python ~/construction_site/scripts/view_site.py --headless --snapshot /tmp/snap --exit_after_snapshot  # Jackal RGB/seg PNGs
python ~/construction_site/scripts/view_site.py --headless --export  # -> source/construction_site/data/construction_site.usd (static)
python ~/construction_site/scripts/record_tour.py                    # captioned headless tour -> media/site_tour.mp4
python ~/construction_site/scripts/check_site.py --out /tmp/check    # prims, lane check, crane, Jackal drift, renders
python ~/construction_site/scripts/preview_assets.py --module construction_site.assets.vehicles --out /tmp/prev
```

`view_site.py` runs **real-time paced**: physics at `--physics_hz` (60), one render per displayed frame;
extra render-free physics steps catch up when rendering lags (`--max_substeps`); it sleeps when ahead
(`--no_realtime` disables this). It prints FPS / real-time factor every 10 s.
`scripts/bench_render.py` measures frame cost for a given `--dt` / `--render_interval` / `--rendering_mode`.

Measured on an RTX 5000 Ada laptop GPU (16 GB):
render ≈ 10.5 ms/frame and a physics-only step ≈ 2 ms. RTX `performance` mode barely changes this.
The GUI runs at 52–60 FPS at 1.00x real time. Before this change, every 1/120 s physics step was
rendered, which ran at about 0.8x real time.

| Item | Measured |
|---|---|
| Build time | about 11 s |
| Peak VRAM | about 7.5 GB |
| Peak RAM | about 6.7 GB |
| Headless speed | about 1.5x real time (60 Hz physics, render every step) |

## Use in your env
```python
from construction_site.scenes import ConstructionSiteSceneCfg   # ground, site, Jackal, lights
from construction_site.assets import ConstructionSiteCfg        # just the spawner
from construction_site.assets.terrain import height_at          # ground height (site frame)
from construction_site.assets.crane import TowerCraneAnimator   # call .update(dt) every step

site = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Site", spawn=ConstructionSiteCfg(dynamic_clutter=True))
```
Call `scene.write_data_to_sim()` every step (keeps the Jackal's zero wheel-velocity targets applied).
The Jackal settles about 5 cm during the first ~6 s after spawn and then stays put.

Moving crane parts and people are visual only (no colliders). The crane base and mast collide.

Good robot spawn points (site frame): front yard `(6.2, -4.6)`, piloti `(1.0, 1.5)`,
sidewalk `(-4.0, -7.9, 0.2)`, east yard `(12.0, -2.0)`.

Crane reference photos (Wikimedia Commons, CC0 / CC BY-SA) are in `references/crane/`.
