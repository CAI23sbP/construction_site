# construction_site

Procedural **30 m x 30 m** redevelopment-area construction site for Isaac Lab, built entirely from
USD primitives + one height-field mesh (no external assets). Intended for wheeled mobile robots.

- **Villa (center)**: 5-storey RC villa under construction — 1F piloti parking (drive-in edge ramp),
  2F brick + glazed windows, 3F brick (unglazed), 4F block infill, 5F euroform columns, shoring
  props, roof-deck formwork + rebar mat; system scaffolding with dust netting (S + E faces),
  material hoist (W face).
- **Site**: EGI temporary fence with gate, site office container, toilet, water tank, 1-ton truck,
  rebar bundles, brick/block/cement pallets, euroform/plywood/timber stacks, shoring props, jumbo bags,
  sand pile, cones, drums, notice board.
- **Street**: 2-lane road (centre line, parking bays, crosswalk), west alley, paver sidewalk with curb,
  lowered crossings at the crosswalk and gate driveway, utility poles + wires, hydrant, bollards,
  street trees, parked cars, ready-mix truck.
- **Redevelopment lots** (N/E): rough terrain with soil mounds and a dug pit, rubble heaps,
  remains of old houses, trees, mini excavator, informal dirt-lot parking.

## Install
```bash
conda activate env_isaaclab
pip install -e ~/construction_site/source/construction_site
```

## Run
```bash
python ~/construction_site/scripts/view_site.py
python ~/construction_site/scripts/view_site.py --headless --export   # -> source/construction_site/data/construction_site.usd
```

## Use in your env
```python
from construction_site.scenes import ConstructionSiteSceneCfg   # full scene (outer ground, site, lights)
from construction_site.assets import ConstructionSiteCfg        # just the spawner
from construction_site.assets.terrain import height_at          # ground height (site frame) for spawning robots

site = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Site", spawn=ConstructionSiteCfg(dynamic_clutter=True))
```
Good robot spawn points (site frame): front yard `(5.5, -5.0)`, piloti `(1.0, 1.5)`, sidewalk `(-4.0, -7.9, 0.2)`.
