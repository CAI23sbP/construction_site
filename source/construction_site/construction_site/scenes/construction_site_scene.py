"""Interactive scene config with the construction block, an outer ground plane, lighting and a parked Jackal.

Swap or add robots by subclassing::

    @configclass
    class MySceneCfg(ConstructionSiteSceneCfg):
        robot = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from construction_site.assets import ConstructionSiteCfg
from construction_site.robots import JACKAL_CFG


@configclass
class ConstructionSiteSceneCfg(InteractiveSceneCfg):
    num_envs: int = 1
    env_spacing: float = 56.0

    # large flat field around the 50 m block; top sits 5 mm below the site ground to avoid z-fighting
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.CuboidCfg(
            size=(400.0, 400.0, 0.2),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.30, 0.27, 0.20), roughness=1.0),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.105)),
    )

    site = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/ConstructionSite", spawn=ConstructionSiteCfg())

    jackal: ArticulationCfg = JACKAL_CFG.replace(prim_path="{ENV_REGEX_NS}/Jackal")

    sun = AssetBaseCfg(
        prim_path="/World/sun",
        spawn=sim_utils.DistantLightCfg(intensity=1500.0, color=(1.0, 0.96, 0.9), angle=0.5),
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.88, 0.25, 0.35, 0.2)),
    )
    sky = AssetBaseCfg(
        prim_path="/World/sky",
        spawn=sim_utils.DomeLightCfg(intensity=350.0, color=(0.75, 0.82, 0.95)),
    )
