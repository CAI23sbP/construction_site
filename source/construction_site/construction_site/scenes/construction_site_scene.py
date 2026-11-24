"""Interactive scene config with the construction site, an outer ground plane and lighting.

Add a robot by subclassing::

    @configclass
    class MySceneCfg(ConstructionSiteSceneCfg):
        robot = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from construction_site.assets import ConstructionSiteCfg


@configclass
class ConstructionSiteSceneCfg(InteractiveSceneCfg):
    num_envs: int = 1
    env_spacing: float = 36.0

    # large flat field around the site; top sits 5 mm below the site dirt to avoid z-fighting
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.CuboidCfg(
            size=(200.0, 200.0, 0.2),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.30, 0.27, 0.20), roughness=1.0),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.105)),
    )

    site = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/ConstructionSite", spawn=ConstructionSiteCfg())

    sun = AssetBaseCfg(
        prim_path="/World/sun",
        spawn=sim_utils.DistantLightCfg(intensity=1500.0, color=(1.0, 0.96, 0.9), angle=0.5),
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.88, 0.25, 0.35, 0.2)),
    )
    sky = AssetBaseCfg(
        prim_path="/World/sky",
        spawn=sim_utils.DomeLightCfg(intensity=350.0, color=(0.75, 0.82, 0.95)),
    )
