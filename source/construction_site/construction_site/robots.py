"""Robot configs used in the construction-site scenes."""

import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

JACKAL_USD = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.5/Isaac/Robots/Clearpath/Jackal/"
    "jackal.usd"
)


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


JACKAL_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=JACKAL_USD,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=1
        ),
    ),
    # parked inside gate 1 on the front yard, facing the villa (north)
    init_state=ArticulationCfg.InitialStateCfg(pos=(6.2, -4.6, 0.066), rot=_yaw_quat(math.pi / 2)),
    actuators={
        # velocity-controlled wheels; with zero velocity targets the robot stays parked (brake-like damping)
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=[".*_wheel_joint"], effort_limit=80.0, velocity_limit=20.0, stiffness=0.0,
            damping=1000.0,
        ),
    },
)
"""Clearpath Jackal (4 wheel joints: {front,rear}_{left,right}_wheel_joint), parked; drive it later by
setting joint velocity targets (e.g. ``robot.set_joint_velocity_target``)."""
