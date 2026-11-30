"""Extra materials for the vehicles assets, merged into builder.MATERIALS.

name: (diffuse rgb, roughness, metallic[, opacity])  -- names must not clash with other material files.
"""

MATERIALS = {
    # trim & small parts
    "veh_chrome": ((0.80, 0.81, 0.83), 0.08, 1.0),
    "veh_trim_black": ((0.025, 0.025, 0.028), 0.55, 0.0),
    "veh_underbody": ((0.035, 0.035, 0.035), 0.9, 0.0),
    "veh_indicator": ((0.95, 0.50, 0.04), 0.2, 0.0),
    "veh_reverse_lens": ((0.80, 0.80, 0.78), 0.15, 0.1),
    "veh_mirror": ((0.55, 0.60, 0.66), 0.03, 1.0),
    # licence plates (white private / yellow commercial) and their characters
    "veh_plate_white": ((0.92, 0.92, 0.90), 0.5, 0.0),
    "veh_plate_yellow": ((0.93, 0.74, 0.10), 0.5, 0.0),
    "veh_plate_text": ((0.03, 0.03, 0.04), 0.6, 0.0),
    # wheels
    "veh_rim_dark": ((0.16, 0.16, 0.17), 0.35, 0.8),
    "veh_wheel_steel": ((0.72, 0.73, 0.74), 0.35, 0.55),
    "veh_brake": ((0.30, 0.28, 0.26), 0.6, 0.7),
    # trucks
    "veh_alu": ((0.78, 0.79, 0.80), 0.35, 0.45),
    "veh_frame_gray": ((0.17, 0.17, 0.18), 0.55, 0.5),
    "veh_cab_blue": ((0.10, 0.22, 0.48), 0.3, 0.4),
    "veh_dump_body": ((0.22, 0.29, 0.38), 0.55, 0.35),
    "veh_dump_worn": ((0.26, 0.24, 0.22), 0.85, 0.4),
    "veh_tarp": ((0.06, 0.16, 0.10), 0.85, 0.0),
    "veh_drum_orange": ((0.86, 0.24, 0.03), 0.5, 0.1),
    "veh_drum_white": ((0.90, 0.90, 0.88), 0.45, 0.1),
    # excavator
    "veh_exc_yellow": ((0.92, 0.64, 0.06), 0.45, 0.15),
    "veh_exc_dark": ((0.12, 0.12, 0.13), 0.6, 0.3),
    "veh_track_steel": ((0.11, 0.10, 0.095), 0.75, 0.6),
}
