"""Extra materials for the props assets, merged into builder.MATERIALS.

name: (diffuse rgb, roughness, metallic[, opacity])  -- names must not clash with other material files.
"""

MATERIALS = {
    # metals & finishes
    "prp_alu": ((0.74, 0.75, 0.77), 0.35, 0.8),  # aluminium window frames, security grills
    "prp_galv": ((0.58, 0.60, 0.61), 0.45, 0.7),  # galvanised crossarms, risers
    "prp_brass": ((0.72, 0.56, 0.25), 0.35, 0.9),  # valves, nozzles
    "prp_black": ((0.025, 0.025, 0.028), 0.6, 0.0),  # sticker print, handles, glands
    "prp_rust": ((0.38, 0.20, 0.10), 0.95, 0.2),
    "prp_reflective": ((0.97, 0.97, 0.95), 0.2, 0.25),  # retro-reflective white bands
    "prp_sticker_yellow": ((0.98, 0.80, 0.05), 0.5, 0.0),
    # masonry / stacked materials
    "prp_brick_b": ((0.56, 0.24, 0.15), 0.9, 0.0),
    "prp_brick_dark": ((0.28, 0.12, 0.08), 0.95, 0.0),
    "prp_block_b": ((0.56, 0.56, 0.53), 0.95, 0.0),
    "prp_block_dark": ((0.30, 0.30, 0.29), 1.0, 0.0),
    "prp_pallet_b": ((0.63, 0.51, 0.34), 0.85, 0.0),
    "prp_print_red": ((0.72, 0.10, 0.08), 0.7, 0.0),
    "prp_print_blue": ((0.10, 0.22, 0.55), 0.7, 0.0),
    "prp_belt": ((0.80, 0.78, 0.68), 0.9, 0.0),  # ton-bag lifting belts / PP straps
    "prp_sack_green": ((0.25, 0.45, 0.30), 0.9, 0.0),  # PP sack (마대)
    "prp_plywood_edge": ((0.42, 0.26, 0.12), 0.9, 0.0),
    "prp_plywood_raw": ((0.80, 0.63, 0.40), 0.85, 0.0),
    "prp_timber_end": ((0.80, 0.66, 0.46), 0.9, 0.0),
    "prp_timber_b": ((0.56, 0.42, 0.26), 0.85, 0.0),
    "prp_support": ((0.16, 0.33, 0.62), 0.45, 0.4),  # painted pipe-support outer tube
    # vegetation
    "prp_leaf_a": ((0.20, 0.34, 0.11), 0.95, 0.0),
    "prp_leaf_b": ((0.13, 0.25, 0.08), 0.95, 0.0),
    "prp_leaf_c": ((0.28, 0.38, 0.13), 0.95, 0.0),
    # street furniture
    "prp_pole": ((0.62, 0.62, 0.60), 0.85, 0.0),  # concrete utility pole
    "prp_porcelain": ((0.70, 0.72, 0.72), 0.3, 0.0),  # insulators
    "prp_transformer": ((0.52, 0.56, 0.56), 0.5, 0.4),
    # equipment
    "prp_ac_white": ((0.90, 0.90, 0.88), 0.5, 0.1),
    "prp_fan_dark": ((0.08, 0.08, 0.09), 0.6, 0.3),
    "prp_mud_water": ((0.24, 0.22, 0.16), 0.08, 0.1),
    "prp_ww_blue": ((0.10, 0.32, 0.58), 0.5, 0.3),  # wheel-wash paint
    "prp_elec_gray": ((0.70, 0.71, 0.67), 0.5, 0.3),  # distribution board cabinet
    "prp_gas_green": ((0.08, 0.38, 0.20), 0.4, 0.2),  # oxygen
    "prp_gas_yellow": ((0.88, 0.70, 0.08), 0.4, 0.2),  # acetylene
    "prp_gas_gray": ((0.58, 0.60, 0.62), 0.4, 0.4),  # LPG
    "prp_skip_blue": ((0.12, 0.28, 0.48), 0.6, 0.3),
    "prp_gen_body": ((0.85, 0.62, 0.10), 0.45, 0.3),  # generator canopy
    "prp_steel_green": ((0.15, 0.42, 0.30), 0.5, 0.3),  # rebar bender
    "prp_bucket": ((0.30, 0.31, 0.30), 0.6, 0.5),
    "prp_wb_green": ((0.14, 0.45, 0.26), 0.45, 0.3),  # wheelbarrow tray
    "prp_sign_blue": ((0.05, 0.25, 0.60), 0.6, 0.0),
    "prp_sky": ((0.55, 0.75, 0.92), 0.6, 0.0),
}
