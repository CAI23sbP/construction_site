"""Extra materials for the site layout, tower crane and neighbourhood ground, merged into builder.MATERIALS.

name: (diffuse rgb, roughness, metallic[, opacity])  -- names must not clash with other material files.
"""

MATERIALS = {
    # tower crane (yellow lattice, red/white accents, galvanised grating)
    "crane_yellow": ((0.88, 0.62, 0.04), 0.45, 0.25),
    "crane_red": ((0.72, 0.07, 0.05), 0.45, 0.2),
    "crane_white": ((0.86, 0.86, 0.84), 0.4, 0.2),
    "crane_grey": ((0.32, 0.33, 0.35), 0.45, 0.6),
    "crane_grating": ((0.48, 0.49, 0.50), 0.6, 0.5),
}
