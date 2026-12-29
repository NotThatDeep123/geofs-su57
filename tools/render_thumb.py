"""Render the 320x180 Aircraft Menu thumbnail into models/su57_thumb.png."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import generate_su57 as g
from preview_render import render_view
from png_utils import save_png


def main():
    textures = g.generate_textures()
    canopy_glass, canopy_arch, cockpit_seat = g.build_canopy()
    il_o, il_i = g.build_intake(+1)
    ir_o, ir_i = g.build_intake(-1)
    nl, al = g.build_nozzle(+1)
    nr, ar = g.build_nozzle(-1)
    raw_parts = [
        ("fuselage", g.build_fuselage(), 0), ("radome", g.build_radome_tip(), 1),
        ("irst_sensor", g.build_irst_sensor(), 3), ("canopy_glass", canopy_glass, 2),
        ("canopy_frame", canopy_arch, 3), ("cockpit_seat", cockpit_seat, 3),
        ("nacelle_left", g.build_nacelle(+1), 0), ("nacelle_right", g.build_nacelle(-1), 0),
        ("intake_left", il_o, 0), ("intake_left_duct", il_i, 3),
        ("intake_right", ir_o, 0), ("intake_right_duct", ir_i, 3),
        ("nozzle_left", nl, 4), ("nozzle_right", nr, 4),
        ("afterburner_left", al, 6), ("afterburner_right", ar, 6),
        ("wing_left", g.build_wing(+1), 0), ("wing_right", g.build_wing(-1), 0),
        ("levcon_left", g.build_levcon(+1), 0), ("levcon_right", g.build_levcon(-1), 0),
        ("hstab_left", g.build_hstab(+1), 0), ("hstab_right", g.build_hstab(-1), 0),
        ("vstab_left", g.build_vstab(+1), 5), ("vstab_right", g.build_vstab(-1), 5),
        ("nav_light_red", g.build_sphere((-4.35, +7.05, -0.05), 0.085), 7),
        ("nav_light_green", g.build_sphere((-4.35, -7.05, -0.05), 0.085), 8),
        ("nav_light_tail", g.build_sphere((-10.02, 0.0, 0.14), 0.075), 9),
    ]
    mats = [
        {"tex": "camo_atlas", "bc": [1, 1, 1], "m": 0.12, "r": 0.72, "e": [0, 0, 0]},
        {"tex": None, "bc": [0.22, 0.25, 0.29], "m": 0.14, "r": 0.65, "e": [0, 0, 0]},
        {"tex": None, "bc": [0.54, 0.44, 0.22], "m": 0.90, "r": 0.07, "e": [0, 0, 0]},
        {"tex": None, "bc": [0.06, 0.07, 0.09], "m": 0.20, "r": 0.82, "e": [0, 0, 0]},
        {"tex": "nozzle_metal", "bc": [1, 1, 1], "m": 0.88, "r": 0.34, "e": [0, 0, 0]},
        {"tex": "vstab_camo", "bc": [1, 1, 1], "m": 0.12, "r": 0.72, "e": [0, 0, 0]},
        {"tex": None, "bc": [0.35, 0.55, 1.0], "m": 0.0, "r": 0.2, "e": [0.85, 0.45, 0.18]},
        {"tex": None, "bc": [1, 0.12, 0.12], "m": 0.0, "r": 0.2, "e": [1, 0.08, 0.08]},
        {"tex": None, "bc": [0.12, 1, 0.3], "m": 0.0, "r": 0.2, "e": [0.08, 1, 0.25]},
        {"tex": None, "bc": [1, 1, 1], "m": 0.0, "r": 0.2, "e": [1, 0.98, 0.92]},
    ]
    meshes = [{
        "positions": p[1][0], "normals": p[1][1], "uvs": p[1][2], "indices": p[1][3],
        "texture": textures[mats[p[2]]["tex"]] if mats[p[2]]["tex"] else None,
        "base_color": mats[p[2]]["bc"] + [1.0], "metallic": mats[p[2]]["m"],
        "roughness": mats[p[2]]["r"], "emissive": mats[p[2]]["e"],
    } for p in raw_parts]
    img = render_view(
        meshes, width=320, height=180,
        eye=(16.5, 13.0, 6.2), target=(-0.2, 0.0, 0.3), up=(0, 0, 1),
        fov_deg=36.0, bg_top=(68, 104, 148), bg_bot=(28, 46, 70),
    )
    out = os.path.join(ROOT, "models", "su57_thumb.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_png(out, img)
    print(f"Saved thumbnail: {out}")


if __name__ == "__main__":
    main()
