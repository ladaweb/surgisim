"""Build the physically based (Filament) variant of the insertion-robot model.

Reads insertion_robot.xml (the classic-renderer model, untouched) and writes:

  insertion_robot_pbr.xml     same scene, PBR materials, photometric lights, image-based
                              lighting, soft shadows, SSAO, bloom, colour grading
  assets/pbr/*.png            normal and packed occlusion/roughness/metallic (ORM) maps

Run it again after gen_assets.py (it never edits the classic model):
    python make_pbr.py
    python make_pbr.py --no-normal-maps        # skip the micro-relief maps
    python make_pbr.py --flip-normals          # if the surface relief looks inverted (pits instead of bumps)
"""
import argparse
import os
import re

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import gen_assets as G

HERE = os.path.dirname(os.path.abspath(__file__))
PBR_DIR = os.path.join(HERE, "assets", "pbr")


# Tangent-space sign. With MuJoCo 4.1.0's Filament renderer a map encoded as n = (-dh/dx, -dh/dy, 1)
# reads as a pit under raking light; a synthetic dome under the rake light lit correctly only with both
# channels negated, so the default encodes n = (+dh/dx, +dh/dy, 1). `--flip-normals` undoes that.
NORMAL_SIGN = -1.0


def save_rgb(path, arr):
    """arr: (h, w, 3) floats in [0, 1], row 0 = lowest v (flipped on write: OBJ v runs bottom-to-top)."""
    Image.fromarray((np.clip(arr, 0, 1)[::-1] * 255 + 0.5).astype(np.uint8)).save(path)


# ------------------------------------------------------------------ cortex maps
def brain_pbr_maps(flip=False, relief=1.0):
    M = G.brain_maps()
    X, Y, f, ao, base, art, vein, sulc = (M[k] for k in ("X", "Y", "f", "ao", "base", "art", "vein", "sulc"))
    px = 2 * G.R / G.TEX

    # Albedo keeps most of the classic baked cavity shading: shadow maps cannot resolve the 1 mm sulci,
    # and screen-space AO is off by default (it speckles large flat surfaces).
    alb = base * (1 - 0.38 * ao[..., None])
    alb = G.lerp(alb, sulc * 0.72, (0.25 * ao)[..., None])
    save_rgb(f"{PBR_DIR}/brain_albedo.png", alb)

    # Occlusion / roughness / metallic. The cortex is wet: low roughness on the crowns, slightly
    # rougher in the sulci, glossy vessel walls, and patchy sheen from the arachnoid film.
    occl = 1 - 0.80 * ao
    patch = G.fbm(X / 0.0021 + 7.0, Y / 0.0021 + 3.0, 3)
    rough = 0.30 + 0.07 * G.smoothstep(0.05, 0.70, f) + 0.06 * patch
    rough = G.lerp(rough, 0.20, np.clip(art + 0.8 * vein, 0, 1))
    orm = np.stack([occl, np.clip(rough, 0.05, 1), np.zeros_like(rough)], axis=2)
    save_rgb(f"{PBR_DIR}/brain_orm.png", orm)

    # Micro-relief normal map (tangent space, +Y = +v = up in the OBJ image). The mesh already carries
    # the folds; this adds the sub-0.1 mm pial texture and lets painted vessels stand off the surface.
    h = (7e-6 * G.fbm(X / 0.00032 + 40.0, Y / 0.00032 + 11.0, 3)
         + 3e-6 * G.fbm(X / 0.00011 + 5.0, Y / 0.00011 + 17.0, 2)
         + 4.5e-5 * ndi.gaussian_filter(np.clip(art + 1.15 * vein, 0, 1), 0.9))
    hy, hx = np.gradient(h, px)                # rows increase with +y in this array
    sg = NORMAL_SIGN * (-1.0 if flip else 1.0)
    n = np.stack([-hx * sg * relief, -hy * sg * relief, np.ones_like(h)], axis=2)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    save_rgb(f"{PBR_DIR}/brain_normal.png", n * 0.5 + 0.5)


# ------------------------------------------------------------------ head / drape maps
def head_pbr_maps(flip=False):
    n = 1024
    g = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(g * 0.19, g * 0.19)

    def orm(name, rough, var, scale):
        r = rough + var * G.fbm(X / scale, Y / scale, 3)
        save_rgb(f"{PBR_DIR}/{name}_orm.png", np.stack([np.ones_like(r), np.clip(r, 0.05, 1), np.zeros_like(r)], axis=2))

    orm("bone", 0.62, 0.03, 0.006)      # dry cortical bone, chalky
    orm("skin", 0.46, 0.07, 0.004)      # moist scalp edge
    orm("drape", 0.78, 0.05, 0.003)

    # drape: woven fabric relief
    wx = np.sin(X * 2 * np.pi / 0.0011)
    wy = np.sin(Y * 2 * np.pi / 0.0011)
    h = 3e-5 * (0.5 + 0.5 * wx * wy)
    px = 0.19 / n
    hy, hx = np.gradient(h, px)
    sg = NORMAL_SIGN * (-1.0 if flip else 1.0)
    nn = np.stack([-hx * sg, -hy * sg, np.ones_like(h)], axis=2)
    nn /= np.linalg.norm(nn, axis=2, keepdims=True)
    save_rgb(f"{PBR_DIR}/drape_normal.png", nn * 0.5 + 0.5)


# ------------------------------------------------------------------ XML transform
# name -> replacement <material .../> line (PBR). Materials not listed stay as they are; the
# emissive ones (led, status_ok, lamp, thread) deliberately keep the classic definition.
def materials(normal_maps):
    nrm_brain = '<layer texture="brain_normal" role="normal"/>' if normal_maps else ""
    nrm_drape = '<layer texture="drape_normal" role="normal"/>' if normal_maps else ""
    return {
        "floor": '<material name="floor" rgba="0.075 0.085 0.095 1" roughness="0.16" metallic="0" reflectance="0.30"/>',
        "white": '<material name="white" rgba="0.86 0.87 0.89 1" roughness="0.30" metallic="0"/>',
        "offwhite": '<material name="offwhite" rgba="0.74 0.76 0.79 1" roughness="0.36" metallic="0"/>',
        "graphite": '<material name="graphite" rgba="0.16 0.17 0.19 1" roughness="0.42" metallic="0"/>',
        "rail": '<material name="rail" rgba="0.62 0.64 0.67 1" roughness="0.22" metallic="1"/>',
        "steel": '<material name="steel" rgba="0.66 0.68 0.71 1" roughness="0.30" metallic="1"/>',
        "glass": '<material name="glass" rgba="0.03 0.035 0.05 1" roughness="0.04" metallic="0"/>',
        "accent": '<material name="accent" rgba="0.12 0.45 0.85 1" roughness="0.32" metallic="0"/>',
        "drape_flat": '<material name="drape_flat" rgba="0.07 0.15 0.18 1" roughness="0.85" metallic="0"/>',
        "dura": '<material name="dura" rgba="0.82 0.68 0.64 1" roughness="0.34" metallic="0"/>',
        "pad": '<material name="pad" rgba="0.19 0.21 0.24 1" roughness="0.70" metallic="0"/>',
        "implant": '<material name="implant" rgba="0.80 0.82 0.85 1" roughness="0.28" metallic="0.6"/>',
        "implant_cap": '<material name="implant_cap" rgba="0.12 0.13 0.15 1" roughness="0.15" metallic="0"/>',
        "artery": '<material name="artery" rgba="0.82 0.07 0.07 1" roughness="0.20" metallic="0"/>',
        "vein": '<material name="vein" rgba="0.34 0.07 0.25 1" roughness="0.24" metallic="0"/>',
        # textured materials: albedo + (normal) + packed ORM
        "bone": '<material name="bone" rgba="0.72 0.72 0.72 1"><layer texture="bone_t" role="rgb"/><layer texture="bone_orm" role="orm"/></material>',
        "skin": '<material name="skin" rgba="0.92 0.92 0.92 1"><layer texture="skin_t" role="rgb"/><layer texture="skin_orm" role="orm"/></material>',
        "drape": f'<material name="drape"><layer texture="drape_t" role="rgb"/>{nrm_drape}<layer texture="drape_orm" role="orm"/></material>',
        "brain": f'<material name="brain"><layer texture="brain_albedo" role="rgb"/>{nrm_brain}<layer texture="brain_orm" role="orm"/></material>',
    }


EXTRA_TEXTURES = """
    <!-- PBR maps (made by make_pbr.py). Albedo is sRGB; normal and ORM maps are linear data. -->
    <texture name="env" type="skybox" builtin="gradient" rgb1="0.90 0.94 1.00" rgb2="0.16 0.18 0.21" width="512" height="512"/>
    <texture name="bone_orm" type="2d" file="pbr/bone_orm.png" colorspace="linear"/>
    <texture name="skin_orm" type="2d" file="pbr/skin_orm.png" colorspace="linear"/>
    <texture name="drape_orm" type="2d" file="pbr/drape_orm.png" colorspace="linear"/>
    <texture name="drape_normal" type="2d" file="pbr/drape_normal.png" colorspace="linear"/>
    <texture name="brain_albedo" type="2d" file="pbr/brain_albedo.png" colorspace="sRGB"/>
    <texture name="brain_orm" type="2d" file="pbr/brain_orm.png" colorspace="linear"/>
    <texture name="brain_normal" type="2d" file="pbr/brain_normal.png" colorspace="linear"/>
"""

# Photometric lights (candela). Colours are the classic diffuse colours; intensities are set so the
# surgical lamp lights the window at roughly 100 klx, like an operating-room lamp.
LIGHTS = {
    "surgical_spot": dict(intensity=48000, softness=0.55, bulbradius=0.020, castshadow="true", cutoff=14),
    "fill": dict(intensity=3500, softness=0.5, bulbradius=0.10, castshadow="false"),
    "rake": dict(intensity=80000, softness=0.30, bulbradius=0.012, castshadow="true"),
    "robot_key": dict(intensity=12000, softness=0.5, bulbradius=0.05, castshadow="true"),
    "rim": dict(intensity=9000, softness=0.5, bulbradius=0.08, castshadow="false"),
    "led_ring_light": dict(intensity=100, softness=0.5, bulbradius=0.006, castshadow="false"),
}

# The surgical spot sits inside its own lamp housing; the housing must not shadow the room.
NO_SHADOW_GEOMS = ["lamp_head", "lamp_face"]

CUSTOM = """
  <!-- Filament render settings (read by the Studio viewer and render_filament.py) -->
  <custom>
    <numeric name="filament.clear_color" data="0.035 0.045 0.06 1"/>
    <text name="filament.shadows.type" data="pcf"/>
    <numeric name="filament.shadows.map_size" data="4096"/>
    <numeric name="filament.ao.enabled" data="{ao}"/>
    <numeric name="filament.bloom.enabled" data="1"/>
    <numeric name="filament.bloom.strength" data="0.10"/>
    <text name="filament.bloom.quality" data="high"/>
    <numeric name="filament.vignette.enabled" data="1"/>
    <numeric name="filament.vignette.midpoint" data="0.6"/>
    <numeric name="filament.cg.exposure" data="{exposure}"/>
    <numeric name="filament.cg.contrast" data="1.06"/>
    <text name="filament.cg.tone_mapping" data="pbr_neutral"/>
    <text name="filament.material.base_color_type" data="srgb"/>
  </custom>
"""


def build_xml(src, normal_maps, exposure, env_intensity, ao):
    xml = open(src).read()
    for name, line in materials(normal_maps).items():
        pat = re.compile(rf'^[ \t]*<material name="{name}"[^>]*?/>[ \t]*$', re.M)
        assert pat.search(xml), f"material {name} not found in {src}"
        xml = pat.sub("    " + line, xml, count=1)
    # extra textures go in right after the sky texture
    sky = re.search(r'^[ \t]*<texture name="sky".*$', xml, re.M)
    xml = xml[:sky.end()] + "\n" + EXTRA_TEXTURES.rstrip("\n") + xml[sky.end():]
    # photometric lights
    for name, kw in LIGHTS.items():
        pat = re.compile(rf'(<light name="{name}"[^>]*?)\s*(/?>)')
        m = pat.search(xml)
        assert m, f"light {name} not found"
        head = re.sub(r'\s(castshadow|intensity|softness|bulbradius)="[^"]*"', "", m.group(1))
        if "cutoff" in kw:
            head = re.sub(r'\scutoff="[^"]*"', "", head)
            head += f' cutoff="{kw["cutoff"]}"'
        attrs = f' intensity="{kw["intensity"]}" softness="{kw["softness"]}" bulbradius="{kw["bulbradius"]}" castshadow="{kw["castshadow"]}"'
        xml = xml[:m.start()] + head + attrs + m.group(2) + xml[m.end():]
    for g in NO_SHADOW_GEOMS:
        pat = re.compile(rf'(<geom name="{g}"[^>]*?)(\s*/>)')
        assert pat.search(xml), g
        xml = pat.sub(r'\1 castshadow="false"\2', xml, count=1)
    # Needle: a bright, polished, partly dielectric finish so it reads against the dark room
    # (a pure metal only reflects the dark surroundings and renders almost black).
    needle_geom = '<geom name="needle" type="cylinder" fromto="0 0 -0.048  0 0 -0.110" size="0.00035" material="steel"'
    assert needle_geom in xml
    xml = xml.replace(needle_geom, needle_geom.replace('material="steel"', 'material="needle"'))
    xml = xml.replace('<material name="steel"', '<material name="needle" rgba="0.88 0.90 0.94 1" roughness="0.18" metallic="0.35"/>\n    <material name="steel"', 1)
    # image-based light (room ambient + reflections), right before the floor
    floor = re.search(r'^[ \t]*<geom name="floor"', xml, re.M)
    env = f'    <light name="room" type="image" texture="env" intensity="{env_intensity}"/>\n\n'
    xml = xml[:floor.start()] + env + xml[floor.start():]
    xml = xml.replace("</mujoco>", CUSTOM.format(exposure=exposure, ao=int(ao)) + "</mujoco>")
    # tighter depth range than the classic model: better depth precision for shadows and AO
    near_far = '<map znear="0.002" zfar="20" haze="0.0"/>'
    assert near_far in xml
    xml = xml.replace(near_far, '<map znear="0.004" zfar="8" haze="0.0"/>')
    xml = xml.replace("<mujoco model=\"surgisim_insertion_robot\">", "<mujoco model=\"surgisim_insertion_robot_pbr\">", 1)
    banner = ("<!-- GENERATED by make_pbr.py from insertion_robot.xml. Do not edit; edit the classic model and re-run.\n"
              "     View it with:  python -m mujoco.studio.viewer --model=insertion_robot_pbr.xml  (needs MuJoCo 4.1+) -->\n")
    return banner + xml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(HERE, "insertion_robot.xml"))
    ap.add_argument("--out", default=os.path.join(HERE, "insertion_robot_pbr.xml"))
    ap.add_argument("--no-normal-maps", action="store_true")
    ap.add_argument("--flip-normals", action="store_true", help="negate both normal-map channels (if relief looks inverted on your build)")
    ap.add_argument("--relief", type=float, default=1.0, help="normal-map strength")
    ap.add_argument("--exposure", type=float, default=1.5, help="filament.cg.exposure, in stops (the lamp is photometric, so this sets overall brightness)")
    ap.add_argument("--env", type=float, default=2000, help="image-light (room ambient) intensity")
    ap.add_argument("--ao", action="store_true", help="enable screen-space AO (can speckle large flat surfaces)")
    ap.add_argument("--keep-maps", action="store_true", help="do not regenerate the PNG maps")
    a = ap.parse_args()
    os.makedirs(PBR_DIR, exist_ok=True)
    if not a.keep_maps:
        brain_pbr_maps(a.flip_normals, a.relief)
        head_pbr_maps(a.flip_normals)
    xml = build_xml(a.src, not a.no_normal_maps, a.exposure, a.env, a.ao)
    open(a.out, "w").write(xml)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
