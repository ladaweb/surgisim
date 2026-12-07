"""Render stills of the PBR model with MuJoCo's Filament renderer (MuJoCo 4.1+).

    python render_filament.py                       # hero, closeup, overview, head_cam -> renders_pbr/*.png
    python render_filament.py closeup               # one camera
    python render_filament.py hero --target 6       # needle over target_6
    python render_filament.py --exposure 0.5        # fixed exposure (stops) instead of auto
    python render_filament.py --gfx opengl          # force OpenGL (or --gfx vulkan)
    python render_filament.py --software            # CPU rendering (slow, works without a GPU)

Exposure is chosen automatically so the surgical field lands at a pleasant brightness; pass --exposure
to pin it. Everything else (shadows, AO, bloom, tone mapping) comes from the <custom> block at the
bottom of insertion_robot_pbr.xml. Depth of field is added afterwards from Filament's depth pass.
"""
import argparse
import os
import time

import cv2
import mujoco
import numpy as np
from mujoco import mjrf
from mujoco.rendering.filament import model_scene, renderer
from PIL import Image

from render_hero import APERTURE, FOCUS, depth_of_field, pose_over_target

HERE = os.path.dirname(os.path.abspath(__file__))


def make_context(gfx, software):
    api = {
        "vulkan": mjrf.GraphicsApi.GRAPHICS_API_VULKAN,
        "opengl": mjrf.GraphicsApi.GRAPHICS_API_OPENGL,
        "default": mjrf.GraphicsApi.GRAPHICS_API_DEFAULT,
    }[gfx]
    try:
        return mjrf.Context(mjrf.ContextConfig(graphics_api=api, software_rendering=software))
    except Exception:  # noqa: BLE001
        if gfx != "default":
            raise
        # e.g. the Windows wheel of MuJoCo 4.1.0 has no Vulkan backend: fall back to OpenGL
        print("default graphics API failed; falling back to OpenGL")
        return mjrf.Context(mjrf.ContextConfig(graphics_api=mjrf.GraphicsApi.GRAPHICS_API_OPENGL,
                                               software_rendering=software))


class Shot:
    """One model, one scene, any number of cameras and sizes."""

    def __init__(self, ctx, m, d):
        self.ctx, self.m, self.d = ctx, m, d
        self.r = renderer.Renderer(ctx)
        clear = m.numeric("filament.clear_color").data if "filament.clear_color" in [m.numeric(i).name for i in range(m.nnumeric)] else [0, 0, 0, 1]
        ctx.set_clear_color([float(c) for c in clear[:3]])
        self.ms = model_scene.ModelScene(ctx, m, self.r.scene("scn"))
        self.ms.update(d)

    def set_exposure(self, stops):
        self.m.numeric("filament.cg.exposure").data[0] = stops
        self.ms.scene.configure_from_model(self.m)

    def render(self, cam, w, h):
        m, d = self.m, self.d
        vcam = mujoco.MjvCamera()
        vcam.type = int(mujoco.mjtCamera.mjCAMERA_FIXED)
        vcam.fixedcamid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        px = np.zeros((h, w, 3), np.uint8)
        self.r.target("out", px)
        view = renderer.View(scene="scn", target="out", camera=mujoco.mjv_camera2GLCamera(m, d, vcam))
        self.r.render([view])
        return px

    def render_depth(self, cam, w, h):
        """Depth along the optical axis in meters. The Filament depth pass returns near/z."""
        m, d = self.m, self.d
        vcam = mujoco.MjvCamera()
        vcam.type = int(mujoco.mjtCamera.mjCAMERA_FIXED)
        vcam.fixedcamid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        gl = mujoco.mjv_camera2GLCamera(m, d, vcam)
        buf = np.zeros((h, w), np.float32)
        self.r.target("depth", buf, mjrf.PixelFormat.PIXEL_FORMAT_R32F)
        self.r.render([renderer.View(scene="scn", target="depth", camera=gl,
                                     draw_mode=mjrf.DrawMode.DRAW_MODE_DEPTH, post_processing=False)])
        return gl.frustum_near / np.maximum(buf, 1e-9)

    def focus_pixel(self, cam, w, h):
        """Pixel where the focus site (needle tip) lands, for metering."""
        m, d = self.m, self.d
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        p = d.site(FOCUS[cam]).xpos - d.cam_xpos[cid]
        R = d.cam_xmat[cid].reshape(3, 3)
        x, y, z = R.T @ p                       # camera frame: +x right, +y up, -z forward
        f = (h / 2) / np.tan(np.radians(m.cam_fovy[cid]) / 2)
        return w / 2 + f * x / -z, h / 2 - f * y / -z


def luma_lin(img):
    v = img.astype(np.float32) / 255.0
    return (0.2126 * v[..., 0] + 0.7152 * v[..., 1] + 0.0722 * v[..., 2]) ** 2.2


def meter(shot, cam, target_lum, start, w=480, h=270):
    """Find an exposure (stops) that puts the mean luminance around the focus point at target_lum."""
    e = start
    for _ in range(4):
        shot.set_exposure(e)
        img = shot.render(cam, w, h)
        cx, cy = shot.focus_pixel(cam, w, h)
        yy, xx = np.mgrid[0:h, 0:w]
        disc = np.hypot(xx - cx, yy - cy) < 0.20 * h
        cur = float(np.clip(luma_lin(img)[disc].mean(), 1e-4, 1.0))
        step = float(np.clip(np.log2(target_lum / cur), -3, 3))
        print(f"  metering {cam}: exposure {e:+.2f} stops -> field luminance {cur:.3f}")
        if abs(step) < 0.08:
            break
        e += 0.85 * step
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cameras", nargs="*", default=["hero", "closeup", "overview", "head_cam"])
    ap.add_argument("--model", default=os.path.join(HERE, "insertion_robot_pbr.xml"))
    ap.add_argument("--out", default=os.path.join(HERE, "renders_pbr"))
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--ss", type=int, default=2, help="supersampling factor")
    ap.add_argument("--target", type=int, default=4)
    ap.add_argument("--reveal", default="1,2,3,6")
    ap.add_argument("--exposure", type=float, default=None, help="fixed exposure in stops (default: auto)")
    ap.add_argument("--field-luminance", type=float, default=0.24, help="auto-exposure target (linear, 0-1)")
    ap.add_argument("--no-dof", action="store_true", help="skip the lens blur")
    ap.add_argument("--ao", type=int, default=None, choices=[0, 1], help="force screen-space AO on/off")
    ap.add_argument("--gfx", default="default", choices=["default", "vulkan", "opengl"], help="graphics API (default lets MuJoCo choose)")
    ap.add_argument("--software", action="store_true", help="CPU rendering")
    a = ap.parse_args()

    m = mujoco.MjModel.from_xml_path(a.model)
    d = mujoco.MjData(m)
    if a.ao is not None:
        m.numeric("filament.ao.enabled").data[0] = a.ao
    pose_over_target(m, d, a.target, [int(k) for k in a.reveal.split(",") if k])
    try:
        ctx = make_context(a.gfx, a.software)
    except Exception as e:                       # noqa: BLE001
        raise SystemExit(f"Could not start Filament with --gfx {a.gfx}: {e}\nTry --gfx opengl, or --software.")
    shot = Shot(ctx, m, d)

    exposure = a.exposure
    if exposure is None:
        # always meter on the hero shot so one camera alone matches the full set
        exposure = meter(shot, "hero", a.field_luminance, float(m.numeric("filament.cg.exposure").data[0]))
    shot.set_exposure(exposure)
    print(f"exposure {exposure:+.2f} stops")

    os.makedirs(a.out, exist_ok=True)
    for cam in a.cameras:
        t = time.time()
        w, h = a.width * a.ss, a.height * a.ss
        img = shot.render(cam, w, h)
        aperture = 0.0 if a.no_dof else APERTURE.get(cam, 0.0)
        if aperture > 0:
            cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
            fwd = -d.cam_xmat[cid].reshape(3, 3)[:, 2]
            focus = float(np.dot(d.site(FOCUS[cam]).xpos - d.cam_xpos[cid], fwd))
            f_px = (h / 2) / np.tan(np.radians(m.cam_fovy[cid]) / 2)
            depth = shot.render_depth(cam, w, h)
            img = (np.clip(depth_of_field(img.astype(np.float32) / 255.0, depth, focus, f_px, aperture, a.ss), 0, 1) * 255 + 0.5).astype(np.uint8)
        if a.ss > 1:
            img = cv2.resize(img, (a.width, a.height), interpolation=cv2.INTER_AREA)
        path = os.path.join(a.out, f"{cam}.png")
        Image.fromarray(img).save(path)
        print(f"{cam}: {time.time() - t:.1f} s -> {path}")


if __name__ == "__main__":
    main()
