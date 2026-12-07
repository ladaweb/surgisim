"""Render polished stills of the surgisim model.

MuJoCo's classic renderer has no depth of field, bloom or anti-aliased shadows, so this script
renders at 2x resolution, then adds a depth-of-field blur from the depth buffer, a soft bloom,
a vignette and a light color grade before downsampling.

    python render_hero.py                      # hero, closeup, head_cam, overview -> renders/*.png
    python render_hero.py closeup              # one camera
    python render_hero.py hero --target 6      # needle over target_6
    python render_hero.py hero --ss 1 --raw    # fast, no post-processing

On a headless Linux box set MUJOCO_GL=egl first.
"""
import argparse
import os

import cv2
import mujoco
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
# Lens aperture in meters (bigger = shallower focus). 0 turns depth of field off.
APERTURE = {"hero": 0.008, "overview": 0.006, "closeup": 0.0022, "head_cam": 0.0, "video": 0.0016}
# What each camera focuses on.
FOCUS = {"hero": "needle_tip", "overview": "needle_tip", "closeup": "needle_tip", "head_cam": "needle_tip", "video": "needle_tip"}


def settle(m, d, steps):
    for _ in range(steps):
        mujoco.mj_step(m, d)


def pose_over_target(m, d, target, reveal):
    """Drive the three axes so the needle touches target_N, and show some inserted threads."""
    for k in reveal:
        m.geom(f"thread_{k}").rgba[3] = 1.0
    mujoco.mj_forward(m, d)
    t = d.site(f"target_{target}").xpos.copy()
    d.ctrl[:] = [t[1], t[0], 0.0]
    settle(m, d, 3000)
    d.ctrl[2] = -(d.site("needle_tip").xpos[2] - t[2])
    settle(m, d, 4000)
    err = np.linalg.norm(d.site("needle_tip").xpos - d.site(f"target_{target}").xpos) * 1e3
    print(f"needle over target_{target}: error {err:.2f} mm")


def depth_of_field(rgb, depth, focus, f_px, aperture, ss):
    """Blend progressively blurred copies of the image by per-pixel circle of confusion.

    Pixels behind the focus plane are blurred using only other background pixels, so sharp
    foreground objects do not leak a halo into the blurred background."""
    coc = aperture * f_px * np.abs(1.0 / focus - 1.0 / np.maximum(depth, 1e-3))
    sigma = np.clip(coc / 2.0, 0, 18 * ss)
    levels = np.array([0, 1.5, 3, 6, 10, 15, 22, 32]) * ss * 0.5
    far = depth > focus * 1.04
    wf = cv2.GaussianBlur(far.astype(np.float32), (0, 0), 1.0 * ss)[..., None]
    stack_near = [rgb] + [cv2.GaussianBlur(rgb, (0, 0), s) for s in levels[1:]]
    stack_far = [rgb]
    for s_ in levels[1:]:
        num = cv2.GaussianBlur(rgb * wf, (0, 0), s_)
        den = cv2.GaussianBlur(wf, (0, 0), s_)[..., None]
        stack_far.append(np.where(den > 1e-3, num / np.maximum(den, 1e-3), rgb))
    idx = np.interp(sigma, levels, np.arange(len(levels)))
    lo = np.clip(np.floor(idx).astype(int), 0, len(levels) - 2)
    w = (idx - lo)[..., None]

    def mix(stack):
        out = np.zeros_like(rgb)
        for i in range(len(levels) - 1):
            sel = lo == i
            if sel.any():
                out[sel] = stack[i][sel] * (1 - w[sel]) + stack[i + 1][sel] * w[sel]
        return out

    return np.where(far[..., None], mix(stack_far), mix(stack_near))


def post(rgb, depth, focus, f_px, aperture, ss):
    img = rgb.astype(np.float32) / 255.0
    if aperture > 0:
        img = depth_of_field(img, depth, focus, f_px, aperture, ss)
    # bloom: only the brightest highlights glow
    lum = img.max(axis=2)
    bright = np.clip((lum - 0.94) / 0.06, 0, 1)[..., None] * img
    bloom = cv2.GaussianBlur(bright, (0, 0), 12 * ss) * 0.16 + cv2.GaussianBlur(bright, (0, 0), 36 * ss) * 0.09
    img = 1 - (1 - img) * (1 - np.clip(bloom, 0, 1))
    # vignette
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2))
    img *= (1 - 0.30 * np.clip(rr - 0.45, 0, 1) ** 1.6)[..., None]
    # gentle S-curve with warm highlights and cool shadows
    img = np.clip(img, 0, 1)
    img = img * img * (3 - 2 * img) * 0.35 + img * 0.65
    shadows = (1 - img.mean(axis=2, keepdims=True)) ** 2
    img = img + shadows * np.array([-0.008, 0.002, 0.012]) + (1 - shadows) * np.array([0.006, 0.002, -0.006]) * img
    return np.clip(img, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cameras", nargs="*", default=["hero", "closeup", "head_cam", "overview"])
    ap.add_argument("--model", default=os.path.join(HERE, "insertion_robot.xml"))
    ap.add_argument("--out", default=os.path.join(HERE, "renders"))
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--ss", type=int, default=2, help="supersampling factor (needs offwidth/offheight in the XML)")
    ap.add_argument("--target", type=int, default=4)
    ap.add_argument("--reveal", default="1,2,3,6", help="comma list of inserted threads to show, or ''")
    ap.add_argument("--shadowsize", type=int, default=0, help="override the shadow-map resolution (e.g. 16384)")
    ap.add_argument("--raw", action="store_true", help="skip post-processing")
    a = ap.parse_args()

    m = mujoco.MjModel.from_xml_path(a.model)
    if a.shadowsize:
        m.vis.quality.shadowsize = a.shadowsize   # 8192 is the XML default; 16384 needs ~1 GB of GPU memory
    d = mujoco.MjData(m)
    reveal = [int(k) for k in a.reveal.split(",") if k]
    pose_over_target(m, d, a.target, reveal)

    os.makedirs(a.out, exist_ok=True)
    W, H = a.width * a.ss, a.height * a.ss
    r = mujoco.Renderer(m, H, W)
    for cam in a.cameras:
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam)
        r.update_scene(d, camera=cam)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(d, camera=cam)
        depth = r.render().copy()
        r.disable_depth_rendering()
        pos, fwd = d.cam_xpos[cid], -d.cam_xmat[cid].reshape(3, 3)[:, 2]
        focus = float(np.dot(d.site(FOCUS[cam]).xpos - pos, fwd))
        f_px = (H / 2) / np.tan(np.radians(m.cam_fovy[cid]) / 2)
        if a.raw:
            img = rgb.astype(np.float32) / 255.0
        else:
            img = post(rgb, depth, focus, f_px, APERTURE.get(cam, 0.0), a.ss)
        out = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        if a.ss > 1:
            out = cv2.resize(out, (a.width, a.height), interpolation=cv2.INTER_AREA)
        path = os.path.join(a.out, f"{cam}.png")
        Image.fromarray(out).save(path)
        print(f"{cam}: focus {focus:.3f} m -> {path}")


if __name__ == "__main__":
    main()
