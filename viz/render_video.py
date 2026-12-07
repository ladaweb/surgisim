"""Render an MP4 of the robot inserting all eight threads, with MuJoCo's Filament renderer.

    python render_video.py                        # tight 'video' camera, 1080p -> renders_pbr/insertion_video.mp4
    python render_video.py --preview              # quick low-res check (640x360, no supersampling)
    python render_video.py --camera hero          # another camera: hero, overview, closeup, head_cam, video
    python render_video.py --targets 1,4,6        # only some targets
    python render_video.py --software             # no GPU (very slow)

For every thread the needle goes back to the implant, hooks the thread's loop, carries it to its
target, inserts it and retracts. The motion here is a simple stand-in. The Rust simulator is the
source of truth for real runs; this script only draws.

Needs:  pip install "imageio[ffmpeg]"
"""
import argparse
import os
import time

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

from render_filament import APERTURE, FOCUS, Shot, depth_of_field, make_context

HERE = os.path.dirname(os.path.abspath(__file__))

TRAVEL_HEIGHT = 0.006     # needle tip clearance above the target while moving, m
INSERT_DEPTH = 0.0015     # how far the tip goes into the tissue, m
# phase durations, seconds
T_MOVE, T_DESCEND, T_INSERT, T_DWELL, T_RETRACT = 0.9, 0.45, 0.30, 0.15, 0.60
T_INTRO, T_OUTRO = 1.2, 2.0
# picking a thread up from the implant
T_PICK_DESCEND, T_HOOK, T_PICK_LIFT = 0.30, 0.25, 0.30
PICKUP_CLEARANCE = 0.0002  # tip height above the top of the implant when it hooks a loop, m
# long moves between the implant and a target take longer than short ones
LEG_SPEED, T_LEG_MIN, T_LEG_MAX = 0.045, 0.5, 1.4   # m/s, s, s


def ease(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def _capsule_ends(m, g):
    """Endpoints of capsule geom g in its body frame."""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.geom_quat[g])
    ax = R.reshape(3, 3)[:, 2] * m.geom_size[g][1]
    return m.geom_pos[g] - ax, m.geom_pos[g] + ax


def _bezier(p0, c1, c2, p1, n):
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * c1 + 3 * (1 - t) * t * t * c2 + (t ** 3) * p1


PLACED_RGBA = np.array([0.30, 0.55, 0.95, 1.0])   # target colour once its thread is in


class Robot:
    def __init__(self, m, d):
        self.m, self.d = m, d
        self.qx = m.joint("x").qposadr[0]
        self.qy = m.joint("y").qposadr[0]
        self.qz = m.joint("depth").qposadr[0]
        d.qpos[:] = 0
        mujoco.mj_forward(m, d)
        self.tip_z0 = d.site("needle_tip").xpos[2]
        self.brain_pos = d.body("brain").xpos.copy()
        self.focus = None        # world point the lens focuses on (the brain under the needle)
        self.surface_z = None
        self.tails, self.carry = {}, []
        for g in range(m.ngeom):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if name.startswith("tail_"):
                _, i, k = name.split("_")
                self.tails.setdefault(int(i), []).append((int(k), g))
            elif name.startswith("carry_"):
                self.carry.append((int(name.split("_")[1]), g))
        self.carry = [g for _, g in sorted(self.carry)]
        self.tail_pts = {}
        for i in self.tails:
            self.tails[i] = [g for _, g in sorted(self.tails[i])]
            pts = [_capsule_ends(m, self.tails[i][0])[0]] + [_capsule_ends(m, g)[1] for g in self.tails[i]]
            self.tail_pts[i] = np.array(pts)          # brain frame, target -> implant
            for g in self.tails[i]:
                m.geom_rgba[g][3] = 0.0
        # Where the needle hooks thread i: on top of the implant, where that thread leaves it.
        cap = m.geom("implant_cap")
        top = cap.pos[2] + cap.size[1]
        self.pickup = {i: self.brain_pos + np.array([self.tail_pts[i][-1][0], self.tail_pts[i][-1][1],
                                                     top + PICKUP_CLEARANCE]) for i in self.tails}
        for g in self.carry:
            m.geom_rgba[g][3] = 0.0
        m.site_rgba[m.site("needle_tip").id][3] = 0.0   # hide the debug marker on the tip

    def carried_curve(self, i, end):
        """Thread i hanging from the implant to `end` (brain frame): it runs up along the needle,
        then arcs over to the implant."""
        P = self.tail_pts[i]
        p1 = P[-1]
        inward = p1[:2] - end[:2]
        inward = np.append(inward / (np.linalg.norm(inward) + 1e-9), 0.0)
        # A short thread has no slack to arch with: fade the arch in over the first 8 mm.
        lift = float(np.clip(np.linalg.norm(end - p1) / 0.008, 0.0, 1.0))
        c1 = end + np.array([0, 0, 0.0045]) * lift
        c2 = p1 - inward * 0.004 * lift + np.array([0, 0, 0.0015]) * lift
        return _bezier(end, c1, c2, p1, len(P))

    def pose_carry(self, pts):
        m = self.m
        if pts is None:
            for g in self.carry:
                m.geom_rgba[g][3] = 0.0
            return
        for k, g in enumerate(self.carry):
            a, b = pts[k], pts[k + 1]
            v = b - a
            L = np.linalg.norm(v)
            m.geom_pos[g] = (a + b) / 2
            q = np.zeros(4)
            mujoco.mju_quatZ2Vec(q, v / L if L > 1e-12 else np.array([0, 0, 1.0]))
            m.geom_quat[g] = q
            m.geom_size[g][1] = max(L / 2, 1e-6)
            m.geom_rgba[g][3] = 1.0

    def place(self, x, y, tip_z, carry=None, settle=None):
        """Move the needle tip to (x, y, tip_z). carry=i: thread i hangs from the needle.
        settle=(i, w): thread i is released at its target and lies down (w: 0 -> 1)."""
        if self.surface_z is not None:
            self.focus = np.array([x, y, self.surface_z])
        if carry is not None:
            self.pose_carry(self.carried_curve(carry, np.array([x, y, tip_z]) - self.brain_pos))
        elif settle is not None:
            i, w = settle
            hang = self.carried_curve(i, self.tail_pts[i][0])
            self.pose_carry((1 - w) * hang + w * self.tail_pts[i])
        else:
            self.pose_carry(None)
        self.d.qpos[self.qx] = x
        self.d.qpos[self.qy] = y
        self.d.qpos[self.qz] = tip_z - self.tip_z0
        mujoco.mj_forward(self.m, self.d)

    def show_tail(self, i, on):
        for g in self.tails[i]:
            self.m.geom_rgba[g][3] = 1.0 if on else 0.0

    def mark_placed(self, i):
        self.m.site_rgba[self.m.site(f"target_{i}").id] = PLACED_RGBA


def timeline(robot, targets, fps):
    """Yields (time, update_fn) for every frame."""
    m, d = robot.m, robot.d
    pts = {i: d.site(f"target_{i}").xpos.copy() for i in targets}
    start = np.array([0.0, 0.0, max(p[2] for p in pts.values()) + 0.020])
    robot.surface_z = float(np.mean([p[2] for p in pts.values()]))
    frames = []

    def add(duration, fn):
        n = max(1, int(round(duration * fps)))
        for f in range(n):
            frames.append((fn, (f + 1) / n))

    cur = start.copy()
    add(T_INTRO, lambda u, c=cur.copy(): robot.place(c[0], c[1], c[2]))
    for i in targets:
        t = pts[i]
        above = np.array([t[0], t[1], t[2] + TRAVEL_HEIGHT])
        pk = robot.pickup[i]
        pk_above = np.array([pk[0], pk[1], pk[2] + TRAVEL_HEIGHT])

        def leg(a, b):
            return float(np.clip(np.linalg.norm(b - a) / LEG_SPEED, T_LEG_MIN, T_LEG_MAX))

        # back to the implant, empty-handed, then down onto thread i's loop
        a = cur.copy()
        add(leg(a, pk_above), lambda u, a=a, b=pk_above: robot.place(*(a + (b - a) * ease(u))))
        add(T_PICK_DESCEND, lambda u, b=pk_above, p=pk: robot.place(p[0], p[1], b[2] + (p[2] - b[2]) * ease(u)))
        # the needle hooks the loop and lifts: the thread pays out from the implant
        add(T_HOOK, lambda u, p=pk, i=i: robot.place(p[0], p[1], p[2], carry=i))
        add(T_PICK_LIFT, lambda u, p=pk, b=pk_above, i=i: robot.place(p[0], p[1], p[2] + (b[2] - p[2]) * ease(u), carry=i))
        # carry it over the target
        add(leg(pk_above, above), lambda u, a=pk_above, b=above, i=i: robot.place(*(a + (b - a) * ease(u)), carry=i))
        add(T_DESCEND, lambda u, b=above, t=t, i=i: robot.place(t[0], t[1], b[2] + (t[2] - b[2]) * ease(u), carry=i))
        add(T_INSERT, lambda u, t=t, i=i: robot.place(t[0], t[1], t[2] - INSERT_DEPTH * ease(u), carry=i))
        add(T_DWELL, lambda u, t=t, i=i: robot.place(t[0], t[1], t[2] - INSERT_DEPTH, carry=i))

        # the needle pulls out; the thread end stays in the tissue and the slack lies down
        def retract(u, t=t, b=above, i=i):
            robot.place(t[0], t[1], (t[2] - INSERT_DEPTH) + (b[2] - t[2] + INSERT_DEPTH) * ease(u),
                        settle=(i, ease(u)))
            if u >= 1.0:
                robot.pose_carry(None)
                robot.show_tail(i, True)
                robot.mark_placed(i)
                mujoco.mj_forward(robot.m, robot.d)
        add(T_RETRACT, retract)
        cur = above
    end = start.copy()
    add(T_MOVE, lambda u, a=cur.copy(), b=end: robot.place(*(a + (b - a) * ease(u))))
    add(T_OUTRO, lambda u, b=end: robot.place(*b))
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "insertion_robot_pbr.xml"))
    ap.add_argument("--camera", default="video")
    ap.add_argument("--targets", default="1,2,3,4,5,6,7,8")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--ss", type=int, default=2, help="supersampling factor")
    ap.add_argument("--msaa", type=int, default=4)
    ap.add_argument("--no-dof", action="store_true", help="skip the lens blur (faster)")
    ap.add_argument("--exposure", type=float, default=None, help="stops; default: the value in the model")
    ap.add_argument("--preview", action="store_true", help="640x360, no supersampling, no blur")
    ap.add_argument("--out", default=None)
    ap.add_argument("--gfx", default="default", choices=["default", "vulkan", "opengl"])
    ap.add_argument("--software", action="store_true")
    a = ap.parse_args()
    if a.preview:
        a.width, a.height, a.ss, a.no_dof = 640, 360, 1, True
    out = a.out or os.path.join(HERE, "renders_pbr", f"insertion_{a.camera}{'_preview' if a.preview else ''}.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    m = mujoco.MjModel.from_xml_path(a.model)
    d = mujoco.MjData(m)
    robot = Robot(m, d)
    if not robot.tails:
        raise SystemExit("No thread tails in the model. Run: python add_threads.py, then python make_pbr.py --keep-maps")
    targets = [int(k) for k in a.targets.split(",") if k]
    frames = timeline(robot, targets, a.fps)

    try:
        ctx = make_context(a.gfx, a.software)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"Could not start Filament with --gfx {a.gfx}: {e}\nTry --gfx opengl, or --software.")
    shot = Shot(ctx, m, d)
    if a.exposure is not None:
        shot.set_exposure(a.exposure)
    if a.msaa > 1:
        shot.ms.scene.set_msaa(a.msaa)

    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, a.camera)
    if cid < 0:
        raise SystemExit(f"No camera named {a.camera}")
    W, H = a.width * a.ss, a.height * a.ss
    f_px = (H / 2) / np.tan(np.radians(m.cam_fovy[cid]) / 2)
    aperture = 0.0 if a.no_dof else APERTURE.get(a.camera, 0.0)

    writer = imageio.get_writer(out, fps=a.fps, codec="libx264", quality=None, macro_block_size=8,
                                ffmpeg_params=["-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    t0 = time.time()
    try:
        for n, (fn, u) in enumerate(frames):
            fn(u)
            shot.ms.update(d)
            img = shot.render(a.camera, W, H)
            if aperture > 0:
                fwd = -d.cam_xmat[cid].reshape(3, 3)[:, 2]
                fp = robot.focus if robot.focus is not None else d.site(FOCUS.get(a.camera, "needle_tip")).xpos
                focus = float(np.dot(fp - d.cam_xpos[cid], fwd))
                depth = shot.render_depth(a.camera, W, H)
                img = (np.clip(depth_of_field(img.astype(np.float32) / 255.0, depth, focus, f_px, aperture, a.ss), 0, 1) * 255 + 0.5).astype(np.uint8)
            if a.ss > 1:
                img = cv2.resize(img, (a.width, a.height), interpolation=cv2.INTER_AREA)
            writer.append_data(img)
            if n % 30 == 0 or n == len(frames) - 1:
                el = time.time() - t0
                eta = el / (n + 1) * (len(frames) - n - 1)
                print(f"frame {n + 1}/{len(frames)}  ({el:.0f} s elapsed, ~{eta:.0f} s left)", flush=True)
    finally:
        writer.close()
    print(f"{len(frames) / a.fps:.1f} s video -> {out}")


if __name__ == "__main__":
    main()
