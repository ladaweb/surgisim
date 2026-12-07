"""Add the implant and the thread tails to insertion_robot.xml.

Each inserted thread is drawn as a chain of thin capsules ("tail_<i>_<k>") that starts at its target,
lies on the cortex (bridging the sulci instead of dipping into them) and climbs over the window edge
to a small implant on the bone. The tails start hidden (alpha 0); render_video.py reveals them.

Run after gen_assets.py (it replaces only the THREADS block, so it is safe to re-run):
    python add_threads.py
    python make_pbr.py --keep-maps        # then rebuild the PBR model
"""
import os

import mujoco
import numpy as np
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
XML = os.path.join(HERE, "insertion_robot.xml")

N_TARGETS = 8
IMPLANT_ANGLE = np.radians(139)   # far side of the window as seen from the hero camera
IMPLANT_R = 0.0270                # distance of the implant centre from the window centre, m
IMPLANT_RADIUS = 0.0042
IMPLANT_HALF = 0.0014
THREAD_RADIUS = 0.00013
CLEARANCE = 0.00022               # how far the thread floats above whatever is under it
SEGMENTS = 46
BEGIN = "      <!-- THREADS:BEGIN (by add_threads.py; do not edit by hand) -->"
END = "      <!-- THREADS:END -->"


def strip_block(xml):
    if BEGIN in xml:
        a = xml.index(BEGIN)
        b = xml.index(END) + len(END) + 1
        xml = xml[:a] + xml[b:]
    return xml


def surface_heights(m, d, pts, brain_bid):
    """Top surface z (world) under each xy point, ignoring the robot, the needle and old threads."""
    group = m.geom_group.copy()
    for g in range(m.ngeom):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        body = m.geom_bodyid[g]
        if (body not in (0, brain_bid)) or name.startswith("thread_") or name.startswith("tail_"):
            m.geom_group[g] = 5
    mask = np.array([1, 1, 1, 1, 1, 0], np.uint8)
    gid = np.zeros(1, np.int32)
    z = []
    for x, y in pts:
        dist = mujoco.mj_ray(m, d, np.array([x, y, 0.3]), np.array([0, 0, -1.0]), mask, 1, -1, gid)
        z.append(0.3 - dist if dist >= 0 else np.nan)
    m.geom_group[:] = group
    return np.array(z)


def main():
    xml = strip_block(open(XML).read())
    m = mujoco.MjModel.from_xml_string(xml.replace('meshdir="assets"', f'meshdir="{HERE}/assets"').replace('texturedir="assets"', f'texturedir="{HERE}/assets"'))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    brain_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "brain")
    brain_z = float(m.body_pos[brain_bid][2])

    c = np.array([np.cos(IMPLANT_ANGLE), np.sin(IMPLANT_ANGLE)])
    implant_xy = IMPLANT_R * c
    ring = [implant_xy + IMPLANT_RADIUS * np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, 24)]
    seat = np.nanmax(surface_heights(m, d, ring + [implant_xy], brain_bid))
    implant_z = seat + IMPLANT_HALF

    lines = [BEGIN,
             f'      <geom name="implant" type="cylinder" pos="{implant_xy[0]:.5f} {implant_xy[1]:.5f} {implant_z - brain_z:.5f}" '
             f'size="{IMPLANT_RADIUS} {IMPLANT_HALF}" material="implant"/>',
             f'      <geom name="implant_cap" type="cylinder" pos="{implant_xy[0]:.5f} {implant_xy[1]:.5f} {implant_z + IMPLANT_HALF - brain_z:.5f}" '
             f'size="{IMPLANT_RADIUS * 0.72:.5f} 0.00015" material="implant_cap"/>']

    perp = np.array([-c[1], c[0]])
    # entry points along the implant edge are assigned in the order the threads arrive from,
    # so neighbouring threads never cross
    tgt = {i: d.site(f"target_{i}").xpos.copy() for i in range(1, N_TARGETS + 1)}
    order = sorted(tgt, key=lambda i: float(np.dot(tgt[i][:2] - implant_xy, perp)))
    slot = {i: k for k, i in enumerate(order)}
    for i in range(1, N_TARGETS + 1):
        t = tgt[i]
        side = (slot[i] - (N_TARGETS - 1) / 2) / N_TARGETS
        end_xy = implant_xy - c * IMPLANT_RADIUS * 0.55 + perp * side * IMPLANT_RADIUS * 1.3
        s = np.linspace(0, 1, 400)
        # gentle S-curve in plan view so the threads do not look ruler-straight
        bend = 0.0012 * np.sin(np.pi * s) * np.sign(side if side else 1) * (0.6 + 0.4 * ((i * 37) % 5) / 4)
        dirv = end_xy - t[:2]
        nrm = np.array([-dirv[1], dirv[0]]) / np.linalg.norm(dirv)
        xy = t[:2][None] + s[:, None] * dirv[None] + bend[:, None] * nrm[None]
        z = surface_heights(m, d, xy, brain_bid)
        z = np.where(np.isnan(z), np.nanmax(z), z)
        # drape: upper envelope (bridges sulci and the window wall), then smooth
        z = ndi.maximum_filter1d(z, 25)
        z = ndi.gaussian_filter1d(z, 7, mode="nearest") + CLEARANCE
        z[0] = t[2] - 0.0001                                    # starts in the tissue at the target
        z[-1] = implant_z + IMPLANT_HALF * 0.4                  # ends in the implant's side
        z[:12] = np.linspace(z[0], z[12], 12)
        idx = np.linspace(0, len(s) - 1, SEGMENTS + 1).round().astype(int)
        P = np.column_stack([xy[idx], z[idx] - brain_z])
        for k in range(SEGMENTS):
            a, b = P[k], P[k + 1]
            lines.append(f'      <geom name="tail_{i}_{k}" class="tail" fromto="{a[0]:.5f} {a[1]:.5f} {a[2]:.5f}  {b[0]:.5f} {b[1]:.5f} {b[2]:.5f}" rgba="0.62 0.86 0.96 0"/>')
    lines.append("      <!-- the thread currently carried by the needle; render_video.py poses these every frame -->")
    for k in range(SEGMENTS):
        lines.append(f'      <geom name="carry_{k}" class="tail" fromto="0 0 0.01  0 0 0.0101" rgba="0.62 0.86 0.96 0"/>')
    lines.append(END)

    at = xml.index("      <!-- GENERATED:END -->")
    at = xml.index("\n", at) + 1
    xml = xml[:at] + "\n".join(lines) + "\n" + xml[at:]

    # materials and the default class (added once)
    if 'name="implant"' not in xml.split("<worldbody>")[0]:
        xml = xml.replace('    <material name="lamp"',
                          '    <material name="implant" rgba="0.80 0.82 0.85 1" specular="0.5" shininess="0.7"/>\n'
                          '    <material name="implant_cap" rgba="0.20 0.22 0.25 1" specular="0.7" shininess="0.8"/>\n'
                          '    <material name="lamp"', 1)
    if '<default class="tail">' not in xml:
        xml = xml.replace('    <default class="target">',
                          f'    <default class="tail">\n      <geom type="capsule" size="{THREAD_RADIUS}" material="thread" mass="0" castshadow="false"/>\n    </default>\n'
                          '    <default class="target">', 1)
    import re
    xml = re.sub(r'    <camera name="video"[^\n]*\n', '', xml)
    xml = re.sub(r'    <body name="video_target"[^\n]*\n', '', xml)
    xml = xml.replace('    <camera name="hero"',
                      '    <body name="video_target" pos="-0.003 0.004 0.0745"/>\n'
                      '    <camera name="video" mode="targetbody" target="video_target" pos="0.052 -0.050 0.106" fovy="26"/>\n'
                      '    <camera name="hero"', 1)
    open(XML, "w").write(xml)
    mujoco.MjModel.from_xml_path(XML)
    print(f"implant at r={IMPLANT_R * 1e3:.1f} mm, {N_TARGETS} tails x {SEGMENTS} segments -> {XML}")


if __name__ == "__main__":
    main()
