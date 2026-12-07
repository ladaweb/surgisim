"""Open the PBR model in MuJoCo Studio with antialiasing turned on.

MuJoCo 4.1.0's Studio viewer never enables MSAA, so edges look jagged, and its normal window
mode crashes ("Target not found"). This launcher works around both:

    python view_pbr.py                 # 4x MSAA, opengl_headless mode
    python view_pbr.py --msaa 8        # smoother edges, slower
    python view_pbr.py --msaa 0        # turn it off (to compare)
    python view_pbr.py --gfx opengl    # try the normal window mode (crashes on 4.1.0)
"""
import argparse
import os
import runpy
import sys

from mujoco.studio import native_viewer

HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.join(HERE, "insertion_robot_pbr.xml"))
ap.add_argument("--msaa", type=int, default=4, help="antialiasing samples: 0, 2, 4 or 8")
ap.add_argument("--gfx", default="opengl_headless")
a, rest = ap.parse_known_args()

_orig_sync_renderer = native_viewer.NativeViewer._sync_renderer


def _sync_renderer_with_msaa(self, model):
    new_model = id(model) != self._renderer_model_id
    _orig_sync_renderer(self, model)
    if new_model and a.msaa > 1:
        self._renderer.scene("scn").set_msaa(a.msaa)


native_viewer.NativeViewer._sync_renderer = _sync_renderer_with_msaa

sys.argv = ["mujoco.studio.viewer", f"--model={a.model}", f"--gfx={a.gfx}"] + rest
runpy.run_module("mujoco.studio.viewer", run_name="__main__", alter_sys=True)
