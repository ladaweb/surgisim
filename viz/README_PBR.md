# surgisim visual model: the realistic (PBR) version

Two versions of the same scene live in this folder:

| | classic | PBR (Filament) |
|---|---|---|
| model | `insertion_robot.xml` | `insertion_robot_pbr.xml` |
| renderer | `python -m mujoco.viewer` | `python -m mujoco.studio.viewer` |
| stills | `python render_hero.py` | `python render_filament.py` |
| look | Phong shading, baked shading | wet glossy cortex, real shadows, image-based room light, bloom, lens blur |

`insertion_robot_pbr.xml` is generated from the classic model by `make_pbr.py`. Never edit it by hand:
change the classic model (or `make_pbr.py`) and re-run `python make_pbr.py`.

## Try it (Windows, macOS or Linux)

1. A recent Python 3 (I tested 3.13), then:

   ```
   pip install -U mujoco numpy pillow opencv-python scipy
   python -c "import mujoco; print(mujoco.__version__)"      # must say 4.1.0 or higher
   ```

2. Unzip, open a terminal in the `viz` folder.

3. Interactive viewer (this is the one to screen-record for LinkedIn):

   ```
   python -m mujoco.studio.viewer --model=insertion_robot_pbr.xml
   ```

   - Black window, crash, or no window: try `--gfx opengl`, then `--gfx vulkan`.
   - Still nothing: `--gfx web` opens the same viewer in your browser.
   - Pick the `hero`, `closeup`, `overview` or `head_cam` camera in the viewer.
   - The actuator controls (`x_servo`, `y_servo`, `depth_servo`) move the robot head.

4. Polished still images (1920x1080, 2x supersampled, lens blur, auto exposure):

   ```
   python render_filament.py                  # all four cameras -> renders_pbr/
   python render_filament.py closeup          # one camera
   python render_filament.py hero --target 6  # needle over target 6
   ```

   If it will not start, add `--gfx opengl` (or `--gfx vulkan`). With no GPU at all, add `--software`
   (slow). `renders_pbr/` already holds the four images I made, so you can compare.

5. Video of the robot inserting all 8 threads (1080p MP4):

   ```
   pip install "imageio[ffmpeg]"
   python render_video.py --preview          # quick low-res check first (~1 min)
   python render_video.py                    # full quality -> renders_pbr/insertion_video.mp4
   python render_video.py --camera hero      # whole robot instead of the close view
   ```

   The motion in the video is scripted (move, descend, insert, retract); the threads are drawn,
   not physically simulated.

6. Live viewer with antialiasing (works around a MuJoCo 4.1.0 viewer crash):

   ```
   python view_pbr.py --msaa 8
   ```

   Press `]` / `[` to cycle cameras, `Esc` for the free camera.

## Making it brighter, darker, softer

Everything is a number in the `<custom>` block at the bottom of `insertion_robot_pbr.xml`:

| setting | what it does |
|---|---|
| `filament.cg.exposure` | overall brightness in stops (+1 = twice as bright). First thing to change if it looks too dark or too bright on your GPU. |
| `filament.shadows.type` | `pcf` (crisp, default) or `pcss` (soft penumbras; see below) |
| `filament.ao.enabled` | screen-space ambient occlusion, off by default (see below) |
| `filament.bloom.strength` | glow around bright spots (0 to 1) |
| `filament.cg.contrast` | contrast (1 = neutral) |

Light intensities (in candela) are the `intensity` attributes on the `<light>` elements; the room ambient
is the `room` image light. Or regenerate with flags: `python make_pbr.py --exposure 2 --env 4000 --no-normal-maps`.

## What was and was not verified

Verified (I rendered it, in a Linux sandbox with a software Vulkan driver, MuJoCo 4.1.0):
the model compiles, all four cameras render, the lamp lights the window, shadows work, the normal-map
relief reads as bumps (tested with a synthetic dome under a raking light), the depth pass used for lens blur is exact.

Not verified: a real GPU, and Windows. Expect small differences in brightness, antialiasing and bloom.

Two choices were made because of artifacts I saw, and you can flip them to compare on your GPU:

- Soft shadows (`pcss`) put blotchy noise on the bone wall in my software renderer. Default is `pcf`.
- Screen-space AO speckled the large flat table. Default is off; the cortex has its occlusion baked in instead.

If the surface relief on the cortex or drape looks like pits instead of bumps on your build, run
`python make_pbr.py --flip-normals` once.

## Files

```
insertion_robot.xml        classic model (unchanged)
insertion_robot_pbr.xml    generated PBR model
make_pbr.py                builds the PBR model and its maps from the classic one
render_filament.py         stills with the PBR renderer
render_hero.py             stills with the classic renderer (also used for the needle pose and lens blur)
gen_assets.py              procedural cortex, skull window, scalp, drape, vessels
add_threads.py             implant and thread tails (run after gen_assets.py)
render_video.py            MP4 of the thread insertion
view_pbr.py                live viewer with antialiasing
assets/                    meshes and textures; assets/pbr/ has the normal and ORM maps
renders/, renders_pbr/     classic and PBR stills
```
