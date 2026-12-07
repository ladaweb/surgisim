# How to run the surgisim MuJoCo visual model (Windows)

All commands are for PowerShell, run from inside the `viz` folder.

## One-time setup

```
pip install -U mujoco numpy pillow opencv-python scipy "imageio[ffmpeg]"
python -c "import mujoco; print(mujoco.__version__)"
```

The version must be 4.1.0 or higher.

## Everyday commands

| what | command | output |
|---|---|---|
| Live 3D viewer (realistic) | `python view_pbr.py --msaa 8` | window |
| Still images, 4 cameras | `python render_filament.py` | `renders_pbr\*.png` |
| Quick video check | `python render_video.py --preview` | `renders_pbr\insertion_video_preview.mp4` |
| Full video, 1080p | `python render_video.py` | `renders_pbr\insertion_video.mp4` |
| Video of the whole robot | `python render_video.py --camera hero` | `renders_pbr\insertion_hero.mp4` |
| Old (classic) viewer | `python -m mujoco.viewer` then drag in `insertion_robot.xml` | window |

In the live viewer, press `]` / `[` to switch cameras and `Esc` for the free camera.
To move the robot by hand, use the Controls panel on the right: `x_servo`, `y_servo`, `depth_servo`.

## If something goes wrong

- **"Error opening file"**: you are in the wrong folder. `cd` into the folder that holds `insertion_robot_pbr.xml`.
- **"Target not found" and the viewer closes**: this is a MuJoCo 4.1.0 bug in the normal window mode. Use `python view_pbr.py`, which uses `opengl_headless` mode.
- **Viewer looks pixelated**: use `--msaa 8`, and set Windows display scale to 100% (Settings, System, Display).
- **Too dark or too bright**: change `filament.cg.exposure` at the bottom of `insertion_robot_pbr.xml` (+1 = twice as bright).
- **Render script will not start**: add `--gfx opengl`, or `--software` (slow, no GPU needed).

## Rebuilding after changes

Never edit `insertion_robot_pbr.xml` by hand. It is generated. The order is:

```
python gen_assets.py          # only if you change the brain, skull or drape (slow, ~1 min)
python add_threads.py         # implant and thread tails
python make_pbr.py            # builds insertion_robot_pbr.xml from insertion_robot.xml
```

Edit `insertion_robot.xml` for robot or scene changes, then run `python make_pbr.py --keep-maps`.

## What is real and what is not

- The scene, lighting and materials are rendered by MuJoCo's Filament renderer.
- The robot motion in `render_video.py` is scripted for now. The Rust simulator is meant to drive it.
- The threads are drawn, not physically simulated.
