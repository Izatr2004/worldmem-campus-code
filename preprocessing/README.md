# From phone footage to translated frames

These scripts assume the HLG/BT.2020 input used in the study and require FFmpeg and FFprobe on PATH. Both workflows export selected photos for an external stylization step. The project used ImageGen. Preserve the layout, viewpoint and tile order when supplying your own stylized images. No image service credentials are needed by this code.

## Turning in place

Use a 360° camera sweep around a common optical center. Run from the project root.

```bash
python preprocessing/turn_video_geometry.py work/track --movie work/sweep.mov
python preprocessing/turn_video_style.py work/track work prepare
```

Stylize the seed, the first photo and the four photo sheets. Save them in `work/style/` as `seed-environment.png`, `first-environment.png` and `styled-sheet-1.png` through `styled-sheet-4.png`. An optional 640 × 360 RGBA foreground can be named `gameplay-overlay.png`.

```bash
python preprocessing/turn_video_style.py work/track work render
```

This writes `work/input-frames/` and `work/bank.json`. The camera track uses a local origin. Align the observations to your walk before inference.

## Moving camera

The long-capture scripts target a roughly five-minute 30 fps recording with time base 1/600 and a starting timestamp of zero. Set `WALK_MOVIE` to the source and `WALK_WORK` to a fresh directory. Run `python preprocessing/prepare.py` to select 41 reference photos. Supply `style/seed-environment.png` and ten ordered 2 × 2 sheets named `style/styled-01.png` through `style/styled-10.png` inside that directory.

```bash
python preprocessing/convert_views.py
python preprocessing/full_video.py
```

The first command registers references to sampled frames. The second interpolates using forward and backward image correspondences and writes `translated.mp4`. For lossless frames, `native_intervals()` returns the timestamps, bounds and interval renderer used before video compression. The moving-camera workflow requires a separately calibrated pose track. Use one pose and timestamp per frame to prepare the [observation manifest](../pose_memory/README.md).
