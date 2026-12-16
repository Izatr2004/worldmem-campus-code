# Pose-guided diffusion

[run.py](run.py) loads one route and its observations. [walk.py](walk.py) caches a prediction per distinct pose and then executes the commands sequentially. The first prediction at a revisited pose is kept separately from the independent forecasts. [diffusion.py](diffusion.py) runs the WorldMem step. [worldmem_video_bank.py](worldmem_video_bank.py) handles encoding and memory selection.

The route is an NPZ containing float32 `poses` of shape (N, 5) and `actions` of shape (N, 25). The final camera must match the first. Intermediate poses are distinct after angles wrap and values round to four decimal places. A position alone does not identify a view.

## Input bank

Use `--manifest work/bank.json` with at least 11 translated 640 × 360 RGB frames. Paths are relative to the JSON file. Times increase in units of 0.1 s and can be fractional. A single example row looks like this.

```json
{"views":[{"input":"input-frames/0000.png","tick_10hz":0.0,"pose":[0,1.62,0,0,90]}]}
```

Alternatively pass `--bank work/bank.npz` with pre-encoded observations.

| Array | Shape for M observations |
| --- | --- |
| latent_frames | M × 1 × 16 × 18 × 32 |
| actions | M × 1 × 25 |
| poses | M × 1 × 5 |
| camera_to_world | M × 1 × 4 × 4 |
| frame_ticks | M × 1 |

Use float32 arrays. Ticks may also be integers. Both the bank and requested path must use the same coordinate system. Pass `--cameras` to replace the observed poses with aligned ones. The CSV needs a header and one row per observation in tick, x, y, z, pitch, yaw order. Timestamps must agree exactly.

Run the following from the project root to inspect an encoded bank without loading any model weights.

```bash
python pose_memory/run.py --bank work/bank.npz --path work/path.npz --audit
```

The sampler saves numbered PNGs, per-camera forecasts, and checkpoints with guidance weights, retrieval indices and inversion levels. To encode the resulting walk, run the following after generation.

```bash
ffmpeg -framerate 10 -i results/diffusion/%03d.png -c:v libx264 -pix_fmt yuv420p results/diffusion.mp4
```
