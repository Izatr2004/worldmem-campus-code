# Walk Into a Photograph

**How well does a world model remember a place when you turn around and walk back?**

[Project and videos](https://izatr2004.github.io/worldmem-campus/) · [10-second retrace](https://izatr2004.github.io/worldmem-campus/#walk-10) · [25-second retrace](https://izatr2004.github.io/worldmem-campus/#walk-25)

Manu Thakur · Izat Rasyad · David Wu · Haichao Li

UC Berkeley · CS 180

The two methods receive the same camera poses and control vectors. Each walk ends at the original position and orientation. The videos compare how closely each method recovers its own opening view.

| Recording | Input frames | Stylized keyframes | Walk at 10 fps |
| --- | ---: | ---: | ---: |
| 40-second sweep | 1,213 | 18 | 100 frames |
| Five-minute walk | 9,016 | 41 | 250 frames |

## Read the implementation

* [Preprocessing](preprocessing/) registers stylized keyframes and propagates their appearance through the input video with image matching and optical flow.
* [Pose-guided diffusion](pose_memory/) predicts each unique camera view independently from the recorded bank. On the walk, WorldMem uses three recent frames and eight retrieved memories. The [prior](pose_memory/guidance.py) combines nearby forecasts and recorded views. On an exact return it can retrieve the first generated latent at that pose. [DDIM inversion](pose_memory/denoise.py) guides the last six of 20 sampling steps. This path uses no rendered scene.
* [Block world](block_world/) uses a manually built scene. The [renderer](block_world/blockworld.py) marks visible surfaces and [WorldMem](block_world/novel_rollout.py) fills gaps in views with insufficient coverage. Camera intrinsics and appearance differ between the two methods.

This source release contains the experiment code with portable input paths and a single-process runner. Supply your own footage, style references, camera tracks and, for the block method, scene files. The project page has the viewable comparisons. Model weights, recorded datasets, scene assets and run caches are separate.

## Setup

For a CPU check, install NumPy, PyTorch and Pillow and run `python check.py`. For inference, use a CUDA environment with matching PyTorch and torchvision builds. From this directory, prepare a fresh checkout of [WorldMem](https://github.com/xizaoqu/WorldMem/tree/c1cc91bdfb2dda52fe309280e5ed046b1faba448) and apply the inference patch used for these runs.

```bash
git clone https://github.com/xizaoqu/WorldMem.git ../WorldMem
export WORLDMEM="$(cd ../WorldMem && pwd)"
git -C "$WORLDMEM" checkout c1cc91bdfb2dda52fe309280e5ed046b1faba448
git -C "$WORLDMEM" apply --unidiff-zero "$PWD/upstream/inference.patch"
python -m pip install -r requirements.txt
export PYTHONPATH="$WORLDMEM${PYTHONPATH:+:$PYTHONPATH}"
export CONFIG="$WORLDMEM/configurations/huggingface.yaml"
export WEIGHTS="$HOME/worldmem-checkpoints"
```

Put the three [official checkpoint files](https://huggingface.co/zeqixiao/worldmem_checkpoints/tree/main) in `$WEIGHTS` under the names `diffusion_only.ckpt`, `vae_only.ckpt` and `pose_prediction_model_only.ckpt`. The patch removes training and validation dependencies for inference. The upstream code and patch context are covered by the [WorldMem license](upstream/WorldMem-LICENSE.md).

## Run the same path through both methods

Use a 10 Hz outbound track in `work/outbound.npy` with one row per frame, ordered as x, y, z, pitch and yaw in the scene coordinate system. Angles are in degrees. [retrace.py](retrace.py) follows the 25-second experiment's turn schedule. It reverses the outbound positions, flips the heading, then turns to the original view. Supply 111 outbound poses for 250 frames. The short demo used a separately timed turn.

```bash
python retrace.py work/outbound.npy work/path.npz
python pose_memory/run.py --manifest work/bank.json --path work/path.npz \
  --config "$CONFIG" --weights "$WEIGHTS" --output results/diffusion
python block_world/novel_rollout.py work/scene work/path.npz results/blocks \
  --config "$CONFIG" --weights "$WEIGHTS" --half --workers 1 \
  --hfov 102 --fill render --strength 0.55 --seed 42
```

The commands assume prepared inputs, a collision-free path and fresh output directories. See the folder guides for [the frame bank](pose_memory/README.md), [the block scene](block_world/README.md) and [input translation](preprocessing/README.md).
