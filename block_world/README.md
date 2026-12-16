# Block world and WorldMem

David Wu's method starts from camera tracking and a hand-built voxel scene. [scene.py](scene.py) estimates an initial track from footage. A human builds the block layout and aligns the poses to it. [blockworld.py](blockworld.py) documents the block IDs, origin, textures, ground and calibrated pose inputs. It traces visibility, then writes the scene and reference frames consumed by [novel_rollout.py](novel_rollout.py).

Run from the project root with your own clip, field of view, scene and calibrated poses. The second command requires the manual modeling step.

```bash
python block_world/scene.py work/capture.mov work/scene --duration 40 --hfov 55
python block_world/blockworld.py work/scene --world work/world_hand.npz \
  --poses work/poses.npz --trust ground sky --workers 1
```

Use [novel_path.py](novel_path.py) to plan a path through the world or pass the same path as the diffusion experiment. The [project commands](../README.md) use a 102° horizontal field of view, a rendered starting image and 0.55 strength. To add a fixed foreground, pass the same `--hud` image to both rendering commands.

The renderer returns a frame directly when the view is close to a recorded camera or at least 97% of pixels are known. For other frames, WorldMem fills gaps while the known region stays constrained. The known surfaces depend on the manual geometry and on which parts of the scene are explicitly trusted.
