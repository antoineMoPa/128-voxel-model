# Single-image 128³ RGBA reconstruction

[voxel.py](voxel.py) contains all Python source, including training, the Numba rasterizer, inference, monitoring and gallery export. Use the local .venv with Python 3.12, requirements.txt and a CUDA build of PyTorch that supports BF16.

## Try the model

Open [output/index.html](output/index.html) offline. Rotate the prediction and target together, or toggle RGBA to inspect shape alone. [output/geometry.html](output/geometry.html) preserves the earlier grayscale experiment. Each of the 12 examples uses one of the 128 held-out objects from a different view than validation. Checkpoint selection uses that validation set.

```bash
.venv/bin/python voxel.py test
.venv/bin/python voxel.py predict input.png result.npy
.venv/bin/python voxel.py gallery
```

Inference takes one RGB image. Use a centered object on transparent or black background. Images are padded to 128 × 128. The output is a uint8 NumPy array in **depth, row, column, RGBA** order with shape (128,128,128,4). Depth increases toward the camera, rows down, columns right. Empty cells are zero. Occupied cells carry straight RGB and a learned opacity from 0 to 255. The occupancy threshold comes from the checkpoint unless overridden with --threshold. Alpha represents surface opacity, not probability of occupancy. These are surface voxels, so expect empty interiors. The gallery shows the nearest surface and does not composite multiple layers of glass.

## Current run

The geometry-only experiment is archived in geometry/. The RGBA run started from geometry/run/best.pt at geometry step 76,600. The RGB input weights initially reproduce a luminance conversion, and a new material head predicts a per-depth correction to visible RGB and an alpha logit. Optimizer, sample counts, step and schedule were reset. The model has 61,592,976 parameters, about 246 MB at FP32.

```bash
tail -f train.log monitor.log prepare.log watch.log
systemctl --user status voxel128-monitor voxel128-watch
```

Only start one supervisor per workspace. To restart after interruption, use the following with the original Objaverse cache path.

```bash
.venv/bin/python -u voxel.py monitor /path/to/trellis-500k --hours 15.75 --batch 6
```

The supervisor recovers run/resume.pt automatically. The time budget includes validation and checkpointing. The service needs an awake host and a running user service manager. It does not start automatically after reboot. A separate watch command checks every 30 minutes for up to 18 hours. When a newer best checkpoint is available it refreshes the offline gallery using the CPU. It attempts a desktop notification and, if VOXEL_REVIEW_THREAD is configured, a read-only review only when new problems appear. Stop voxel128-watch if deliberately stopping training.

## Data and supervision

Preparation reuses the original ordered data/objects.jsonl subset and local UID.glb files. It expects filtered Objaverse annotation shards under annotations/*/000-*.json.gz in the raw cache. Missing originals are fetched only for selected IDs. The TRELLIS Sketchfab catalog and file digests are checked in memory. Only the prepared material arrays and metadata are written to data-rgba/. The original selection favors CC BY or CC0 meshes up to 2 MiB and 30,000 faces. Append the source ID to https://sketchfab.com/3d-models/ for attribution.

Preparation uses glTF base color textures, vertex colors, material factors and alpha where available. Texture resolution is capped at 256 pixels per side and shared across a per-object budget. Rendering uses orthographic lighting and a simple nearest surface depth buffer. It approximates glTF shading and transparency. The network learns RGB from unlit targets even though the input is shaded. The model has limited evidence for unseen surfaces, transparent materials, real photos and clutter.

Training prioritizes newly available objects. The first 128 objects remain held out. Full coverage of the 19,872 training objects is 397,440 distinct views. Weighted BCE and soft Dice supervise occupancy. A separate loss uses 4,096 sampled surface cells per example to supervise RGB and opacity.

The validation log reports mean exact surface IoU at the best of four thresholds, plus RGB and alpha mean absolute errors on sampled target surface cells in [0,1]. The best checkpoint maximizes IoU minus 0.25 times RGB error and 0.1 times alpha error. Lower color errors are better. The best, latest recoverable and final weights are run/best.pt, run/resume.pt and run/final.pt respectively. The last is written on reaching the time budget.

The supervisor checks for stalled or crashed processes every 30 seconds, with a five-minute inactivity limit and two retries. Persistent preparation failure permits partial coverage if training data is available. Nonfinite validation or three consecutive quality scores more than 0.055 below the best pause training. After four hours and full view coverage, less than 0.0005 best quality improvement over two hours also pauses the run.
