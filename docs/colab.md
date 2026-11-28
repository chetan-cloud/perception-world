# Colab execution and library API

[Open notebook](https://colab.research.google.com/github/chetan-cloud/perception-world/blob/main/notebooks/capture_colab.ipynb)

This is a Python library with a notebook as a thin execution layer. Model imports/downloads do not happen when you import capture tools. `gymnasium` is now an optional `sim` dependency; `capture` adds video decoding. The `dev` extra includes Gymnasium for environment tests.

```sh
pip install 'perception-world[capture] @ git+https://github.com/chetan-cloud/perception-world.git'
```

For a reproducible project version, replace `.git` in the install URL with `.git@<commit-sha>`. The notebook pins the external SAM 2 implementation. PyTorch must already be compatible with the selected Colab runtime; the notebook does not force-replace its CUDA stack.

## Public API

```python
from perception.capture import Scene

scene = Scene.prepare('clip.mp4', 'runs/scene', preset='small')
# Optional explicit overrides:
# Scene.prepare('clip.mp4', 'runs/short', preset='small', max_frames=8)

scene = Scene.open('runs/scene')
print(scene.manifest)
print(scene.preview_path)

result = scene.segment(
    'runs/tracks', backend='sam2',
    points=[[120, 80]], checkpoint='sam2.1_hiera_tiny.pt', label='cup',
)
```

`points` contains 1–4 positive `[x, y]` points, each defining a distinct object in frame zero. The label is supplied by the user. The point coordinates refer to the prepared image, not the original upload. One point is a minimal prompt; complex objects can need refinement, which this first wrapper does not yet expose. SAM 2 does not automatically discover unprompted objects in this workflow.

SAM 3 remains available through `scene.segment(output, backend='sam3', label='cup')` after its separate setup. It uses text prompts and requires more substantial dependencies; it is not the limited-compute default.

## Compute controls

| Control | Default | Effect |
|---|---|---|
| Model | SAM 2.1 Tiny | Smaller pretrained tracking baseline; not a reconstruction model |
| Frame count | At most 16 | Bounds stored frames and tracking length |
| Sampling | Up to 1 FPS before frame cap | Lowers work; can lose overlap and tracking continuity |
| Prepared image side | At most 768 pixels | Reduces input/output storage; tracker uses its own fixed internal resolution |
| Object prompts | Start with one, limit four | Limits per-object work |
| Tracking state/video | Offloaded to CPU | Saves GPU memory, uses host RAM and adds transfer overhead |
| Inference | No gradients; CUDA mixed precision | Avoids training memory; actual numerical behavior needs GPU validation |

`medium` allows 48 frames at up to 2 FPS and 1024 pixels. These are workload limits, not promises of GPU fit. The original `prepare(...)` function and CLI retain their existing defaults; use the Scene API's small preset for the bounded notebook path. A GPU is recommended for practical tracking; the SAM 2 adapter permits a slow CPU run, while the notebook deliberately checks for GPU before downloading weights.

A pretrained model runs inference on your scene. There is no need to fine-tune either SAM model for the first experiment. Camera/depth estimation, Gaussian splatting, and physics should be separate later stages, with one large model loaded at a time.

## Saving work

Preparation writes frames and `scene.json` before any ML work. Reopen with `Scene.open`. Tracking writes masks, crops, overlays, and `objects.json`; that report stores backend, supplied prompts, and the local checkpoint hash. Scores are null for SAM 2; they are not fabricated tracking confidences. Use a new output directory to rerun with different prompts or models.

The notebook downloads a ZIP of completed stages. Colab's runtime filesystem is temporary; save the ZIP locally or in your own persistent storage before disconnecting. Reusing completed exports avoids repeated inference. Mid-tracking checkpoint/resume is not implemented, so interrupted tracking restarts.

## Validation status

Local tests cover library imports, preparation limits, prompt validation, notebook code syntax, frame/mask export, and the existing simulation. Model-output fixtures validate export behavior, not inference quality. Neither SAM 2 nor SAM 3 has been executed on a Colab GPU in this project yet. The next real validation is running this notebook on your capture and recording peak GPU memory, latency, and mask quality.

References: [SAM 2 requirements and checkpoints](https://github.com/facebookresearch/sam2), [CPU offload implementation](https://github.com/facebookresearch/sam2/blob/main/sam2/sam2_video_predictor.py), [Colab availability and limits](https://research.google.com/colaboratory/faq.html).
