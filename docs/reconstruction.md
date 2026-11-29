# Three-photo reconstruction

[Open in Colab](https://colab.research.google.com/github/chetan-cloud/perception-world/blob/main/notebooks/reconstruct_colab.ipynb)

This is the first geometry stage of the scene-construction project. It uses the same `perception-world` library as preparation, not standalone dummy rendering. Upload three photos of the same mostly static scene from nearby translated viewpoints, with substantial overlap. Use similarly oriented/sized photos from the same camera for this initial preparation path.

```python
from perception.capture import Scene
scene = Scene.prepare('photos', 'runs/prepared', preset='small', max_frames=3)
report = scene.reconstruct('runs/reconstruction')
```

The optional VGGT backend runs pretrained inference on CUDA. The default checkpoint, `facebook/VGGT-1B`, is noncommercial; the separately gated commercial checkpoint has different terms. Consult upstream code and checkpoint licenses. The library does not accept licenses, configure accounts, or provide weights. It imports the optional model only when reconstructing, and unloads it after inference. GPU fit, latency, and actual output quality have not yet been measured in this project.

Outputs:

- `scene.ply`: confidence-filtered RGB point cloud, not Gaussian splats.
- `geometry.npz`: sampled world points/colors/source-view IDs, depth, confidence, camera intrinsics, world-to-camera transforms, and image preprocessing bounds.
- `model-input-000.png`, etc.: actual square model-input images aligned with exported cameras and depth. Padded pixels are excluded from the point-cloud export.
- `reconstruction.json`: model ID, input-manifest hash, settings, coordinate conventions, runtime measurements, and limitations.
- The notebook also exports a self-contained interactive `viewer.html` and ZIP.

Model intrinsics refer to the processed 518×518 images. `image_bounds` records the original-image rectangle in those processed pixels plus the prepared image width/height. Camera extrinsics use OpenCV world-to-camera conventions: x right, y down, z forward. Coordinates are in uncalibrated model units, not guaranteed meters. A known dimension or independently measured camera motion is needed to calibrate scale.

This stage does not yet perform bundle adjustment, cross-view validation, mesh extraction, Gaussian-splat optimization, completion of hidden geometry, collision generation, or physical simulation. Point colors come from observed images. Confidence is an uncalibrated model output; filtering does not validate correctness. Do not interpret a plausible point cloud as an accurately measured environment.

Local tests validate projection math, alignment, filtering, input limits, provenance, and failure cleanup using explicit fixture predictions. They do not validate learned reconstruction quality or CUDA behavior. The actual three-photo model run is pending your inputs and a GPU runtime.
