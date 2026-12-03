# Five RGB photos to a navigable scene

## Product boundary

Up to five posed or unposed RGB photos are the only inference inputs.
Separate (1) observations and high-confidence reconstruction, (2) plausible
completion, and (3) unseen space. Never report hallucinated content as scan
accuracy. A splat is useful for viewing; separately export object-led meshes
only if contour, depth, and connectivity are credible. Keep object IDs
separate, and distinguish genuine holes or inside surfaces from missing data.

## Preferred implementation

1. Baseline a frozen pretrained camera/geometry estimator and a pretrained
   feed-forward splat model such as the variable-view
   [DepthSplat checkpoint](https://github.com/cvg/depthsplat/blob/main/MODEL_ZOO.md).
   Pose from the five real images, not withheld camera tracks. Reject
   insufficient overlap or return lower confidence instead of forcing fit.
2. Add a camera-conditioned completion model (see
   [Sparse-to-Complete](https://gapszju.github.io/S2C-3D/) and
   [MVSplat360](https://arxiv.org/abs/2411.04924)). Use rendered depth,
   appearance, visibility masks, camera transforms and the five originals
   as condition. Propose one shared 3D update across candidate views, rather
   than training a new cloud on independent hallucinated stills. Keep
   observed geometry immutable; mark generated layers and uncertainty.
3. Train the completion head before touching pretrained backbones. Use
   held-out novel-view rendering loss, depth/normal supervision where
   independent scans exist, consistency across camera poses, and free-space
   penalties to preserve apertures. Test the actual object meshes and
   render orbit, not just one sharp output.

## Data and compute

- Train from dense static captures with camera poses/intrinsics. Sample 1–5
  source views and use separate retained views as targets; balance overlap,
  lighting, dark surfaces, reflective surfaces and out-of-view regions.
  Prefer [DL3DV](https://dl3dv-10k.github.io/DL3DV-10K/) or
  [RealEstate10K](https://google.github.io/realestate10k/) for multi-view
  imagery. Use [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/) or
  sensor-depth scenes to independently score real geometry. Check licenses
  before commercial training or redistributing data. Split by complete
  room/location/capture, not by nearby frames.
- Start with 20–50 wholly unseen scenes for a pilot evaluation; not a
  performance guarantee. Report per scene, capture spread, reference
  depth on new pixels, appearance, silhouette spill, and how often
  unposed camera recovery fails. Keep noisy depth reference results separate
  from sensor/laser ground truth.
- Use one GPU for pretrained inference and only then attempt a small
  low-resolution adapter on a 24 GB class GPU or an available Colab Pro
  runtime. Checkpoint frequently; Colab hardware and run length are not
  guaranteed. Keep paid usage constrained to explicit approval.
- For comparison, the public [DepthSplat DL3DV training recipe](https://github.com/cvg/depthsplat/blob/main/scripts/dl3dv_depthsplat_train.sh)
  uses eight 80 GB GPUs and 100K training steps, initialized from a
  checkpoint. An illustrative 1–3 seconds per step comes to 220–670
  GPU-hours for that run, not a timing measurement. Training both a vision
  backbone and video generator from random initialization adds much more
  data, compute, and tuning. Do not budget such a run from the single-GPU
  inference result.
