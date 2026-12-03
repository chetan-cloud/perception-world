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

## Colab NumPy compatibility repair

The upstream VGGT package declares `numpy<2`. Installing it directly into current Colab downgrades NumPy, conflicts with preinstalled packages, and can trigger a slow source build. The notebook now uses NumPy 2.1.3 binary wheels, installs the minimal inference dependencies explicitly, and loads the pinned official VGGT source from `/content/perception_backends/vggt` without installing its distribution metadata. It preserves Colab's existing PyTorch/CUDA stack.

After setup, restart the Python session once; prepared photos remain on the runtime filesystem. The reconstruction cell restores the source import path after restart. Cell 2b checks imports, the NumPy/PyTorch array bridge, the real three-photo preprocessing tensor shape, and NumPy-specific `pip check` conflicts before loading weights.

Verified in the user's Colab T4 session: NumPy 2.1.3, PyTorch 2.14.1+cu130, OpenCV 4.11.0; preprocessing produced `(3, 3, 518, 518)`, with no remaining NumPy dependency conflicts. An unrelated pre-existing missing `jedi` dependency was reported by IPython. These checks do not establish compatibility of every VGGT demo or validate full model inference.

## CPU cleanup without rerunning VGGT

```sh
pip install -e '.[refinement]'
perception-refine runs/room-reconstruction --output runs/room-refined
```

The filter rejects isolated points using the distance to the sixth neighbor relative to
the cloud's median spacing and robust dispersion. It keeps the raw export untouched,
writes a separate PLY and NumPy archive with original point indices, and records the
source hash, cutoffs, and counts in `refinement.json`. If the proposed removal exceeds
10% of the cloud, it leaves every point in place. The threshold is in unscaled scene
units. Compare both clouds from the same views, especially along thin structures.
This does not fill holes, move surviving points, reject dense floating clusters, or
validate geometry on unseen views.

## Cross-view diagnostics and independent validation

```sh
python -m perception.reconstruction.cross_view runs/raw/geometry.npz --output runs/cross-view
python -m perception.reconstruction.benchmark runs/raw/geometry.npz runs/clean/refined.npz measured.npz
```

Cross-view checks are diagnostic. They exclude the source camera, reject low-confidence or
missing neighborhoods, and distinguish points behind predicted surfaces from
free-space contradictions. Flags require two contrary views and no supporting view.
VGGT predicts those depth maps jointly; agreement between them is not external validation.

The independent benchmark fits one metric similarity transform on registered depth from
the input views only, then evaluates both clouds without realigning either on the
held-out camera. Report coverage and shared-pixel error together; deleting difficult
pixels can improve an unpaired error without improving the scene.

### Camera-selection replay

Install the optional data reader dependencies (`pip install mcap-protobuf-support scipy`).
For the RGB-D smoke preparation, also provide FFmpeg and ffprobe. The Voxel51 TUM RGB-D
MCAP conversion is at https://huggingface.co/datasets/Voxel51/TUM-RGBD, based on the TUM
benchmark (https://cvg.cit.tum.de/data/datasets/rgbd-dataset).

```sh
PYTHONPATH=. python scripts/prepare_tum_smoke.py near.mcap /tmp/perception-smoke
PYTHONPATH=. python scripts/office_view_replay.py office.mcap --output office-results.json
```

The office replay gives gap-guided selection, a fixed sweep, and each random trial the
same three added frames. The selector sees candidate poses but not their images or depths
until it picks a view. It prioritizes empty tiles adjacent to projected geometry and
penalizes low overlap and long travel. Evaluation uses four separate held-out measured
depth frames. This is a measured-depth fusion replay using known poses, not a test
of VGGT performance or a claim about live capture.

Two untouched office windows can be replayed with `--start-offset 22` and
`--start-offset 50`. The replay now includes a soft near-duplicate penalty based on
camera translation and viewing angle. The initial scales (0.25 m and 15 degrees)
did not change the selected views on either window. Gap guidance covered more than
the sweep in the first window (8.06% vs 6.85%) and less in the second (24.22% vs
25.08%); shared-pixel depth error was never lower than the fixed sweep's. Keep the
sweep as default while testing on the actual RGB reconstruction pipeline.

For RGB-only reconstruction comparisons, `prepare_tum_smoke.py --timestamps`
accepts explicit recorded times: all input photos first, then the held-out view.
It validates image/depth pairing and writes the held-out RGB outside the input
photo directory. The measured input depths are used only for alignment.

Run the paired four-photo test on a folder prepared with `gap/` and `sweep/`
subdirectories, or score already generated exports without a GPU:

```sh
PYTHONPATH=. python scripts/office_photo_compare.py office-photo-sample --evaluate-only
```

In the first paired RGB-only run, gap selection covered 17.07% of measured
pixels versus 13.89% for the sweep. Accurate coverage within 5 cm was 15.40%
versus 12.35%. On the 8,851 pixels both methods projected, however, the sweep had
lower mean depth error (2.19 cm vs 3.55 cm). These are complementary metrics,
and the common set contains only 3.3% of the measured image. One window and held-out
camera do not establish a winner. Next, freeze the protocol and repeat on several
untouched views and a second sequence before choosing a policy.

The paired runner also accepts four (or more) evaluation poses packed by
`prepare_tum_smoke.py --holdout-count`. On a second scene (TUM large cabinet, four
held-out views), accurate coverage within 5 cm was 4.52% gap vs 4.58% sweep despite
more projected pixels for gap. Paired mean error was 86.65 cm vs 83.67 cm. Even
measured-depth fusion gave large between-camera residuals, but the identity
projection recovered measured depths to numerical precision. Do not tune the
selector to this run before auditing the inter-view geometry and visibility.

```sh
PYTHONPATH=. python scripts/tum_pose_diagnostic.py cabinet.mcap
```

### Audit source data and visibility before scoring wide viewpoints

```sh
PYTHONPATH=. python scripts/tum_mirror_check.py cabinet.mcap cabinet-groundtruth.txt --archive cabinet.tgz
PYTHONPATH=. python scripts/tum_pose_diagnostic.py cabinet.mcap
```

Use the original TUM files for the mirror comparison. The diagnostic separates 3x3
smooth depth neighborhoods from depth edges and invalid-neighbor borders, and
reports projected coverage and signed disagreements. Depth behind the measured
surface can be an occlusion case; it is not automatically an error in 3D space.
Report behind/front counts alongside unmasked metrics rather than dropping those
pixels from reported accuracy. Run the same method on the textured control
sequence to distinguish a scene-specific failure from a global convention bug.

The first 40 sampled cabinet depth PNGs and camera poses matched the original
TUM archive and trajectory exactly. On a 3.6 cm cabinet camera move, all-pixel
MAE was 11.66 cm, versus 5.83 cm after restricting both frames to smooth
regions. The textured control had 0.71 cm overall MAE at 53.4 cm motion. These
controls argue against a simple global pose convention or mirror corruption
and motivate reporting near/far views and visibility categories separately.

### Held-out visibility reference

The paired photo evaluator preserves its original all-pixel scores. It also
projects the same three measured RGB-D seed depths into each test camera to
describe what the seeds already cover. Nearest seed camera translation
predefines near (≤0.30 m) and far (>0.30 m) views. At each valid test pixel the
seed projection either agrees within 5 cm, lands in front, lands behind, or is
missing. The last three cases can reflect visibility, sampling, or pose/depth
error; none is silently excluded from scoring. Signed counts, interior/edge
summaries, and each model's scores by reference class appear under
`visibility`.

The control can run without VGGT or a GPU:

```sh
python -m perception.reconstruction.visibility gap/measured.npz sweep/measured.npz
```

On the saved TUM frames, the shared measured seeds agreed within 5 cm on 96.1%
of valid pixels for the textured near view and 60.1% for the office far view.
The cabinet near view had 62.1% agreement; its three far views had 33.9%, 14.2%,
and 11.5%. Adding one measured view (separately for each arm) produced 79.6%
gap vs 64.4% sweep in the office, and 30.7% gap vs 33.0% sweep in the cabinet.
These sensor-only checks are not estimates of RGB model accuracy. They
suggest testing view selection on more scenes before changing the default.

### Equal-budget measured replay across four TUM sequences

The replay now counts the fraction of all valid held-out pixels with a
projected surface within 5 cm. Missing projections count against this score.
Near/far use the same 30 cm rule and shared seeds as the photo evaluator.
The seed-only, gap, diversity, fixed sweep and 16 seeded random methods are
reported separately. These are sparse measured-depth point renders (stride 3)
with recorded poses, so the absolute percentages are not comparable to the
dense seed control above or a photo-only model score.

Use `python -m scripts.office_view_replay INPUT.mcap --start-offset START
--output result.json`. On the Freiburg3 archive mirror, use
`fr3_large_cabinet` and `fr3_structure_texture_near` at starts 0 and 17
seconds; use `fr3_cabinet` and `fr3_structure_texture_far` at start 0.

| Sequence / start | Gap near | Sweep near | Gap far | Sweep far | Gap all | Sweep all | Random all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Large cabinet / 0 | 21.56% | 17.24% | 9.07% | 9.74% | 11.98% | 11.49% | 12.06% |
| Large cabinet / 17 | 19.75% | 18.24% | 13.47% | 16.33% | 14.91% | 16.77% | 16.83% |
| Cabinet / 0 | 10.47% | 10.12% | 10.52% | 8.63% | 10.51% | 9.01% | 9.77% |
| Textured far / 0 | 28.83% | 27.25% | 22.08% | 22.70% | 23.77% | 23.85% | 24.85% |
| Textured near / 0 | 14.74% | 12.55% | 11.67% | 11.12% | 12.44% | 11.48% | 12.25% |
| Textured near / 17 | 10.94% | 8.80% | 8.78% | 8.97% | 9.29% | 8.93% | 9.48% |

Gap selection beat the sweep on the near bin in all six windows, but on the
far bin in only two. Two sequences contribute two windows, so these are not
six independent scenes. Diversity changed the chosen views in one window.
Keep the fixed sweep as the general default. A paired RGB-only test on
independent near holdouts is the next check before selecting a local mode.

### Photo-only test of the nearby effect

Two fresh Freiburg3 recordings used the same three RGB seed photos in both
arms, with a single additional image picked by gap scoring or the midpoint of
the fixed sweep. Seed targets were 1, 3, and 5 seconds from the first depth
frame. The additional target was 11 seconds in cabinet and 6 seconds in
textured far for gap, or 8 seconds in both for the sweep. All four held-outs
(5.5, 8.5, 11.5, and 13.5 seconds) were kept out of reconstruction and
alignment. Each scene has one near and three far held-outs. Frozen VGGT-1B on
the existing Colab T4 reconstructed four RGB photos per arm; measured depth
and pose were used only for shared-seed alignment and scoring.

| Sequence | Gap near | Sweep near | Gap far | Sweep far | Gap all | Sweep all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cabinet | 10.90% | 11.35% | 9.82% | 8.95% | 10.09% | 9.55% |
| Textured far | 24.54% | 23.99% | 15.70% | 15.99% | 17.93% | 18.00% |

Percentages include all valid measured pixels, so missing projections lower
the score. The nearby winner flipped across scenes and the differences were
about half a percentage point. This is not sufficient to change the default
or justify training a new model. Next isolate the model's contribution with a
matched three-seed-only ablation and per-view alignment/geometry diagnostics
before trying another pretrained reconstructor.

### Marginal value of a fourth photo

`python -m scripts.three_seed_ablation SCENE --evaluate-only` reproduces the
scores from the three saved geometries (actual three-photo baseline, gap,
sweep). Run without that flag to build only the baseline; the four-photo arms
are reused. Metrics use the same held-out measured pixels and 5 cm tolerance
as the paired test. Gains count newly correct pixels; losses count pixels
that were correct in the three-photo baseline but no longer meet that
criterion. Neither metric is used at inference.

| Sequence | Arm | Three-photo coverage | Four-photo coverage | Newly correct | No longer correct |
| --- | --- | ---: | ---: | ---: | ---: |
| Cabinet | Gap | 8.88% | 10.09% | 81,207 | 68,342 |
| Cabinet | Sweep | 8.88% | 9.55% | 74,631 | 67,491 |
| Textured far | Gap | 15.63% | 17.93% | 113,454 | 89,285 |
| Textured far | Sweep | 15.63% | 18.00% | 116,946 | 91,945 |

The fourth photo improved net accurate coverage in both scenes but changed
many formerly accurate pixels. It does not just fill holes: the reconstructor
re-estimates the whole scene, and the three-seed alignment can shift between
arms. Preserve the raw baseline. Next, try an input-only, shared-seed
registration followed by conservative incremental fusion, and evaluate how
much previous accuracy it retains versus full reconstruction. Keep fixed
sweep as the default and the pretrained model frozen.

### Incremental fourth-view replay

`python -m scripts.incremental_replay SCENE` reuses saved geometry on CPU.
It fits a similarity from jointly confident shared RGB-derived seed
predictions, then keeps the seed cloud intact and considers only points
attributed to the fourth photo. A 5×5 neighborhood in the fourth view must
be uncovered, and a candidate is rejected if it would render over a known
surface from a seed camera beyond the 3% depth margin. Measured inputs
calibrate evaluation coordinates only; held-out data scores the result.

| Scene | Fourth view | New points kept | Newly accurate pixels | Previously accurate pixels lost | Incremental coverage | Full rerun coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Cabinet | Gap | 5,426 | 6,477 | 0 | 9.49% | 10.09% |
| Cabinet | Sweep | 3,014 | 1,792 | 0 | 9.05% | 9.55% |
| Textured far | Gap | 1,782 | 4,132 | 0 | 16.02% | 17.93% |
| Textured far | Sweep | 3,519 | 6,729 | 0 | 16.27% | 18.00% |

The baseline was 8.88% (cabinet) and 15.63% (textured far).
All four merges improved held-out coverage at 5 cm, without losing any
previously accurate pixels in these eight held-out camera views. This is
not a guarantee for new views or sequential updates; the full rerun still
has higher total coverage. Incremental uses the baseline plus up to 5,426
points, while full reruns are capped at 100,000. A matched point budget and
a second incremental update should be tested before changing the pipeline.

### Equal-point-budget replay

Run `python -m scripts.incremental_replay SCENE --matched`. Both outputs
were fixed at 100,000 points. Within each scene, reserve the smaller number
of accepted additions across arms, capped at 5,000, and select the same
remaining source points for both incremental arms. Three fixed random
draws (11, 29, 47) measure sensitivity to which points are kept. No measured
test data participates in sampling. The native-budget results are also saved
and matched the prior replay exactly.

| Scene / arm | Reserved | Incremental 5 cm accuracy | Full rebuild | Incremental losses vs original |
| --- | ---: | ---: | ---: | ---: |
| Cabinet / gap | 3,014 | 9.00% | 10.09% | 2,431 |
| Cabinet / sweep | 3,014 | 8.82% | 9.55% | 2,431 |
| Textured far / gap | 1,782 | 15.81% | 17.93% | 2,314 |
| Textured far / sweep | 1,782 | 15.74% | 18.00% | 2,314 |

Means over three draws; near/far and both baseline comparisons are in
Colab's matched-budget output. Adding points lost zero accurate pixels
relative to the reduced shared subset, but trimming the original cloud
cost about 2,300 to 2,400 previously accurate pixels per arm. The full
rebuild still led on overall, near and far accuracy; it replaced far more
originally accurate pixels in the process. Do not default to random
eviction for incremental updates. Keep identity preservation and fidelity
as separate metrics. Test spatial redundancy-aware compaction before
recommending a fixed-budget update loop.

### Geometry-aware point eviction

Run `python -m scripts.incremental_replay SCENE --redundant --projected`.
Nearest-neighbor eviction removes the closest pairs first and protects each
removed point's retained witness. The projection-aware variant first avoids
emptying any occupied pixel-depth layer (roughly 1% depth bins) in the
three predicted seed cameras, then falls back to distance-ranked eviction
if necessary to meet the cap. Both keep exactly the same number of seed
points and use exactly the same new points as the random control. All
selection is independent of held-out depth and camera poses.

| Scene / arm | Random: accuracy / lost | Neighbor: accuracy / lost | Projection: accuracy / lost | Rebuild accuracy |
| --- | ---: | ---: | ---: | ---: |
| Cabinet / gap | 9.00% / 2,431 | 8.96% / 2,854 | 8.96% / 2,852 | 10.09% |
| Cabinet / sweep | 8.82% / 2,431 | 8.78% / 2,854 | 8.78% / 2,853 | 9.55% |
| Textured far / gap | 15.81% / 2,314 | 15.93% / 1,024 | 15.93% / 975 | 17.93% |
| Textured far / sweep | 15.74% / 2,314 | 15.86% / 1,024 | 15.87% / 975 | 18.00% |

Accuracy counts the fraction of all valid held-out pixels within 5 cm.
Lost is the mean count of previously accurate pixels no longer correct,
relative to the original cloud. No method lost any additional accurate
pixels relative to its own trimmed cloud after merging. The cabinet
near-camera score recovered about 0.02 percentage points over neighbors
alone but gave up far-camera accuracy. The textured scene improved over
random; no method won consistently, and full rebuilds led all four arms
on overall accuracy. Keep both policies experimental instead of tuning
against these same holdouts. Measure a second successive update and
original-seed drift next.

### Fifth-photo sequential update

Run `python -m scripts.sequential_replay SCENE` with the three-photo
`seed_only`, four-photo `sweep`, and five-photo `fifth` geometry. The fifth
RGB input was textured-far frame 328, selected three seconds after the
fourth sweep input, distinct from all four held-out frames. Only RGB
entered VGGT. Both updates registered directly to the original three
predicted seed cameras; the second checked coverage against the first
merged cloud. The first-step replay matched the previous sweep output.

| Model | Points | All held-out pixels within 5 cm | Gained / lost vs. seed |
| --- | ---: | ---: | ---: |
| Three-photo seed | 100,000 | 15.63% | 0 / 0 |
| Incremental after photo 4 | 103,519 | 16.27% | 6,729 / 0 |
| Incremental after photo 5 | 104,956 | 16.52% | 9,347 / 0 |
| Five-photo full rebuild | 100,000 | 21.51% | 159,776 / 97,885 |

The second update admitted 1,437 points, gained 2,618 accurate pixels
versus the prior incremental result (369 near, 2,249 far), and lost none.
Existing 3D point positions remained unchanged by design; the zero-pixel
loss is a measurement on these four holdouts, not a guarantee for other
views. Full rebuild was substantially better on overall coverage. Point
counts were not matched, and the replay does not establish generalization
to other scenes or longer sequences. Next evaluate a predeclared fixed
budget across both successive updates.

### Fixed-budget sequential replay

Run `python -m scripts.sequential_replay SCENE --fixed`. At the two
updates, reserve exactly 3,519 and 1,437 slots for identical previously
accepted points, retiring only seed points. Keep all fourth-view additions
during the fifth-view update. Compare three deterministic random draws
(11, 29, 47) with the existing projection-aware policy. This isolates
eviction: candidate selection is held fixed from the native replay, not
recomputed against each compacted cloud. Both stages and full rebuilds are
100,000 points; existing source clouds were not edited.

| Stage | Random accuracy / lost vs. seed | Projection accuracy / lost vs. seed | Rebuild accuracy |
| --- | ---: | ---: | ---: |
| Photo 4 | 15.84% / 4,528 | 16.04% / 2,455 | 18.00% |
| Photo 5 | 15.92% / 6,339 | 16.16% / 3,793 | 21.51% |

After photo 5, the projection-aware policy lost 1,338 pixels that had been
accurate after its fourth-photo result and gained 2,638; random removal
lost 1,812 and gained 2,639 on average. Projection-aware near/far accuracy
was 22.45% / 14.05%, versus 22.06% / 13.86% for random and 26.18% /
19.94% for the full rebuild. Accuracy uses a 5 cm threshold. Evidence is
one textured scene and does not reverse the prior mixed cabinet result.
Next evaluate fusion of agreeing overlapping geometry against append-only
updates and full rebuilds, keeping the budget fixed.

### Object-aware overlap fusion (experimental)

Run `python -m scripts.object_fusion_smoke` with the refinement
dependencies. A saved point cloud keeps per-point stable instance IDs
(`0` background, `-1` unassigned), so both objects can be loaded and selected
independently in the shared world coordinate system. The prototype starts
from a labeled anchor and an already aligned, labeled incoming view. It
matches temporary labels to stable IDs only when enough distinct anchor
samples support one object. It abstains on crowded boundaries, conflicting
surface normals and ambiguous or competing instance claims. At most one
sample per source view contributes to each weighted point update.

The synthetic scene is two similar foreground surfaces, one partially
occluded, and a wall. Both object IDs survived two updates even when the
view-local labels were swapped. Reopening the stored cloud recovered both
objects and the wall separately. At the unchanged 473-point budget, mean
absolute depth error to the known surfaces decreased from 8.00 mm to
2.97 mm (1.60 mm and 4.48 mm on the objects). The control kept the same points
unchanged: this test isolates overlap fusion, not gap filling or full
reconstruction. Misaligned photos, novel objects and automatic segmentation
remain unvalidated; a new object with no match stays unassigned.

`cloud_from_labeled_geometry` projects saved points to their source camera
and reads a supplied label grid in **model depth coordinates**, not raw
photo coordinates. It leaves padded, invalid and label/depth boundary
samples unassigned. Mask generation, alignment between distinct
reconstructions, integration with the existing gap-fill loop, color, and
actual-photo benchmarks are separate steps. The production path is unchanged.

### Labeled real cabinet smoke test

Use the same TUM Freiburg 3 cabinet recording and extract frames 30, 36,
42 as inputs and 33, 39, 45 as held-out views. The extraction timestamps,
in that order, are 1341841279.846578, 1341841280.046578, 1341841280.246578,
1341841279.946578, 1341841280.146578, and 1341841280.346578. Run
`python -m scripts.cabinet_object_fusion FIXTURE` on the result of
`scripts.prepare_tum_smoke --holdout-count 3 --sequence freiburg3_cabinet`.
Manually labeled interior regions use one cabinet ID, two floor patches
(background), and unknown for all remaining pixels. This is measured
RGB-D geometry and ground-truth camera poses, not RGB-only reconstruction.
The 16,792-point seed and output share the same instance IDs and budget.

Both updates abstained on cabinet identity, leaving all cabinet points
unchanged. Near-anchor support was 5,040/5,057 and 5,090/5,103, but only
2,339 and 2,378 observations also passed surface-direction agreement
(46–47%, below the 75% instance gate). Background updates moved 1,101 and
1,083 samples respectively. On 43,966 shared valid held-out pixels,
overall depth MAE was effectively unchanged (31.541 to 31.537 mm);
the labeled cabinet was unchanged at 10.570 mm. Real two-object tracking,
RGB-only geometry, and successful real object fusion are not validated.
Test more robust normal estimates next, locking parameters before reading
independent held-out scores. No production defaults changed.

### Patch-based directions and a second real scene

The opt-in `--normal-method plane` fits a 7×7 depth patch in camera space.
It rejects patches crossing a label, depth discontinuity or model-image
boundary, as well as thick or degenerate fits. All fusion/identity cutoffs
are unchanged; the four-neighbor method remains the default. The patch
method can leave more points unassigned before matching, so the labeled
pixel sets are not comparable between methods. Within each method,
paired depth error compares before and after on common held-out pixels.

- **Cabinet.** Both incoming labels mapped to the existing cabinet ID;
  3,745 and 3,713 cabinet points updated with the same 16,792 total points.
  Surface-direction agreement on eligible labeled observation points
  rose from 46–47% to about 96%. Within the plane-method cabinet subset,
  paired held-out depth error fell from 11.14 to 10.85 mm on 3,310 pixels.
  Overall paired error changed from 36.67 to 36.59 mm, while accurate
  coverage at 5 cm slipped from 5.500% to 5.498%. This is not a broad win.
- **Independent textured scene.** Use Freiburg 3 structure texture far
  frame indices 30, 36, 42, then holdouts 33, 39, 45. Extraction timestamps
  are 1341839114.665607, 1341839114.865607, 1341839115.065607,
  1341839114.765607, 1341839114.965607, 1341839115.165607, in that order.
  Run `python -m scripts.two_object_fusion FIXTURE`. With 16,645 points,
  the two manually labeled sheet IDs stayed distinct. Only the right
  sheet matched in the first update (460 points, paired depth error
  7.06 → 7.00 mm); the left sheet and second update abstained. The four-pixel
  method matched neither. This does not establish reliable tracking of two
  real objects or identity after occlusion.

These are labeled, measured-depth experiments. Leave gap filling and color
integration off until independent object matching is more reliable. Next
diagnose rejected observations separately for object identity and local
surface match, then test recovery on a real sequence with partial occlusion.

### Separate identity evidence: real occlusion check

`--separate-identity` lets an object association vote by proximity to
distinct stored samples, still requiring the existing rival-distance and
one-to-one checks. Local position and direction agreement are still
required before each point can move. The original joint rule is the default.

- Cabinet results were identical under both rules.
- On the two-sheet diagnostic, separate identity increased correct matches
  from one to two of four. Only the same sheet matched; the second update
  moved 382 points. Overall held-out accuracy did not improve.
- On the independent [BOP LM-O RGB-D test subset](https://huggingface.co/datasets/bop-benchmark/lmo/tree/ecf444aa4ac48ce80a191c2266ad9deec8f5eb23),
  scene 2, use `python -m scripts.lmo_object_fusion lmo_test_bop19.zip`.
  Archive SHA-256 is
  `42d7a15f317476ca3980ee7ec0344b691cbadc796835f0b14f72c89a1dcec421`.
  Inputs 58, 474, 415 and holdouts 61, 438 were fixed from pose proximity
  and visibility metadata before depth scoring. Measured depth, visible
  masks, and the supplied pose of static object 5 are used; local input
  IDs are remapped so the matcher never sees reference identity. Object
  10 was 43–57% visible in inputs. This is a labeled single-scene probe,
  not an automatic-RGB or general pose benchmark.

| Rule | Correct / wrong / unresolved object assignments | Wrong point updates |
| --- | ---: | ---: |
| Joint | 0 / 0 / 16 | 0 |
| Separate | 2 / 2 / 12 | 6 |

At the same 31,777 points, the separate rule incorrectly mapped object 1
to object 9 in both updates, and six wrong-object points passed the
surface-direction gate. Both correct assignments were to the designated
alignment anchor. Its paired error was 215.31 → 215.24 mm on 53,729 shared
pixels; accurate coverage at 5 cm stayed approximately 5.91%. Managed
object coverage remained sparse. Do not promote this variant or combine
it with gap filling. A stronger next comparison is reciprocal,
visibility-aware object evidence, with a clean boundary rejection test.

### Reciprocal visibility check

The opt-in reverse vote projects stored points into the incoming measured
depth and local instance mask. Only the frontmost stored sample per
instance and pixel casts a vote. Pixels with missing depth and samples
hidden behind measured depth are excluded. Visible samples outside the
incoming label or inconsistent with its depth do not support the match.
As with the forward vote, the match needs at least three distinct samples
and 75% support. The distance radius (25 mm), rival margin (6 mm), and
direction agreement for actually changing a point are unchanged.

Run `python -m scripts.lmo_object_fusion lmo_test_bop19.zip` on the known
failure group and add `--other` for the disjoint group (inputs 126, 203,
402; holdouts 549, 691; selected by pose and visibility before scoring).
These are different views of the same LM-O scene, not a second scene.

| View group / rule | Correct / wrong / unresolved | Wrong point updates |
| --- | ---: | ---: |
| Known / joint | 0 / 0 / 16 | 0 |
| Known / separate | 2 / 2 / 12 | 6 |
| Known / reciprocal | 2 / 0 / 14 | 0 |
| Disjoint / joint | 0 / 0 / 15 | 0 |
| Disjoint / separate | 2 / 0 / 13 | 0 |
| Disjoint / reciprocal | 2 / 0 / 13 | 0 |

All accepted correct identities were the static calibration anchor.
In the second group, object 10 varied from about 48% visible to fully
hidden and then 99% visible, but its identity was not confirmed on
reappearance. At the same budgets (31,777 and 32,538 points), held-out
accuracy stayed approximately 5.91% and 4.01% respectively. The guard
eliminates the observed false updates; it does not recover non-anchor
objects or improve scene coverage. Keep it experimental. Next test whether
storing evidence from multiple well-separated seed views gives object
matches enough real overlap without allowing cross-object updates.

### Preview fallback for unrecognized objects

A localized object is sharp only when its mapped surface is sufficient
and there is either a usable reference view or a confident identity.
Insufficient or unassessed geometry keeps even recognized objects blurred.
The preview consumes visible per-pixel
object IDs (including provisional positive IDs) and explicit evidence
flags. Background (0) and unassigned pixels without a localized object
(-1) stay unchanged. A mask-normalized blur uses only samples belonging
to that object and does not alter neighboring objects or background.

Run:

```sh
perception-preview-uncertain rgb.png visible-ids.npy preview.png --evidence evidence.json
```

Example evidence: `{"12":{"usable_reference":true,"geometry_sufficient":true},"19":{"confident_identity":true,"geometry_sufficient":false}}`.
A missing ID or geometry-sufficiency flag keeps the object blurred. The
flag is an upstream coverage assessment, not an automatic point-count
threshold; densely sampling one face does not imply complete geometry. The output
is a new PNG; the rendered input, ID buffer, source photos and scene
geometry remain intact. This is an optional output step for rendered views
with object masks; the same display rule applies independently in the interactive viewer.
It does not run an automatic identity classifier. It is a visual uncertainty cue,
not a privacy redaction guarantee.

### Interactive uncertainty viewer

For a labeled point cloud, run:

```sh
perception-object-viewer object_cloud.npz object_colors.npy object-viewer.html --evidence object_evidence.json
```

The HTML is self-contained and can be opened offline in a browser.
The cloud must contain aligned `xyz` and `ids`; colors are a matching
uint8 RGB array. Drag or use arrow keys to orbit; buttons and scroll
zoom. On every redraw the nearest visible object owns each projected
pixel. The blur samples only pixels from that owner, so a known
neighbor or foreground occluder stays sharp. A viewer integration can
dispatch a document `scene-evidence` CustomEvent with
`{id, usable_reference, confident_identity, geometry_sufficient}` to update the display
without re-exporting. The repository Colab notebook adds an optional
object-aware HTML export; its ordinary unlabeled viewer is unchanged.
The canvas renderer and keyboard/evidence events are exercised in
automated tests. No raw geometry is rewritten.

### Multi-angle reference identity replay

Run the LM-O replay with `--multi-reference`; add `--other` for the
disjoint frame group. Two additional manually associated reference
views are chosen from alignment poses and visibility, not evaluation
scores. The reference IDs are trusted input, not inferred. For each
object, up to one quarter of the original samples are replaced from
each reference by a fixed random draw. The total and per-object
budgets and unknown points are unchanged. Update and holdout views
are disjoint from the reference frames.

| Group | Reference frames | Replaced points / total | Correct / wrong / unresolved | Non-anchor correct |
| --- | --- | ---: | ---: | ---: |
| Known | 473, 540 | 302 / 31,777 | 2 / 0 / 14 | 0 |
| Disjoint | 535, 453 | 503 / 32,538 | 2 / 0 / 13 | 0 |

This exactly matches the single-reference reciprocal association counts.
The hidden object was not recovered in the reappearance view. Held-out
accurate coverage stayed near 5.89% and 4.09% for the multi-reference
seeds and updates; scene-wide accuracy did not materially improve
after moving points through fusion. No wrong points moved in either group.
This does not establish reliable identity. Keep gap-fill integration and
color off. Next consider identity cues from the appearance of visible
regions rather than more samples alone, and keep the reciprocal veto.

### Masked appearance cues under a geometry veto

Run the LM-O replay with `--multi-reference --appearance` and with and
without `--other`. Use the same fixed seed, extra references and point
budget as the multi-reference reciprocal control. Two pixels at the
visible mask edge are removed before measuring color. At least 80 usable
pixels are needed for a bilinearly binned, normalized RGB-chromaticity
histogram. A proposal needs a similarity of at least 0.82 and a 0.10 lead
over the second object, with competing claims rejected. These thresholds
were fixed before scoring. The proposal alone never updates geometry:
it needs at least three distinct nearby, direction-consistent samples
and must still pass the reverse depth-and-label visibility check.

Across four incoming views, the appearance heuristic proposed 20
correct and zero incorrect IDs (10 proposals per disjoint view group);
it did not propose the object that vanished and reappeared. All proposals
failed the geometry veto, so no point moved and held-out accuracy stayed
unchanged. These are supplied masks and reference identities on one
real scene, not a general recognition result. Keep the rule experimental;
do not allow a color match to mark incomplete geometry as sufficient.

### Measured coverage gate for unblurring

The opt-in coverage assessment checks a labeled, metric point cloud
against calibrated depth images with confirmed instance masks.
Run:

```sh
perception-assess-object-coverage object_cloud.npz object_validation_views.npz object_evidence_checked.json --evidence object_evidence.json
perception-object-viewer object_cloud.npz object_colors.npy object-viewer.html --evidence object_evidence_checked.json
```

The views NPZ contains batched `world_to_camera`, `intrinsics`, `depth`
and `labels` arrays in the same coordinates and stable ID namespace as
the cloud. Supply color independently. The optional object viewer cell
in the repository notebook reads the same calibrated views when present.
No geometry, IDs or existing identity evidence are rewritten.

The experimental defaults require all sizable reference masks (64+
pixels) to have at least 80% measured depth; at least 80% of those
measured pixels must be occupied by the same depth-buffered object
within 2.5 cm. To certify, at least two supported directions must be
25 degrees apart. Occluded or tiny masks do not count as additional
evidence; duplicate points and duplicate angles cannot certify another
face. This only assesses the available observed surfaces, not unseen
surfaces or a closed physical model. Raw uncalibrated RGB-only output is
not a valid input. A sufficient coverage flag alone still cannot make
an unrecognized object sharp.

The analytic cube test passed with front and side surfaces; its dense
front-only cloud failed the side-view check. On the existing LM-O test
(126, 203, 402; run `python -m scripts.lmo_object_coverage lmo_test_bop19.zip`),
object 10 had 2,216 seed points. Repeating its seed image gave 100%
coverage but no angular separation. It was absent in the next mask and
only 247 of 4,246 reappearance pixels (5.8%) were supported. It stayed
blurred in both variants. This real case verifies abstention, not
automated recognition or successful recovery.

### Pose-only object capture ranking

`rank_angles` uses the labeled seed cloud, its surface directions, prior
camera centers and candidate camera poses/intrinsics only. It projects the
known scene, treats nearer surfaces as occluders, and weights isolated
visible points as a proxy for coverage boundaries. The score multiplies
that support by the sine of the unseen angle up to 90 degrees. It abstains
with fewer than eight visible supporting points. A hidden or back-facing
point cannot support a recommendation. This estimates where to look,
not what an uncaptured view contains.

Run `python -m scripts.lmo_object_next_view lmo_test_bop19.zip`.
On two objects in each of two view groups of the same LM-O scene, compare
the first eligible frame in a fixed ordered sweep (at least 15 degrees
from the seed), largest pose novelty, and object-aware ranking. Every
policy can choose from the same pose pool. The script reads the chosen
frame's measured depth and confirmed mask only after all policies select.
It adds the same number of measured novel object points (max 300)
across arms, only for evaluation. This intentionally bypasses recognition
and inference, and does not change the capture or reconstruction defaults.

| Seed / object | Added point budget | Fixed sweep | Pose novelty | Object-aware |
| --- | ---: | ---: | ---: | ---: |
| 58 / 8 | 300 | 148.3 | 12.0 | 12.0 |
| 58 / 10 | 300 | 72.3 | 72.3 | 72.3 |
| 126 / 8 | 300 | 0 | 0 | 0 |
| 126 / 10 | 57 | 0 | 0 | 22.0 |

Scores are mean newly accurate held-out pixels within 2.5 cm across
fixed sampling seeds (11, 29, 47); no previously accurate pixels were
lost in these cases. The object-aware camera (589) for the last case
had 194 visible seed points, compared with 4 and 62 for the baselines,
but the selector tied pose novelty on the other successful seed and
lost badly to the sweep on one object. These small-sample, oracle-depth
results don't justify a new default or unblurring anything. Keep the
fixed sweep and gather independent scenes before ranking automated
capture directions. Separately, test a wider target-aware sweep with
currently verified overlap as a veto rather than a dominant score.

### One camera jump versus two smaller moves

Run `python -m scripts.lmo_capture_steps lmo_test_bop19.zip` (use
`--export DIR` for the point arrays used in the matched-view figure).
Use fixed paths 58 → 415 → 47 and 126 → 589 → 652, with midpoints
chosen from calibration poses before loading depth and masks. Both
arms use the same seed, final frame and held-out cameras. The first
path is 27.8 cm direct versus 10.6 cm + 19.3 cm; the second is
42.8 cm direct versus 31.0 cm + 12.9 cm. These are simulated
capture orders in a static real scene, not an online tracking test.

Replay adds 300 new measured object samples per arm; the two-move
arm splits the points evenly and rejects endpoint points within 7 mm
of the full midpoint observation. All arms keep the same source
points and leave them unmoved. The test assumes known poses and
instance masks and does not infer registration or blend surfaces.

| Seed / object | One jump | Two moves |
| --- | ---: | ---: |
| 58 / 8 | 115.3 | 155.7 |
| 58 / 10 | 71.3 | 147.3 |
| 126 / 8 | 438.7 | 237.7 |
| 126 / 10 | 113.0 | 119.0 |

Values are newly accurate pixels within 2.5 cm from held-out cameras,
averaged over draws 11, 29 and 47 at equal budgets. No previously
accurate pixels were lost. More smaller moves won three cases, but
the direct jump won substantially in the fourth. The smaller motions
did not guarantee same-object overlap: three first legs had zero
depth-agreeing projected pixels and the fourth had eleven. No path
supports a claim that short moves alone solve registration or seams.
Prefer checking actual overlap on each capture before attempting
fusion; keep the default and blur criteria unchanged.

### Check whether a midpoint actually overlaps

Run `python -m scripts.lmo_capture_steps lmo_test_bop19.zip --overlap-bridge`.
Add `--cabinet-fixture DIR` for the adjacent-view positive control.
The candidate pool uses calibration poses, excludes holdouts and endpoints,
and requires each move to be no more than 90% of the direct move. Choose
from captured midpoints using measured depth and masks. Require at least
20 depth-agreeing samples and 4% of source samples in all four directed
overlap checks (start ↔ middle and middle ↔ end). Agreement is within
2.5 cm and inside the same object's destination mask. Choose the highest
minimum share, then most agreeing samples, then the lowest frame ID.
No held-out view is used in these decisions.

- In the two LM-O paths, there were 3 and 6 candidate midpoint poses.
  No midpoint was accepted for either object in either path. Every
  candidate had at least one required direction with no agreeing
  pixels. The two historical controls still reproduced exactly; there
  is no third matched-budget accuracy result for an abstained bridge.
- A distinct real adjacent-view fixture (TUM cabinet frames 30/36/42)
  accepted frame 36. The four directed checks had 98.3–99.6% support.
  This is a positive control for the gate, not evidence of RGB-only
  relocalization or a validated production threshold.

Keep the no-merge fallback: failed bridges can remain separate references.
Do not relax the threshold or choose a midpoint after looking at held-out
accuracy. Prioritize a contiguous, overlapping RGB capture and a strong
whole-sequence reconstruction baseline before further tuning sparse
incremental previews.

### Whole-capture RGB baseline

This experimental CPU route poses the complete RGB capture with calibrated
COLMAP, then estimates dense depth from photometric agreement across views.
It starts from a shared PINHOLE calibration and does not receive recorded
camera poses or depth during reconstruction. Sparse depth percentiles
define the dense search range; points must agree with another inferred
RGB depth map before entering the spatially compacted cloud. Hold-out depth
and input camera centers are opened only after writing reconstruction:
input centers align the arbitrary metric scale; withheld centers and
depth score the resulting geometry. No held-out RGB enters either model.

Use the textured-far fixture from the Voxel51 Freiburg 3 archive.
Starting at 1341839114.665607, take sixteen input timestamps 0.24 seconds
apart and five held-out timestamps at offsets 0.12, 0.84, 1.56, 2.28
and 3.00 seconds. The control retains files 00, 04, 08, 12 and 15
with their original names and the same measured NPZ and holdouts.

```sh
pip install -e '.[rgb-baseline]'
python -m scripts.whole_rgb_baseline FIXTURE OUTPUT
```

| Input frames | Registered | Dense cloud | Exact-pixel accuracy within 5 cm | 3x3 projection within 5 cm |
| --- | ---: | ---: | ---: | ---: |
| 5 | 5 | 100,000 | 22.22% | 41.46% |
| 16 | 16 | 100,000 | 21.00% | 43.10% |

Both were scored on the same 1,337,664 valid pixels in five hold-outs.
The dense 16-frame result looks fuller than its own sparse feature cloud:
the textured panels and tabletop become legible from different angles,
but large holes remain. The exact-pixel score did not improve over the
five-frame control. The wider 3x3 diagnostic gives more coverage but is
more permissive and does not indicate a sealed surface. Do not compare
these numbers directly to unrelated VGGT runs or claim that more frames
alone helped. Next validate on a fresh close-range capture with broader
viewpoint coverage, with a separate test for untextured surfaces. No
incremental changes or unblurring threshold were enabled.

#### Five-photo visible-surface completion (experimental)

`scripts/observed_surface_bench.py FIXTURE BASELINE_RECONSTRUCTION_NPZ OUTPUT`
uses the exact five calibrated RGB photographs and already reconstructed
camera poses/point cloud from the five-image run. It triangulates the
reprojected sparse pixels in each input image and samples only inside short
triangles (at most 12 image pixels per edge) with similar vertex depth.
The fill must agree in depth and RGB with original samples projected in
another input view and is rejected when an observed view contradicts it.
The check reprojects one fused cloud, so it is not independent depth
evidence. The experiment does not include instance masks or certify object
boundaries. No measured depth, held-out cameras or extra photos are used
to propose or paint fills. The preview blurs unsupported regions where
there is nearby color, without writing depth there.

On the textured TUM fixture (five withheld depth views, 1,337,664 valid
pixels), the raw cloud's 100,000 samples gained 253,905 proposed-and-accepted
surface samples. At one pixel per rendered sample, accuracy coverage
(depth within 5 cm) rose **22.22% to 40.43%**. With a 3×3 nearest-depth
point footprint applied to both renders it rose only **41.46% to 41.84%**,
so much of the apparent improvement comes from density, not new scene
structure. Of 302,857 previously empty evaluation pixels receiving a
depth with one-pixel rendering, 252,545 (83.4%) were within 5 cm. This fell
to 59.7% at depth edges and missing-data boundaries versus 85.6% in
interiors. 13,229 previously correct pixels became incorrect as added
samples occluded them. Large low-texture gaps remain visible. This is not
a production default. Next compare segment-constrained plane completion
or a masked pretrained depth prior on large visible holes against the
larger-dot control. No hidden backsides should be synthesized.

#### Replay on the original living-room capture

The CPU replay uses the same three [Mip-NeRF 360 room](https://jonbarron.info/mipnerf360/)
photos as the original Colab run (SHA-256 verified): DSCF4667, DSCF4670,
DSCF4673. Added DSCF4669 and DSCF4676 (five RGB inputs). DSCF4668,
DSCF4671 and DSCF4674 were held out for evaluation. Use the `images_4`
JPEGs and the published `sparse/0` COLMAP binary files; the pinned mirror
revision is `YuanhaoXD/Mip-NeRF360@df31214ab1a3d72e0e4bfa1bfb3c03132b5cbe22`.
Place the named JPEGs and the three binaries side-by-side in RAW, then
run `PYTHONPATH=. python scripts/mipnerf_room_bench.py RAW OUTPUT`.
Only shared PINHOLE intrinsics come from the published model during
reconstruction. Camera poses and 3D points from that model enter only
after geometry is saved, to align scale by input centers and score
withheld views. The baseline was reconstructed from scratch on CPU;
it is not the old three-image VGGT cloud.

Across 12,793 sparse reference pixels, the proportion with predicted
depth within 2% of reference went from **21.33% to 49.33%** at one-pixel
rendering and **58.20% to 62.59%** with a 3×3 footprint for both sides.
Under the larger-footprint control 97 previously agreeing locations
stopped agreeing. These are sparse, image-derived reference tracks
from the larger published reconstruction, not sensor measurements;
textureless and reflective regions are underrepresented. The same-view
RGB error on pixels rendered by both systems did not consistently improve (see
report). Mid-view render shows more coherent chair and floor details,
but large gaps persist on the tabletop and dark TV cabinet. Blur adds
no depth; no instance separation or room-wide accuracy was evaluated.

#### Shadow recovery without replacing the baseline

`scripts/mipnerf_shadow_ablation.py RAW BASELINE_RUN OUTPUT` reuses the
five-photo room poses and runs the same stereo matcher with square-root
luminance to reveal faint contrast. The gamma transform never changes
point colors. The full shadow-lift pass improved dark pixels but degraded
bright ones. The selective variant retains all baseline samples and adds
dark candidates only if two input views corroborate the original RGB
appearance in uncovered pixels and no baseline depth contradicts them.
It is still possible for additional points to occlude correct samples in
a withheld view; this is not a claim of perfect preservation.

With the same 3×3 rendering footprint and within 2% of the published
sparse reference on three held-out cameras, the baseline, full lift, and
selective variants scored **62.59% / 67.78% / 69.84%** overall, respectively.
At luminance <45/255: **59.77% / 73.59% / 74.26%** (4,922 tracks).
At luminance >=115/255: **65.17% / 57.93% / 65.28%** (2,762 tracks).
The selective pass added 66,010 samples; measured as image coverage, dark
pixels receiving any projected depth rose from 50.86% to 68.05%.
The visibly dark cabinet gained rendered coverage, but the inspected
patch had only three reference tracks, so dense cabinet accuracy could
not be verified. No unseen surface, fully textureless black patch or
mirror reflection becomes reliable merely by raising exposure.

#### Cabinet face completion: manually guided proof

The dark cabinet from the viewer feedback has three clearly photographed
flat faces; the shadow pass left large parts of them empty.
`scripts/mipnerf_cabinet_surface.py RAW BASELINE_RUN DARK_ADDITIONS_NPZ OUTPUT`
fits a rectangular solid to manually marked corners in four of the same
five inputs; median corner reprojection error was 2.34 px. It textures
only the three marked faces using original RGB samples, and does not
make the cabinet watertight. First-pass depth compositing did close the
holes but reduced agreement from 70 to 34 of 93 sparse reference locations
in the two omitted views. This is why the demo composites the fitted mesh
only where the previous render has no point: it preserved 70/93 matching
locations and filled the fitted footprint, previously 12,919 of 26,322
pixels with the larger point footprint. The mask is the projected fit,
not an independently annotated cabinet mask. The reference is sparse and this
does not validate newly inferred depths. Keep the result as a separate
presentation layer, not trusted collision geometry. Automatic face
identification and generalization past the cabinet were not tested.

#### Automatic dark-region seeding

`scripts/mipnerf_dark_seed.py RAW BASELINE_RUN DARK_ADDITIONS_NPZ OUTPUT`
is a dark-priority pass after the existing five-view RGB depth baseline.
It uses the actual per-view brightness distribution to find dark regions,
fits local inverse-depth planes to nearby camera-projected depth anchors,
and seeds only within the supporting inlier hull. Two other input photos
must corroborate the dark appearance and agree with visibility; a
contradictory depth observation vetoes a proposal. Every accepted point
uses its real input RGB, without cabinet coordinates, painted colors,
manual corners, or any prior cabinet surface in the model.
This is brightness segmentation, not automatic object identification.

It added 49,281 deduplicated points. Across three withheld views, dark
rendered pixel coverage went from 434,935/639,120 (68.05%) to
492,004/639,120 (76.98%), with the same 3×3 footprint and gap-only
compositing. Sparse dark depth agreement changed from 3,655/4,922
(74.26%) to 3,693/4,922 (75.03%). 38 of 69 newly covered sparse dark
reference locations agreed within 2%; extra coverage is not equivalent
to reliable depth. The earlier manual cabinet fit was used only afterwards
to measure coverage in the rendered cabinet footprint: 12,919/26,322
(49.1%) to 23,784/26,322 (90.4%) across two withheld views. This does not
independently validate those new depths, nor certify the back or textureless
top of the cabinet. The prototype leaves some unsupported areas blank.

#### Photo-backed TV opacity

`scripts/mipnerf_tv_texture.py RAW BASELINE_RUN SHADOW_ADDITIONS_NPZ AUTO_DARK_NPZ OUTPUT`
tests a targeted planar TV front. The original points are opaque; the
see-through effect came from unsampled gaps. The prototype searches for
actual line segments around approximate TV bezel hints in four of the five
original photographs, then fits two perpendicular 3D bezel directions.
The hints identify the TV for this experiment, not its render colors;
automatic identification is not claimed. Median source line error was
1.68 px. The visible front is sampled at input-photo pixel spacing, uses
unchanged RGB from the broadest original view, and is restricted to pixels
geometrically in frame and not depth-occluded in at least two inputs.
Adjacent valid pixels form a one-sided textured mesh. Its alpha is opaque
where rendered, but the viewer preserves prior samples and only fills their
gaps. No back, beyond-camera continuation, or painted black mask is added.
This is a visual fit: the three withheld views gained 33,869 / 21,098 /
8,304 rendered pixels in the target screen proposal, but only two newly
covered locations had sparse reference depth. No TV-depth accuracy claim
is supported. Reflections use one source image and are not relit by view.

#### Early matching loop and continuous preview

`scripts/mipnerf_dense_loop.py RAW BASELINE_RUN OUTPUT` compares four
gray-image matching signals at fixed camera poses and 100,000 raw
points per arm, plus six gap-only surface-fill settings. The local detail
signal is noise-limited and is used for depth only. Output colors for
the early arms select literal full-resolution RGB pixels from the real
input images. No dark recoloring, object-specific outline or TV patch
enters this benchmark.

On the living-room capture, the combined early shadow and local-detail
signal improved sparse dark depth agreement from 54.43% to 69.79% (within
2%, same 3×3 footprint), but reduced bright agreement from 62.13% to
56.37%. The gap-only 18-pixel completion arm reached 73.28% dark and
58.47% bright; the 12-pixel arm was close. Neither replaced the stronger
existing living-room merge. Adding only well-supported dark candidates
from the early loop to that merge improved overall sparse agreement only
from 70.29% to 70.35%. These versions were chosen for analysis on the
same withheld views; they are not independent validation of a final model.

On the separate five-image TUM scene, `scripts/tum_dense_loop_check.py
FIXTURE BASELINE OUTPUT` uses withheld sensor depth: with the same point
footprint, accuracy coverage within 5 cm went from 41.46% to 41.78% with
the early matcher and to 43.26% with gap-only fill. Fill moved no existing
evaluated pixel depth. New fills were correct within 5 cm at 83.0% of
covered interior pixels, versus 54.5% near depth edges or invalid-depth
neighbors. No whole-scene metric or opening-preservation benchmark has
been solved by this pass.

Build the independent visual fallback with `python scripts/room_viewer/build.py
BASELINE_RUN DARK_ADDITIONS_NPZ AUTO_DARK_NPZ OUTPUT_HTML`. The viewer
keeps the previous automatic reconstruction. While orbiting it computes
a blurred, color-normalized backdrop from currently projected real
photo colors. The fallback is composited underneath geometry and adds
no depth or collision surfaces. In the test browser the fallback buffer
had zero transparent cells at five orbit angles and could be disabled
to see missing geometry. This meets the tested presentation criterion,
not the geometry accuracy goal. Entirely unseen sides cannot be
verified from the fixed five views.

#### Object-connected mesh, without blur

The viewer keeps the 531,485 original dots. It adds triangles only
inside matched object instances; the point cloud remains available by
itself and the generated patches can be inspected by stable object ID.
`scripts/rgb_object_mesh.py MODEL PHOTOS RECONSTRUCTION OUTPUT_NPZ`
accepts a compatible posed two-to-five-view capture, common camera
intrinsics, and an RGB-derived point cloud. Use
`--intrinsics CALIBRATION_NPY` if calibration is not embedded.
The Mip-NeRF benchmark runner is `scripts/mipnerf_object_mesh.py`.
It uses the [Kalray ONNX export of YOLOv8n-seg](https://huggingface.co/Kalray/yolov8n-seg)
(checkpoint SHA-256 aaa517ec9fd9a2e4e931109b372a14d952ca02cebb67d086a2666fd360502793).
No specific object masks are drawn by hand. Reciprocal 3D reprojection
links labels across views; constrained triangulation rejects faces
crossing instance masks, depth discontinuities, and corroborating
visibility conflicts. Mesh colors come from the source pixels.

The original room produced 23,085 triangles in six matched instances.
Gap-only composition added 3,101 pixels at the withheld 4671 view;
sparse agreement rose from 3,141 to 3,146 of 4,334. Existing pixels
were not displaced in this diagnostic. This does not close every
surface or verify all object labels. On the separate five-photo TUM
fixture the detector found no eligible object masks, and the wrapper
correctly produced zero triangles. This is a general input interface,
not a general-purpose detector for every scene. Open-set object
segmentation and stronger depth completion are outstanding.

#### Generated views: initial benchmark and random camera loop

A first masked generative view used three of the real images as
appearance references and a room rendering at the withheld DSCF4671 pose
as the camera guide. The generated view looked coherent in isolation,
but matched held-out features moved by 12.82 pixels median at 779×519.
A similarity fit using only the known render anchors did not fix this;
generated gap RGB error was 27.31/255 before registration, 25.98 after,
versus 17.26 for a simple 2D inpainting control. No new 3D points were
accepted from that first view. Evaluate with `scripts/check_generated_room_view.py`.

`scripts/room_novel_camera_seeds.py` creates reproducible, slightly
perturbed cameras between real input poses, plus a magenta gap render
and the exact pose for each seed. `scripts/ground_room_novel_points.py`
uses the untouched real input photos to triangulate candidate features
that the generated gap highlights. A candidate must match at least two
real photos, pass real-view parallax/reprojection checks, and reproject
to the registered virtual view. It records actual RGB from the original
photos; visual-only generated color is separate.

First random test (seed 101): 85 registered-render anchor matches, 58
registration inliers, 92 proposed gap tracks, 39 with matches in at
least two real photos, and 8 candidate 3D points surviving triangulation
and target-pose checks. No triangles were accepted from this pass;
this is not a gap-free scene. Larger coverage or separate inferred
preview geometries must be audited against original views. Distinguish
a complete generated image or look from a verified reconstruction.

A second seeded virtual camera (378) also passed anchor registration,
but only 2 of 98 proposed gap feature tracks survived real-view
triangulation and target-pose checks. Neither random-view run generated
a connected, validated new surface.

A targeted tabletop test generated only within a small mask around a
segment supported by the existing object mesh. The mask was selected
automatically, with no manually drawn table outline. Run
`scripts/stage_narrow_object_patch.py` on the known target pose and
`scripts/check_narrow_room_patch.py` after obtaining a generated image.
There were 106 inliers of 121 original-render anchor matches, but on the
real withheld crop the registered generated gap error was 23.53/255
versus 20.29 for a simple 2D inpainting control. Real RGB projection
had 1,304 compatible candidates supported by at least two originals.
In a second withheld view they covered 1,389 previously empty pixels,
but there were only two sparse depth reference samples there and both
disagreed at the 2% threshold. The narrow method improved alignment, not
3D validation; neither texture proposal was promoted into the default
scene. Move on to pose-specific generation or stronger geometry rather
than repeating the same 2D inpaint.

#### Multi-view learned-depth completion

`scripts/learned_depth_gap_loop.py MODEL DATASET OUTPUT --scene room|tum`
tests the [Depth Anything V2 Small ONNX export](https://huggingface.co/onnx-community/depth-anything-v2-small)
on CPU. Fit inverse depth to input-only RGB-derived geometry, then require
agreement across other photos and reject conflicts with known geometry.
The selectable strict tier also needs a nearby existing depth anchor in
another source; the broader tier may rely on matching learned predictions
in two other cameras. These predictions are correlated and not sensor
measurements. Both tiers keep colors from original pictures and render
only to gaps where prior geometry is absent. No synthetic RGB or blur.

Results from multiple settings are exploratory, selected using the same
held-out captures; do not read them as a final independently selected
model result. On the living room, the tested viewer's fixed edge-guided
518-pixel, sigma-12, 4% configuration raised render coverage from 70.9%
to 86.5%, and agreement at sparse reference depths from 70.3% to 75.4%
within 2%. The 6% configuration had higher coverage but more disagreements.
On the recorded TUM scene at the same 3×3 footprint, valid sensor pixels
within 5 cm went from 41.46% to 69.64% with the strongest attempted
edge-guided 728-pixel setting, while rendered coverage rose from 54.89%
to 90.49%. About 79.2% of newly covered sensor pixels agreed within
5 cm. It did not overwrite prior depths in the evaluation compositor.

The higher-resolution edge-aware fit helped TUM more than the smaller
edge-aware model; requiring two resolutions to agree increased selectivity
but did not beat the best TUM setting. Texture gating further reduced
coverage while rejecting some false matches. See output reports for all
thresholds, split anchor validation, and checks per image.

`scripts/mesh_depth_proposals.py` confirms that the inferred points can be
connected inside the six frozen instance masks. The wide inferred mesh
created 27,175 triangles (original: 23,085); most additional withheld
coverage already came from the inferred points, with only 751 more
pixels from the mesh on top. The viewer keeps the earlier object meshes
and makes the new inferred dots optional.

A harder four-photo cabinet capture failed RGB-only pose estimation.
Even supplying the recorded input poses did not make RGB-depth anchors
good enough to align the learned prior reliably. Providing sparse
recorded **input** sensor depth as a diagnostic control allowed the
prior to improve, but that is not an RGB-only result. The control scripts
are `tum_pose_control.py` and `tum_sparse_sensor_anchor_control.py`.
Do not skip the registration/anchor confidence gate on arbitrary photos.

Build the no-blur experimental viewer with
`python scripts/learned_depth_viewer/build.py BASELINE_GEOMETRY DARK_ADDITIONS AUTO_DARK
OBJECT_MESH WIDE_POINTS ANCHORED_POINTS OUTPUT_HTML`.

Two low-overlap cabinet runs also failed after lowering SfM initialization
thresholds or applying CLAHE and doubling feature-image resolution.
`scripts/tum_registration_probe.py` preserves this conservative check.
Given recorded input poses **and sparse input sensor depth** as a diagnostic,
the learned depth variants then reached 28.6% and 30.6% of valid held-out
pixels within 5 cm. This is not a camera/anchor recovery result from RGB.

`scripts/room_view_conditioned_color.py` sampled source-photo colors
only where the proposed 3D point agreed with visible depth in that
camera. No depth moved. A blend of two nearby observed source views
reduced withheld RGB mean absolute error (0–255) from 19.23 to 18.83
on jointly rendered points, and from 13.98 to 13.79 on dark rendered
pixels. Selecting only the closest valid view did not help dark pixels.
This is a modest appearance improvement, not additional geometry.

An additional RGB-only pose probe used forward/backward dense optical
flow and an off-the-shelf relative-depth prior for PnP initialization.
`scripts/tum_learned_pose_probe.py` rejected all non-anchor views on
both four-photo cabinet sets after within-view reprojection checks.
This is another diagnostic negative, not a camera-registration fix.

The `room_fifth_photo_probe.py` capture-design check froze four of the
original inputs and found that frame DSCF4678 retained usable
fundamental-matrix feature overlap with three existing inputs while
moving farther in capture order than DSCF4676. The shortlist used no
held-out images or sensor depths. The replacement, not an extra input,
can be benchmarked with `mipnerf_room_bench.py --fifth-input 4678 --photos POOL`;
keep the same three held-out views. Feature overlap is only an
eligibility signal and is not evidence of better depth coverage.

The wider fifth-photo replacement did **not** pass the locked evaluation.
With original fills only and no accumulated room-specific additions,
same-footprint depth agreement was 62.59% for the original five inputs
and 51.27% for the wider fifth. With identical edge-guided learned
completion enabled it was 75.32% versus 65.36%, despite similar
rendered coverage (87.02% versus 86.55%). The replacement was not adopted.
A separate RGB-only four-camera backbone check
(`scripts/room_capture_pose_stability.py`) gave similar rotation drift
relative to the backbone (0.60° vs 0.52°). Large feature overlap or
modest pose perturbation did not predict dense depth agreement.
