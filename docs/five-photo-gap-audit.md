# Five-photo gap checks

Do not use the images held out for measurement to create filling geometry.
Texture overlays and projected appearance are not measured depth. The viewer
keeps original dots, inferred depth, and photo-textured partial meshes separate.

## Living room

Data: [Mip-NeRF 360](https://jonbarron.info/mipnerf360/), room at the images_4
resolution. Use real RGB inputs DSCF4667, 4669, 4670, 4673, and 4675;
DSCF4668, 4671, and 4674 remain held out. This fifth view was selected
exploratorily on the same holdouts and the scores are not blind. In all arms
keep the first four views and holdouts fixed.

1. Run `scripts/mipnerf_room_bench.py RAW RUN --fifth-input 4675 --photos POOL`.
2. Run `scripts/learned_depth_gap_loop.py MODEL DATASET LEARNED --scene room
   --room-run RUN --sigmas 12 --edge-aware` and select `s12-t40-v2-a0.npz`.
3. Generate the matching object mesh with `scripts/rgb_object_mesh.py` and
   stitch local same-instance patches with `scripts/weld_object_patches.py`.
4. Run `python -m scripts.room_gap_audit DATASET RUN LEARNED/s12-t40-v2-a0.npz
   OUT --mesh MESH` for the gap map and per-camera report.
5. Optional photo-textured HTML: run `scripts/build_room_photo_mesh.py RUN MESH
   LEARNED/s12-t40-v2-a0.npz OBJECTS_JSON FALLBACK_PNG OUTPUT_HTML`. The JSON
   should contain `mesh_instances`, each with an integer `id` and a
   human-readable `label`. The texture does not change mesh geometry.

| Scope | Pixels |
| --- | ---: |
| Evaluation across three held-outs | 1,212,903 |
| Covered by the base cloud | 696,376 |
| Added after learned fill and partial mesh | 366,484 |
| Still open | 150,043 |
| Newly filled points with sparse reference agreement within 2% | 1,397/1,895 |

Total coverage is 57.41% to 87.63%. Depth on the rest of the new pixels is
unverified; the reference comes from sparse COLMAP tracks, not a depth sensor.
Changing the fifth input from 4676 to 4675 improved the locked learned-only
comparison from 75.32% to 80.66% sparse reference agreement and from 87.02% to
87.50% render coverage. Loosening the support tolerance from 4% to 6% in that
best arm brought coverage to 88.70%, but yielded only nine more net correct
samples and 51 more wrong-depth samples. Do not promote this tradeoff by default.

`python -m scripts.room_local_gap_fill DATASET RUN LEARNED MESH OUTPUT` tests
a source-local extension of the 4% fill. The partly corroborated variant adds
only 398 pixels: just two have reference depth and only one agrees. Stricter
variants add 30–41 pixels without any checkable improvement. Do not promote.

## Simple object

Data: [Middlebury DinoSparseRing](https://vision.middlebury.edu/mview/data/),
a photographed matte ceramic dinosaur. It isolates silhouettes and shape
from room clutter. Download only the DinoSparseRing dataset. No published
visual hull, bounding box, or depth is used.

`python scripts/dino_five_view_gap_check.py DINO_SPARSE_RING_DIRECTORY OUT`

Inputs are indices 1, 4, 7, 10 and 13 (one-based). The other good mask
views are strictly reserved for silhouette evaluation. The marked unreliable
silhouette image 6 is excluded. We fit a visual hull, not a measured mesh.
A high silhouette score does not distinguish plausible hollow recesses
from filled volume that never changes the silhouette.

| Mask margin | Held-out silhouette IoU | Missing foreground pixels | Excess pixels |
| --- | ---: | ---: | ---: |
| −2 px | 91.86% | 7,987 | 92,777 |
| 0 px | 90.70% | 4,223 | 112,772 |
| +2 px | 88.74% | 716 | 144,565 |
| +4 px | 86.60% | 136 | 177,150 |

Tightening or widening affects inferred geometry. The margin sweep and the
fifth-photo selection are diagnostics on these fixtures, not universal rules.

### Where the remaining room gaps are

`python -m scripts.room_unseen_track_audit DATASET RUN FILL MESH REPORT_JSON`
audits the 837 remaining holes with a sparse reference point. 634 had a
published feature track in at least one input photo, 203 were geometrically
in-frame but untracked, and zero projected outside all input frames. This is
a biased sparse sample, **not** a claim about every remaining image pixel.
Start by recovering visible image evidence, not by drawing synthetic backs.

Five-source-only COLMAP re-injection via `scripts/room_sparse_track_fill.py`
added 85 held-out pixels using tracks observed in at least three input
cameras, but only two were independently checkable and both agreed. Local
surface patches from those tracks added 74, with only two checkable. The
match set from only the five source photos is too sparse to solve coverage by
itself. The evaluation-reference tracks are never used as fill inputs.

### Dense real-photo recovery

`python -m scripts.room_dense_gap_matches DATASET RUN FILL MESH OUTPUT`
computes source-to-source optical correspondences using only the same five
actual inputs. It checks inverse flow, triangulation, reprojection and
known-depth free-space vetoes. Requiring agreement between two triangulated
neighbor pairs added 3,593 previously empty pixels, taking coverage from
87.63% to 87.93%; 68 of 75 checkable new locations agree within 2%. The
one-other-view-plus-original-anchor variant added 2,370 beyond the old
baseline, with 19 of 23 checkable locations agreeing; kept separate.
The wider follow-up is exposed as an optional viewer layer: pass
`--extra OUTPUT/two_pairs.npz`, then toggle or highlight Photo-match fill.
The patch never replaces existing points or changes mesh faces.

### Rectified stereo control

`scripts/room_rectified_stereo_fill.py` tries a separate rectified stereo
algorithm on the same five images. The two stereo pair arm fills 2,528
pixels beyond the dense photo-match layer but agrees at only 8 of 15
checkable locations. The original-anchor arm fills 1,693 with 9 of 12
agreeing. The cross-cue check (`scripts/room_gap_cross_cue_check.py`) narrows
the stereo points to those consistent with optical correspondence in both
3D and RGB. It adds 85–986 pixels depending on proximity, but none of the
one to five checkable new points agree for any radius. None of these
variants are promoted to the viewer.

## Frozen transfer tests

Do not use the living-room holdout photographs as a blind benchmark after
repeated development decisions. Freeze pipeline and settings, then compare
without retuning on whole held-out scenes.

- **Kitchen:** [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) kitchen
  sequence. Specify the first filename block before reviewing pictures:
  inputs DSCF0656/0659/0662/0665/0668; holdouts DSCF0657/0661/0667. Use
  `python -m scripts.frozen_five_photo_benchmark FIXTURE ONNX OUTPUT`.
  Fixture contains `benchmark.json` with `scene`, `inputs`, and `heldout`,
  and `inputs/` and `withheld/` with JPGs; only `withheld/cameras.bin` is
  read during inference for fixed intrinsics, without using reference poses
  or tracks. Post-inference evaluation also needs `images.bin` and
  `points3D.bin` in `withheld/`. The transfer test evaluates gap recovery,
  not instance meshing.
- **Temple:** [Middlebury templeSparseRing](https://vision.middlebury.edu/mview/data/)
  is a new simpler object. Use the same first, fourth, seventh, tenth, and
  thirteenth images, identical silhouette thresholds, and no published
  visual hull or bounding box. Strict IoU is 87.68%; expanding the mask
  by 2 px lowers it to 85.06%, while contracting improves it to 89.26%.
  The widening tradeoff repeats beyond the dinosaur.

Kitchen, three held-outs at a 3×3 rendering footprint, exact frozen settings:
| Layer available | Render coverage | Sparse depth agreement within 2% | Checkable new pixels that agree |
| --- | ---: | ---: | ---: |
| Base reconstruction | 40.47% | 20.58% | n/a |
| Plus learned fill | 75.26% | 48.17% | 4,947 / 9,352 (52.90%) |
| Plus real photo matches | 77.03% | 49.99% | 326 / 334 (97.60%) |

The higher-confidence matching layer transferred. The broad learned fill
substantially increases rendered coverage but is much less trustworthy on
the fresh scene. Mark it as inferred; do not optimize to pixel coverage.

## Point-cloud layer priority experiment

The original reconstruction never changes. Within its empty pixels,
render compatible real-photo matches before making the less certain
learned dots available. At unchanged render footprints:

| Scene | Learned dots before photo matches | Photo matches before learned dots |
| --- | ---: | ---: |
| Living-room sparse depth within 2% | 10,391 / 12,793 (81.22%) | 10,624 / 12,793 (83.05%) |
| Kitchen sparse depth within 2% | 8,963 / 17,930 (49.99%) | 11,201 / 17,930 (62.47%) |
| TUM held-out sensor depth within 5 cm | 879,044 / 1,337,664 (65.72%) | 882,837 / 1,337,664 (66.00%) |

The kitchen priority replay uses the same holdouts as the frozen test;
it is not a second independent test on that scene. The TUM comparison,
using its previously prepared RGB sources and 728-pixel learned variant,
offers an independent measured-depth check; it is not the frozen kitchen
configuration. Run `scripts.room_dot_layer_priority` for the two Mip-NeRF
scenes and `scripts.tum_dot_layer_priority` for TUM. At similar room
coverage, optical-calibrating the learned estimate instead added only
15 sparse correct points while losing 4,522 rendered pixels; do not
promote the recalibration. The viewer activates photo-match priority
without modifying the original points or mesh.

The separate generative notebook begins with frozen VGGT inference and
exports calibrated targets for later camera-controlled completion. It has
not been executed on a Colab GPU. It does not replace the primary notebook.

## Optional shared-surface appearance

Use `shared_plane_image_fill.py` for the tabletop and
`stage_shared_floor_patch.py` plus `check_shared_floor_patch.py` for the floor.
The local image generator proposes color; one conservative 3D plane fit from
photographic anchors supplies geometry. Keep actual points and photo colors
first and the appearance-only hypothesis last. The wider tabletop test
proposed 3,053 pixels; 24/39 sparse comparisons agreed, too limited to treat
the plane itself as measured. The floor/rug patch has 9,361 appearance
candidates. Here simple local texture transfer had lower held-out RGB
error than the generated patch (7.74 vs 13.94 of 255); use the better method
for this separate appearance layer. This is not held-out depth validation.

The four-pass boundary-pinned mesh variant moved 985 interior vertices while
retaining all 15,338 pinned vertices. Median interior angle jumps decreased
from 15.04° to 10.49°, with no change in checked coverage or sparse depth
agreement across three holdouts. It does not smooth or remove source dots.

## Chair headrest and cushion gap

The photo silhouettes alone leave depth ambiguous. Raw chair visual hull
adds 1,704 texture pixels in the staging view but agrees on 0 of 12 sparse
held-out depths. Nearby measured-boundary alignment and a photo-reprojection
cost sweep also have too little checked support to use as trusted geometry.
For the visual preview, align a cached relative-depth estimate to real
anchor depths within each original chair mask, then require three source
depth votes to agree within 3% in one shared view. The result adds 3,750
pixels and agrees at 8 of 12 sparse held-out depths. It uses source-image
color and remains part of the optional inferential layer. This is neither
the hidden back of the chair nor a new capture. The separate generative
fabric option is not used: its held-out color error is higher than nearby
original fabric texture.

## Navigable room completion

All original dots are retained. The connected optional tabletop, floor, and
chair sheets use 28,548 short same-patch triangles; the source geometry is
not overwritten. A separately toggleable padded six-face enclosure supplies
a coherent fallback behind the reconstruction. Walk controls are W/A/S/D,
arrows look, and the toggle allows inspection of actual photographed
coverage. RGB on the newly inferred walls, ceiling and backs is not
measured. The closed rendered viewport is not a watertight recovered scan.

With the padded enclosure, 11 orbit/zoom views and six in-room walks
rendered at least 99.9995% of the browser viewport. This is bounded visual
coverage, not depth accuracy. The tighter envelope regressed one tested
orbit to 92.79%; do not choose it only for having higher photo support.
Texture proposals from virtual views 101 and 378 affected 998 optional
vertices only, improved RGB error in holes in three held-out viewpoints,
and did not affect depth, source imagery, or source dots. Any optional
furniture closure is approximate, and open objects are deliberately
excluded from the convex-hull side/back approach.
