# Controlled perception and tracking comparison — 2026-11-17

The current tracker handled simple controlled motion well, but it and both
standard baselines followed a moving foreground texture inside a broad stationary
destination box. Changing trackers alone did not resolve that constructed failure.
These measurements do not establish which system is best on real drone footage.

## What the current perception stack does

| Component | Current implementation | What this comparison establishes |
|---|---|---|
| Language/image target selection | Gemma 3 `gemma3:4b` returns a box and explanation once | Not evaluated: every tracker receives a supplied initial box |
| Continuous target localization | `FeatureTracker`: sparse optical flow, RANSAC, original appearance/color checks and template recovery | Compared directly with OpenCV CSRT and MIL |
| Distance estimation | Depth Anything V2 Metric Outdoor Small | Not evaluated: no ground-truth depth or distance data |
| Obstacle checks/control | Geometric corridor checks and destination steering | Not run: this benchmark cannot issue aircraft commands |

The current tracker receives an image and a rectangle, without a semantic object
mask. Its tracked points can belong to foreground objects within that rectangle.
Tracking confidence measures appearance consistency, not the probability that
the selected object is a building.

CSRT and MIL are standard box-initialized single-object tracking baselines:
[OpenCV CSRT](https://docs.opencv.org/4.11.0/d7/d8f/classcv_1_1legacy_1_1TrackerCSRT.html),
[OpenCV MIL](https://docs.opencv.org/4.13.0/d0/d26/classcv_1_1TrackerMIL.html).
They also do not independently validate the destination's semantic identity.

## Measurements

Run on the local Mac CPU with OpenCV 4.11.0, NumPy 2.0.2, Python 3.9.6, one OpenCV
thread and seed 42. Each condition contains 60 frames at 448 × 252 pixels and was
run three times for each tracker. Repeats share the same images; they are not
independent flight recordings. Initialization is excluded from accuracy/update
timing, with initialization time recorded separately. No tracker receives later
ground-truth boxes or automatic ground-truth resets.

Nine procedural conditions cover translation, camera pan, scale change, partial
occlusion, full occlusion/reappearance, image-edge exit/re-entry, moving foreground
texture, look-alike distractors and illumination change. Two additional controls
apply known affine transformations to repository still photographs of a car and
a facade. Those photo controls are generated sequences, not real videos.

| Tracker | Procedural mean IoU ↑ | Photo-control mean IoU ↑ | Procedural center within 20 px ↑ | Procedural update p50 / p95 ↓ |
|---|---:|---:|---:|---:|
| Current | 0.962 | 0.953 | 91.6% | 2.33 / 5.62 ms |
| CSRT | 0.675 | 0.915 | 77.0% | 20.19 / 21.77 ms |
| MIL | 0.832 | 0.880 | 87.5% | 16.02 / 17.96 ms |

IoU measures overlap between the predicted and known target rectangles; one is a
perfect match. Missing predictions on visible frames count as zero, including in
the center precision denominator. Partial occlusion retains the full known target
rectangle; image-edge rectangles are clipped consistently for all trackers.

There are 1,593 procedural updates and 354 photo-control updates per tracker,
5,841 scored updates across the three trackers. Image color conversion is timed;
video decoding, resizing, report writing, VLM inference, depth, communications and
flight control are excluded. These are **Mac tracker-only measurements**, not
Jetson performance or end-to-end command latency. The artificial textures and
bounded transforms favor some algorithms; this is not a standard public benchmark
or an evaluation of the strongest available learned tracker.

## The failure relevant to the tree/building report

The `foreground_texture_drift` condition holds a broad low-texture rectangle
stationary while a textured foreground patch inside it moves 48 pixels. The known
destination rectangle stays fixed throughout.

| Tracker | Final center error, three repeats | Center within 20 px | Mean IoU |
|---|---|---:|---:|
| Current | 46.86 / 46.86 / 46.86 px | 42.4% | 0.840 |
| CSRT | 45.68 / 45.68 / 45.68 px | 42.4% | 0.726 |
| MIL | 47.01 / 46.00 / 48.00 px | 41.8% | 0.846 |

All three followed the foreground rather than keeping the stationary destination
center. The current tracker continued reporting `tracking` and ended with an
appearance confidence of 0.736. That is a wrong center even though its broad box
still overlaps the destination substantially. Mean IoU alone would hide much of
this steering problem.

![Controlled tracking comparison](artifacts/tracker-comparison-2026-11-17/comparison.png)

This demonstrates a possible failure mechanism, not the cause of the user's
unrecorded real run. An incorrect initial Gemma box, foreground capture, and a
correct destination lying behind a tree remain distinct possibilities.

## Occlusion behavior

Across 96 fully unobservable procedural frames per tracker, the current tracker
and CSRT emitted no boxes; MIL emitted a box on every frame. This metric means
"reported a box while the target was unobservable," not proof of an identity
switch. A tracker predicting through occlusion needs an additional validity gate
before its output can support motion.

The current tracker recovered to IoU ≥ 0.5 in all six post-absence episodes,
median delay two frames. MIL recovered in all six with median delay 4.5 frames;
CSRT did not recover within the tested episode windows. These recovery figures
test tracker state only: the navigation engine's recovery deadline, freshness
checks and command leases are not exercised here.

## Where BoT-SORT fits

BoT-SORT associates recurring detector results using motion and optional
appearance features. A single VLA box does not provide the subsequent detections
needed for continued visual localization. Its appropriate comparison would be
VLA target selection + a detector + BoT-SORT, including detector latency and
detector failures. See the [Ultralytics tracker API](https://docs.ultralytics.com/reference/trackers/bot_sort/).

The detector must cover the intended destination categories. Standard COCO
weights do not include building or outdoor-tree classes in their
[class list](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml).
The current report has not evaluated a detector/BoT-SORT pipeline.

## Reproduce

The production environment and `requirements.txt` were not changed. CSRT was
loaded from an isolated temporary OpenCV contrib installation:

```sh
.venv/bin/python -m pip install --target /private/tmp/vla-tracker-benchmark-deps \
  --no-deps opencv-contrib-python-headless==4.11.0.86

PYTHONPATH=/private/tmp/vla-tracker-benchmark-deps .venv/bin/python scripts/compare_trackers.py \
  --synthetic --frames 60 --trackers current csrt mil --seed 42 --repeats 3 --threads 1 \
  --output /tmp/tracker-procedural-report

PYTHONPATH=/private/tmp/vla-tracker-benchmark-deps .venv/bin/python scripts/compare_trackers.py \
  --photos --frames 60 --trackers current csrt mil --seed 42 --repeats 3 --threads 1 \
  --output /tmp/tracker-photo-report
```

Use `--video clip.mp4 --annotations boxes.json` for a real recorded clip. The JSON
contains `{"boxes": [[left,top,right,bottom], null, ...]}`, one normalized box per
video frame. Null explicitly means fully absent/occluded, never unannotated. The
first frame must have a box. Default loading is bounded to 600 frames and width
448. All tracker adapters receive the same decoded/resized frames.

The raw [procedural report](artifacts/tracker-comparison-2026-11-17/summary.json)
and [photo-control report](artifacts/tracker-comparison-2026-11-17/photo-controls/summary.json)
contain per-run results and environment metadata. Their accompanying CSV and
`frames.jsonl` files retain every scored failure, predicted box and confidence.

The next evidence needed is an annotated recording of the actual building/tree
scene, plus the exact initial grounding image/box. That separates target-selection
accuracy from tracking drift and supports a real comparison of detector-assisted
or mask-based tracking.
