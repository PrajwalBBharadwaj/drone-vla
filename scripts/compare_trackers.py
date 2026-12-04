#!/usr/bin/env python3
"""Offline, box-initialized tracking comparison; never opens a flight-control socket.

Examples:
  .venv/bin/python scripts/compare_trackers.py --synthetic --output /tmp/tracker-report
  .venv/bin/python scripts/compare_trackers.py --video clip.mp4 --annotations boxes.json --output /tmp/clip-report

Annotations are {"boxes": [[left,top,right,bottom], null, ...]}. Boxes are normalized
to each complete video frame. Null means fully absent/occluded, not unannotated.
The first frame must have a box. No tracker receives later ground-truth boxes.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from numbers import Real
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from navigation_perception import FeatureTracker, TrackingLost


def validated_box(box):
    if box is None:
        return None
    if (not isinstance(box, (list, tuple)) or len(box) != 4
            or any(not isinstance(value, Real) or isinstance(value, (bool, np.bool_))
                   or not math.isfinite(value) for value in box)):
        raise ValueError("A box must contain four finite normalized numbers")
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError("Boxes must be ordered normalized left/top/right/bottom coordinates")
    return tuple(float(value) for value in box)


def pixel_box(box, width, height):
    x1, y1, x2, y2 = validated_box(box)
    left, top = math.floor(x1*width), math.floor(y1*height)
    right, bottom = math.ceil(x2*width), math.ceil(y2*height)
    return left, top, right-left, bottom-top


def normalized_box(xywh, width, height):
    if len(xywh) != 4 or not all(math.isfinite(float(value)) for value in xywh):
        return None
    x, y, w, h = (float(value) for value in xywh)
    if w <= 0 or h <= 0:
        return None
    clipped = max(0., x/width), max(0., y/height), min(1., (x+w)/width), min(1., (y+h)/height)
    if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
        return None
    return clipped


def overlap(a, b):
    if a is None or b is None:
        return 0.0
    intersection = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    area_a, area_b = (a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1])
    return intersection/(area_a+area_b-intersection) if area_a+area_b > intersection else 0.0


def center_error(a, b, width, height):
    if a is None or b is None:
        return None
    return math.hypot(((a[0]+a[2])-(b[0]+b[2]))*width/2,
                      ((a[1]+a[3])-(b[1]+b[3]))*height/2)


def constructor(name):
    symbol = {"csrt": "TrackerCSRT_create", "mil": "TrackerMIL_create"}[name]
    factory = getattr(cv2, symbol, None)
    if factory is None and hasattr(cv2, "legacy"):
        factory = getattr(cv2.legacy, symbol, None)
    return factory


def available_trackers():
    return ["current"] + [name for name in ("csrt", "mil") if constructor(name) is not None]


class CurrentTracker:
    def __init__(self):
        self.tracker = FeatureTracker()

    def start(self, frame, box):
        self.tracker.start(frame, box)

    def update(self, frame):
        box = self.tracker.update(frame)
        return box, self.tracker.confidence, self.tracker.last_status


class OpenCvTracker:
    def __init__(self, name):
        factory = constructor(name)
        if factory is None:
            raise ValueError(f"{name} is unavailable in this OpenCV build")
        self.tracker = factory()

    def start(self, frame, box):
        image = cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR)
        result = self.tracker.init(image, pixel_box(box, frame.width, frame.height))
        # Several OpenCV tracker bindings return None on successful initialization.
        if result is False:
            raise ValueError("OpenCV tracker rejected its initial box")

    def update(self, frame):
        image = cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR)
        found, xywh = self.tracker.update(image)
        box = normalized_box(xywh, frame.width, frame.height) if found else None
        return box, None, "tracking" if box is not None else "unconfirmed"


def recovery_episodes(records):
    """First correct IoU>=.5 observation after each fully absent interval.

    A failure is retained as null, not dropped from the recovery success count.
    Episodes are independent across runs and stop at the next absence.
    """
    episodes = []
    grouped = {}
    for row in records:
        grouped.setdefault(row.get("run_id", "run"), []).append(row)
    for rows in grouped.values():
        pending_absence = False
        i = 0
        while i < len(rows):
            if not rows[i]["target_visible"]:
                pending_absence = True
                i += 1
                continue
            if pending_absence:
                start = i
                while i < len(rows) and rows[i]["target_visible"]:
                    i += 1
                recovered = next((row["frame_index"]-rows[start]["frame_index"] for row in rows[start:i]
                                  if row["iou"] >= .5), None)
                episodes.append(recovered)
                pending_absence = False
            else:
                i += 1
    return episodes


def summarize(records):
    visible = [row for row in records if row["target_visible"]]
    absent = [row for row in records if not row["target_visible"]]
    reported_visible = [row for row in visible if row["predicted_box"] is not None]
    latency = [row["latency_ms"] for row in records if row.get("update_attempted", True)]
    recovery = recovery_episodes(records)
    recovered = [value for value in recovery if value is not None]
    fraction = lambda count, denominator: count/denominator if denominator else None
    return dict(
        updates=len(records), visible_updates=len(visible), absent_updates=len(absent),
        mean_iou_visible=float(np.mean([row["iou"] for row in visible])) if visible else None,
        success_iou50_visible=fraction(sum(row["iou"] >= .5 for row in visible), len(visible)),
        center_precision20_visible=fraction(sum(row["center_error_px"] is not None and row["center_error_px"] <= 20 for row in visible), len(visible)),
        center_precision20_reported=fraction(sum(row["center_error_px"] <= 20 for row in reported_visible), len(reported_visible)),
        center_error_px_median_reported=float(np.median([row["center_error_px"] for row in reported_visible])) if reported_visible else None,
        availability=fraction(sum(row["predicted_box"] is not None for row in records), len(records)),
        visible_availability=fraction(len(reported_visible), len(visible)),
        false_positive_absent=fraction(sum(row["predicted_box"] is not None for row in absent), len(absent)),
        latency_ms_p50=float(np.percentile(latency, 50)) if latency else None,
        latency_ms_p95=float(np.percentile(latency, 95)) if latency else None,
        recovery_episodes=len(recovery), recovered_episodes=len(recovered),
        failed_recovery_episodes=len(recovery)-len(recovered),
        recovery_frames_median=float(np.median(recovered)) if recovered else None,
    )


def evaluate(sequence, name, repeat=0, seed=42):
    if len(sequence.frames) < 2 or len(sequence.frames) != len(sequence.boxes):
        raise ValueError("Each sequence requires at least two frames and exactly one annotation per frame")
    initial_box = validated_box(sequence.boxes[0])
    if initial_box is None:
        raise ValueError("The first frame must identify the initial target")
    size = sequence.frames[0].size
    if any(frame.size != size for frame in sequence.frames):
        raise ValueError("Frame dimensions must remain constant within a sequence")
    boxes = [validated_box(value) for value in sequence.boxes]
    cv2.setRNGSeed(seed+repeat)
    started = time.perf_counter_ns()
    initial_error = None
    tracker = None
    try:
        tracker = CurrentTracker() if name == "current" else OpenCvTracker(name)
        tracker.start(sequence.frames[0], initial_box)
    except Exception as error:
        initial_error = f"{type(error).__name__}: {error}"[:200]
    init_ms = (time.perf_counter_ns()-started)/1e6
    rows = []
    for index in range(1, len(sequence.frames)):
        frame, gt = sequence.frames[index], boxes[index]
        started = time.perf_counter_ns()
        prediction, confidence, status, failure = None, None, "initialization_failed", initial_error
        if initial_error is None:
            try:
                prediction, confidence, status = tracker.update(frame)
                prediction = validated_box(prediction)
            except TrackingLost as error:
                prediction, confidence = None, None
                status, failure = getattr(error, "status", "unconfirmed"), str(error)[:200]
            except Exception as error:
                prediction, confidence = None, None
                status, failure = "error", f"{type(error).__name__}: {error}"[:200]
        latency_ms = (time.perf_counter_ns()-started)/1e6
        if confidence is not None:
            confidence = float(confidence) if math.isfinite(float(confidence)) else None
        rows.append(dict(run_id=f"{sequence.name}:{repeat}", sequence=sequence.name, tracker=name,
                         repeat=repeat, frame_index=index, target_visible=gt is not None,
                         update_attempted=initial_error is None,
                         ground_truth_box=gt, predicted_box=prediction, confidence=confidence,
                         status=status, error=failure, latency_ms=latency_ms,
                         iou=overlap(prediction, gt) if gt is not None else None,
                         center_error_px=center_error(prediction, gt, *size)))
    metrics = summarize(rows)
    return dict(sequence=sequence.name, tracker=name, repeat=repeat, image_size_px=list(size),
                initialization_ms=init_ms, initialization_error=initial_error,
                metadata=sequence.metadata, metrics=metrics), rows


@dataclass
class VideoSequence:
    name: str
    frames: list
    boxes: list
    metadata: dict


def load_video(path, annotations, max_frames=600, width=448):
    data = json.loads(Path(annotations).read_text())
    labels = data.get("boxes") if isinstance(data, dict) else data
    if not isinstance(labels, list) or len(labels) < 2:
        raise ValueError("Annotations need a boxes list with at least two normalized boxes/null values")
    labels = [validated_box(value) for value in labels]
    if labels[0] is None:
        raise ValueError("The first video frame must have an initial target box")
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        for _ in range(min(max_frames, len(labels))):
            found, image = capture.read()
            if not found:
                raise ValueError("Video ended before the requested annotated frames; check annotation alignment")
            if width and image.shape[1] != width:
                height = max(1, round(image.shape[0]*width/image.shape[1]))
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
    finally:
        capture.release()
    return VideoSequence(Path(path).stem, frames, labels[:len(frames)],
                         dict(kind="annotated_video", path=str(path), annotations=str(annotations),
                              fps=fps if math.isfinite(fps) and fps > 0 else None,
                              frames_truncated=len(labels) > max_frames,
                              note="Null means fully absent/occluded, never missing annotation"))


def write_report(destination, runs, records, settings):
    destination.mkdir(parents=True, exist_ok=True)
    overall = {name: summarize([row for row in records if row["tracker"] == name])
               for name in settings["trackers"]}
    summary = dict(protocol="box_initialized_tracking_v1", settings=settings, overall=overall, runs=runs,
                   limitations=["Tracking only: initial boxes are supplied; Gemma grounding accuracy is not evaluated.",
                                "Depth, obstacle checks, communication, and controller execution are excluded.",
                                "Video decoding/resizing and file writes are excluded from update timing; adapter color conversion is included.",
                                "Synthetic sequences are controlled diagnostics, not real-flight accuracy evidence.",
                                "Single continuous initialization; no ground-truth resets or re-grounding.",
                                "Only tracker state is tested; navigation-engine timeouts and command leases are excluded.",
                                "Recovery delay 0 means correct localization on the first visible frame after a fully absent interval.",
                                "Center precision is measured at the benchmark resolution; initialization frame is excluded.",
                                "Standard tracker confidence is unavailable; current confidence is appearance consistency, not calibrated semantic accuracy."])
    (destination/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    with (destination/"frames.jsonl").open("w") as handle:
        for row in records:
            handle.write(json.dumps(row, allow_nan=False)+"\n")
    flattened = [dict(sequence=row["sequence"], tracker=row["tracker"], repeat=row["repeat"],
                      initialization_ms=row["initialization_ms"], initialization_error=row["initialization_error"],
                      **row["metrics"]) for row in runs]
    if flattened:
        with (destination/"summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(flattened[0]))
            writer.writeheader()
            writer.writerows(flattened)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--photos", action="store_true", help="Controlled affine motion of repository still images; not real video")
    source.add_argument("--video", type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--trackers", nargs="+", choices=("current", "csrt", "mil"))
    parser.add_argument("--frames", type=int, default=60, help="Frames per synthetic sequence (12..600)")
    parser.add_argument("--max-frames", type=int, default=600, help="Maximum annotated video frames loaded (2..6000)")
    parser.add_argument("--width", type=int, default=448, help="Video processing width; normalized annotations preserve FOV")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if (not 2 <= args.frames <= 600 or not 2 <= args.max_frames <= 6000 or not 32 <= args.width <= 1920
            or not 1 <= args.repeats <= 20 or not 1 <= args.threads <= 32 or not 0 <= args.seed < 2**30):
        parser.error("Invalid frame, width, repeat, thread or seed bound")
    if bool(args.video) != bool(args.annotations):
        parser.error("--video and --annotations must be provided together")
    if (args.synthetic or args.photos) and args.frames < 12:
        parser.error("Controlled sequences require --frames between 12 and 600")
    requested = list(dict.fromkeys(args.trackers or available_trackers()))
    missing = [name for name in requested if name not in available_trackers()]
    if missing:
        parser.error("Unavailable trackers: " + ", ".join(missing) + ". CSRT requires an OpenCV contrib build; use a separate benchmark environment.")
    cv2.setNumThreads(args.threads)
    if args.synthetic:
        from scripts.tracker_benchmark_scenes import make_sequences
        sequences = make_sequences(seed=args.seed, frame_count=args.frames)
    elif args.photos:
        from scripts.tracker_benchmark_scenes import make_photo_sequences
        sequences = make_photo_sequences(frame_count=args.frames)
    else:
        sequences = [load_video(args.video, args.annotations, args.max_frames, args.width)]
    runs, records = [], []
    for sequence in sequences:
        for repeat in range(args.repeats):
            for name in requested:
                run, rows = evaluate(sequence, name, repeat, args.seed)
                runs.append(run)
                records.extend(rows)
                score = run["metrics"]["mean_iou_visible"]
                print(f"{sequence.name} {name} repeat={repeat}: mean visible IoU={score:.3f}" if score is not None else f"{sequence.name} {name}: no visible updates", flush=True)
    summary = write_report(args.output, runs, records,
                           dict(trackers=requested, seed=args.seed, repeats=args.repeats, threads=args.threads,
                                opencv=cv2.__version__, numpy=np.__version__, python=platform.python_version(),
                                platform=platform.platform(), synthetic=bool(args.synthetic or args.photos),
                                source="synthetic" if args.synthetic else "photo_affine_control" if args.photos else "annotated_video",
                                frame_count=args.frames if args.synthetic or args.photos else None))
    print(json.dumps(dict(report=str(args.output/"summary.json"), overall=summary["overall"]), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
