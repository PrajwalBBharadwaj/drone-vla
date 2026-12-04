"""Offline benchmark scoring, tracker handoff and video annotation safeguards."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from navigation_perception import TrackingLost
from scripts import compare_trackers as benchmark
from scripts.tracker_benchmark_scenes import make_sequences, make_photo_sequences
from test_target_tracking import box, scene


BOX = (0.25, 0.25, 0.75, 0.75)


def row(index, gt=BOX, prediction=BOX, run="a"):
    return dict(run_id=run, frame_index=index, target_visible=gt is not None,
                ground_truth_box=gt, predicted_box=prediction,
                iou=benchmark.overlap(gt, prediction) if gt is not None else None,
                center_error_px=benchmark.center_error(gt, prediction, 100, 100),
                latency_ms=2.0)


class ScoringTests(unittest.TestCase):
    def test_boxes_accept_numpy_floats_and_pixel_conversion_preserves_source_geometry(self):
        self.assertEqual(benchmark.validated_box(tuple(np.float64(value) for value in BOX)), BOX)
        self.assertEqual(benchmark.pixel_box(BOX, 1920, 1080), (480, 270, 960, 540))
        self.assertEqual(benchmark.normalized_box((-10, 10, 30, 50), 100, 100), (0.0, 0.1, 0.2, 0.6))
        self.assertIsNone(benchmark.normalized_box((110, 0, 20, 10), 100, 100))
        self.assertIsNone(benchmark.normalized_box((0, 0, 0, 20), 100, 100))
        for invalid in ((False, .1, .9, .9), (0, 0, float("nan"), .9), (.8, .1, .2, .9)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                benchmark.validated_box(invalid)

    def test_failed_visible_frames_penalize_overlap_and_precision_while_occlusion_is_separate(self):
        rows = [row(1), row(2, prediction=(0, 0, .1, .1)), row(3, prediction=None), row(4, gt=None)]
        metrics = benchmark.summarize(rows)
        self.assertEqual(metrics["mean_iou_visible"], 1/3)
        self.assertEqual(metrics["success_iou50_visible"], 1/3)
        self.assertEqual(metrics["center_precision20_visible"], 1/3)
        self.assertEqual(metrics["center_precision20_reported"], .5)
        self.assertEqual(metrics["visible_availability"], 2/3)
        self.assertEqual(metrics["availability"], .75)
        self.assertEqual(metrics["false_positive_absent"], 1.0)

    def test_recovery_needs_correct_localization_not_merely_a_reported_box(self):
        wrong = (0, 0, .1, .1)
        rows = [row(1), row(2, gt=None, prediction=None), row(3, gt=None, prediction=None),
                row(4, prediction=wrong), row(5), row(6, gt=None), row(7, prediction=wrong)]
        self.assertEqual(benchmark.recovery_episodes(rows), [1, None])
        metrics = benchmark.summarize(rows)
        self.assertEqual(metrics["recovery_episodes"], 2)
        self.assertEqual(metrics["recovered_episodes"], 1)
        self.assertEqual(metrics["failed_recovery_episodes"], 1)
        self.assertEqual(metrics["recovery_frames_median"], 1)

    def test_recovery_cannot_cross_sequence_boundaries(self):
        rows = [row(1, gt=None, prediction=None, run="first"), row(1, run="second")]
        self.assertEqual(benchmark.recovery_episodes(rows), [])


class AdapterTests(unittest.TestCase):
    def sequence(self):
        return SimpleNamespace(name="fixture", frames=[Image.new("RGB", (100, 100)) for _ in range(3)],
                               boxes=[BOX, BOX, BOX], metadata={})

    def test_current_tracker_retries_after_loss_without_ground_truth_reset(self):
        tracker = Mock()
        tracker.update.side_effect = [TrackingLost("No measurement"), (BOX, .9, "recovered")]
        sequence = self.sequence()
        with patch.object(benchmark, "CurrentTracker", return_value=tracker):
            run, rows = benchmark.evaluate(sequence, "current")
        tracker.start.assert_called_once_with(sequence.frames[0], BOX)
        self.assertEqual(tracker.update.call_count, 2)
        self.assertEqual([record["frame_index"] for record in rows], [1, 2])
        self.assertEqual([record["predicted_box"] for record in rows], [None, BOX])
        self.assertEqual(run["metrics"]["mean_iou_visible"], .5)

    def test_initialization_failure_is_accuracy_failure_without_fabricated_fast_update_timing(self):
        tracker = Mock()
        tracker.start.side_effect = TrackingLost("No initial features")
        with patch.object(benchmark, "CurrentTracker", return_value=tracker):
            run, rows = benchmark.evaluate(self.sequence(), "current")
        tracker.update.assert_not_called()
        self.assertEqual(run["metrics"]["mean_iou_visible"], 0)
        self.assertIsNone(run["metrics"]["latency_ms_p50"])
        self.assertTrue(all(not record["update_attempted"] for record in rows))
        self.assertIn("No initial features", run["initialization_error"])

    def test_standard_tracker_ignores_stale_box_returned_with_failure(self):
        raw = Mock()
        raw.init.return_value = None
        raw.update.return_value = False, (25, 25, 50, 50)
        with patch.object(benchmark, "constructor", return_value=lambda: raw):
            tracker = benchmark.OpenCvTracker("csrt")
        frame = Image.new("RGB", (100, 100))
        tracker.start(frame, BOX)
        prediction, confidence, status = tracker.update(frame)
        self.assertIsNone(prediction)
        self.assertIsNone(confidence)
        self.assertEqual(status, "unconfirmed")
        self.assertEqual(raw.init.call_args.args[1], (25, 25, 50, 50))

    def test_current_tracker_actual_numpy_box_outputs_are_scored(self):
        sequence = SimpleNamespace(name="actual-flow", frames=[scene(176), scene(180), scene(184)],
                                   boxes=[box(176), box(180), box(184)], metadata={})
        run, rows = benchmark.evaluate(sequence, "current")
        self.assertGreater(run["metrics"]["mean_iou_visible"], .95)
        self.assertTrue(all(record["predicted_box"] is not None for record in rows))


class DatasetAndReportTests(unittest.TestCase):
    def test_foreground_stress_moves_pixels_without_moving_destination_ground_truth(self):
        scenes = make_sequences(seed=42, frame_count=12)
        foreground = next(scene for scene in scenes if scene.name == "foreground_texture_drift")
        self.assertEqual(len(foreground.frames), len(foreground.boxes))
        self.assertTrue(all(box == foreground.boxes[0] for box in foreground.boxes))
        first, last = np.asarray(foreground.frames[0]), np.asarray(foreground.frames[-1])
        changed = np.any(first != last, axis=2)
        self.assertTrue(np.any(changed))
        self.assertFalse(np.any(changed[:30]))
        self.assertFalse(np.any(changed[230:]))
        self.assertFalse(np.any(changed[:, :80]))
        self.assertFalse(np.any(changed[:, 360:]))

    def test_absent_intervals_and_controlled_photo_annotations_are_explicit(self):
        scenes = make_sequences(seed=42, frame_count=60)
        for name in ("full_occlusion_reappear", "edge_exit_reenter"):
            scene = next(value for value in scenes if value.name == name)
            self.assertIsNotNone(scene.boxes[0])
            self.assertIsNotNone(scene.boxes[-1])
            self.assertTrue(any(box is None for box in scene.boxes))
        for scene in make_photo_sequences(frame_count=12):
            self.assertTrue(scene.metadata["synthetic"])
            self.assertEqual(scene.metadata["kind"], "photo_affine_control")
            self.assertFalse(scene.metadata["semantics_evaluated"])
            self.assertEqual(len(scene.boxes), 12)
            self.assertNotEqual(scene.boxes[0], scene.boxes[-1])
            for box in scene.boxes:
                self.assertIsNotNone(benchmark.validated_box(box))

    def test_video_ends_before_annotations_is_rejected_instead_of_silently_misaligning(self):
        with tempfile.TemporaryDirectory() as directory:
            annotations = Path(directory)/"labels.json"
            annotations.write_text(json.dumps(dict(boxes=[BOX, BOX, BOX])))
            capture = Mock()
            capture.isOpened.return_value = True
            capture.get.return_value = 30
            capture.read.side_effect = [(True, np.zeros((100, 100, 3), dtype=np.uint8)), (False, None)]
            with patch.object(benchmark.cv2, "VideoCapture", return_value=capture), \
                 self.assertRaisesRegex(ValueError, "annotation alignment"):
                benchmark.load_video("fixture.avi", annotations)
            capture.release.assert_called_once()

    def test_report_keeps_per_frame_failures_and_finite_json(self):
        rows = [dict(row(1), tracker="current", sequence="a", repeat=0)]
        run = dict(sequence="a", tracker="current", repeat=0, initialization_ms=1,
                   initialization_error=None, metrics=benchmark.summarize(rows))
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory)
            summary = benchmark.write_report(destination, [run], rows, dict(trackers=["current"]))
            self.assertEqual(summary["overall"]["current"]["updates"], 1)
            self.assertEqual(json.loads((destination/"summary.json").read_text())["protocol"], "box_initialized_tracking_v1")
            self.assertEqual(json.loads((destination/"frames.jsonl").read_text())["frame_index"], 1)
            self.assertIn("mean_iou_visible", (destination/"summary.csv").read_text())


if __name__ == "__main__":
    unittest.main()
