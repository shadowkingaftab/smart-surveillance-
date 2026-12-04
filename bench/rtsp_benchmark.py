"""Phase 2 measurement harness — bench/rtsp_benchmark.py

Phase 2 build plan §Step 8 implementation.

Replays a recorded video file (or a live RTSP feed) through the full pipeline,
measures per-stage latency (p50/p95), FPS, dropped-frame count, and runs
detection-quality evaluation against a hand-annotated validation set.

Usage
-----
  # Benchmark a video file against the edge_node.yaml config:
  python -m bench.rtsp_benchmark --video path/to/clip.mp4

  # Live RTSP:
  python -m bench.rtsp_benchmark --rtsp rtsp://user:pass@host/stream

  # With a validation annotation file (JSON, see format below):
  python -m bench.rtsp_benchmark --video clip.mp4 --annotations clip_gt.json

  # Dump results to a file (JSON):
  python -m bench.rtsp_benchmark --video clip.mp4 --output baseline_report.json

Annotation file format
----------------------
A JSON array of frame-level ground-truth objects:

  [
    {
      "frame_index": 0,
      "detections": [
        {"label": "person", "bbox": {"x_min": 10, "y_min": 20, "x_max": 100, "y_max": 200}}
      ]
    },
    ...
  ]

Gates
-----
Gates are NOT hardcoded here.  Run this script once to produce a baseline
report, commit the baseline numbers, then set the gates in bench/gates.yaml
(created automatically on first run) as:

  gate = baseline_value  ×  gate_margin_factor

The CI wrapper (bench/ci_check.py) reads bench/gates.yaml and fails the build
if any metric breaches its gate.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Ensure the project root is on sys.path when run as `python bench/rtsp_benchmark.py`.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.config_loader import load_config
from edge.ai_inference.detector import YoloDetector
from edge.ai_inference.tracker import ByteTracker
from edge.ai_inference.activity_analyzer import ActivityAnalyzer
from edge.ai_inference.serializer import FrameSerializer
from common.models_schema import DetectionCategory

logger = logging.getLogger("bench.rtsp_benchmark")


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def _percentile(data: list[float], pct: float) -> float:
    if not data:
        return 0.0
    s = sorted(data)
    idx = int(len(s) * pct / 100)
    return s[min(idx, len(s) - 1)]


def _iou(a: dict, b: dict) -> float:
    ix1 = max(a["x_min"], b["x_min"])
    iy1 = max(a["y_min"], b["y_min"])
    ix2 = min(a["x_max"], b["x_max"])
    iy2 = min(a["y_max"], b["y_max"])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a["x_max"] - a["x_min"]) * (a["y_max"] - a["y_min"])
    area_b = (b["x_max"] - b["x_min"]) * (b["y_max"] - b["y_min"])
    return inter / (area_a + area_b - inter)


# ---------------------------------------------------------------------------
# Detection quality evaluation
# ---------------------------------------------------------------------------

def evaluate_detections(
    pred_detections: list[Any],
    gt_frames: dict[int, list[dict]],
    iou_thresh: float = 0.5,
) -> dict[str, float]:
    """Compute person recall and precision over all annotated frames.

    Returns:
        {
          "person_recall":    fraction of GT persons matched,
          "person_precision": fraction of predicted persons that match GT,
          "frames_evaluated": int,
        }
    """
    tp = fn = fp = 0
    for frame_idx, gt_boxes in gt_frames.items():
        gt_persons = [b for b in gt_boxes if b.get("label") == "person"]
        if frame_idx >= len(pred_detections):
            fn += len(gt_persons)
            continue
        pred_persons = [
            {"x_min": d.bbox.x_min, "y_min": d.bbox.y_min,
             "x_max": d.bbox.x_max, "y_max": d.bbox.y_max}
            for d in pred_detections[frame_idx]
            if d.category == DetectionCategory.PERSON
        ]
        matched_gt: set[int] = set()
        matched_pred: set[int] = set()
        for pi, pred in enumerate(pred_persons):
            for gi, gt in enumerate(gt_persons):
                if gi in matched_gt:
                    continue
                if _iou(pred, gt) >= iou_thresh:
                    matched_gt.add(gi)
                    matched_pred.add(pi)
                    tp += 1
                    break
        fn += len(gt_persons) - len(matched_gt)
        fp += len(pred_persons) - len(matched_pred)

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    return {
        "person_recall": recall,
        "person_precision": precision,
        "true_positives": tp,
        "false_negatives": fn,
        "false_positives": fp,
        "frames_evaluated": len(gt_frames),
    }


# ---------------------------------------------------------------------------
# Main benchmark loop
# ---------------------------------------------------------------------------

def run_benchmark(
    source: str | int,
    config: dict,
    *,
    annotations_path: Path | None = None,
    max_frames: int | None = None,
    warmup_frames: int = 30,
) -> dict:
    """Run the full pipeline on *source* and return a measurement report."""
    inf_cfg = config.get("inference", {})
    track_cfg = config.get("tracking", {})
    act_cfg = config.get("activity", {})

    # Build components (no queue — benchmark measures, doesn't publish)
    detector = YoloDetector(
        inf_cfg["yolo_onnx_model"],
        input_size=inf_cfg.get("input_size", 640),
        confidence_threshold=inf_cfg.get("confidence_threshold", 0.35),
        iou_threshold=inf_cfg.get("iou_threshold", 0.45),
        output_format=inf_cfg.get("output_format", "auto"),
        class_names={int(k): v for k, v in inf_cfg.get("coco_class_override", {}).items()} or None,
        providers=inf_cfg.get("providers"),
    )
    tracker = ByteTracker(
        max_age=track_cfg.get("max_age_frames", 30),
        min_hits=track_cfg.get("min_hits", 3),
        iou_threshold=track_cfg.get("iou_threshold", 0.3),
    )
    pose_model = inf_cfg.get("pose_onnx_model")
    analyzer = ActivityAnalyzer(
        pose_model,
        pose_input_width=act_cfg.get("pose_input_width", 192),
        pose_input_height=act_cfg.get("pose_input_height", 256),
        max_crops_per_frame=act_cfg.get("max_pose_crops_per_frame", 5),
        pose_budget_ms=act_cfg.get("pose_budget_ms", 20.0),
        providers=inf_cfg.get("providers"),
    )

    # Load annotations if provided
    gt_frames: dict[int, list[dict]] = {}
    if annotations_path and annotations_path.is_file():
        with annotations_path.open() as f:
            ann_data = json.load(f)
        for entry in ann_data:
            gt_frames[entry["frame_index"]] = entry.get("detections", [])
        logger.info("Loaded %d annotated frames from %s", len(gt_frames), annotations_path)

    # Open source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")

    # Timing accumulators (excluding warmup)
    detector_ms_list: list[float] = []
    tracker_ms_list: list[float] = []
    pose_ms_list: list[float] = []
    total_ms_list: list[float] = []
    frame_timestamps: list[float] = []
    all_detections: list[list[Any]] = []

    frame_index = 0
    logger.info("Starting benchmark on source=%s (warmup=%d frames)", source, warmup_frames)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_frames and frame_index >= max_frames + warmup_frames:
                break

            t_total = time.perf_counter()

            # Detect
            t0 = time.perf_counter()
            detections = detector.infer(frame)
            det_ms = (time.perf_counter() - t0) * 1000.0

            # Track
            t0 = time.perf_counter()
            tracked = tracker.update(detections, frame_index=frame_index)
            trk_ms = (time.perf_counter() - t0) * 1000.0

            # Pose
            t0 = time.perf_counter()
            persons = [d for d in tracked if d.category == DetectionCategory.PERSON]
            poses = analyzer.analyze(frame, persons)
            pose_ms = (time.perf_counter() - t0) * 1000.0

            total_ms = (time.perf_counter() - t_total) * 1000.0

            if frame_index >= warmup_frames:
                detector_ms_list.append(det_ms)
                tracker_ms_list.append(trk_ms)
                pose_ms_list.append(pose_ms)
                total_ms_list.append(total_ms)
                frame_timestamps.append(time.time())
                all_detections.append(tracked)

            if frame_index % 100 == 0:
                logger.info(
                    "frame %d  det=%.1f ms  trk=%.1f ms  pose=%.1f ms  total=%.1f ms",
                    frame_index, det_ms, trk_ms, pose_ms, total_ms,
                )

            frame_index += 1
    finally:
        cap.release()

    n = len(total_ms_list)
    if n == 0:
        raise RuntimeError("No frames processed after warmup. Source may be too short.")

    # Compute FPS from elapsed wall-clock time
    elapsed_wall = frame_timestamps[-1] - frame_timestamps[0] if len(frame_timestamps) > 1 else 0
    actual_fps = (n - 1) / elapsed_wall if elapsed_wall > 0 else 0.0

    # Detection quality
    quality: dict = {}
    if gt_frames:
        quality = evaluate_detections(all_detections, gt_frames)

    report: dict = {
        "frames_measured": n,
        "actual_fps": round(actual_fps, 2),
        "stages": {
            "detector": {
                "p50_ms": round(_percentile(detector_ms_list, 50), 2),
                "p95_ms": round(_percentile(detector_ms_list, 95), 2),
                "max_ms": round(max(detector_ms_list), 2),
            },
            "tracker": {
                "p50_ms": round(_percentile(tracker_ms_list, 50), 2),
                "p95_ms": round(_percentile(tracker_ms_list, 95), 2),
                "max_ms": round(max(tracker_ms_list), 2),
            },
            "pose": {
                "p50_ms": round(_percentile(pose_ms_list, 50), 2),
                "p95_ms": round(_percentile(pose_ms_list, 95), 2),
                "max_ms": round(max(pose_ms_list), 2),
            },
            "total": {
                "p50_ms": round(_percentile(total_ms_list, 50), 2),
                "p95_ms": round(_percentile(total_ms_list, 95), 2),
                "max_ms": round(max(total_ms_list), 2),
            },
        },
        "quality": quality,
    }

    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 2 edge pipeline benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--video", metavar="PATH", help="Path to a recorded video file")
    source_group.add_argument("--rtsp", metavar="URL", help="RTSP stream URL")
    source_group.add_argument("--webcam", metavar="INDEX", type=int, default=None,
                              help="Local webcam device index")
    parser.add_argument(
        "--config", metavar="PATH", default=None,
        help="Path to config file (default: config/edge_node.yaml, then config/config.yaml)",
    )
    parser.add_argument("--annotations", metavar="PATH", default=None,
                        help="Path to frame-level ground-truth JSON file")
    parser.add_argument("--output", metavar="PATH", default=None,
                        help="Write JSON report to this file")
    parser.add_argument("--max-frames", metavar="N", type=int, default=None,
                        help="Stop after N frames (after warmup)")
    parser.add_argument("--warmup", metavar="N", type=int, default=30,
                        help="Warm-up frames excluded from measurements (default: 30)")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main() -> None:
    parser = _build_argparser()
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    # Load config: prefer edge_node.yaml, fall back to config.yaml
    config_path: Path | None = None
    if args.config:
        config_path = Path(args.config)
    else:
        edge_yaml = _PROJECT_ROOT / "config" / "edge_node.yaml"
        config_yaml = _PROJECT_ROOT / "config" / "config.yaml"
        if edge_yaml.is_file():
            config_path = edge_yaml
        elif config_yaml.is_file():
            config_path = config_yaml
        else:
            parser.error("No config file found. Use --config to specify one.")

    config = load_config(config_path)

    # Determine source
    if args.video:
        source: str | int = args.video
    elif args.rtsp:
        source = args.rtsp
    else:
        source = args.webcam  # type: ignore

    ann_path = Path(args.annotations) if args.annotations else None

    report = run_benchmark(
        source,
        config,
        annotations_path=ann_path,
        max_frames=args.max_frames,
        warmup_frames=args.warmup,
    )

    # Pretty-print to stdout
    print(json.dumps(report, indent=2))

    # Write to file
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w") as f:
            json.dump(report, f, indent=2)
        logger.info("Report written to %s", out)

    # Write gates file on first run if it doesn't exist
    gates_path = _PROJECT_ROOT / "bench" / "gates.yaml"
    if not gates_path.is_file():
        _write_initial_gates(report, gates_path)
        logger.info(
            "Gates file created at %s — review and commit these baselines",
            gates_path,
        )


def _write_initial_gates(report: dict, path: Path) -> None:
    """Write an initial gates.yaml from the baseline report.

    Gate = measured p95 × 1.25 (25% margin).  Adjust as needed after review.
    """
    import yaml  # type: ignore
    margin = 1.25
    stages = report.get("stages", {})
    quality = report.get("quality", {})

    gates = {
        "# Gates generated from first baseline run. Review before committing.": None,
        "gate_margin_factor": margin,
        "gates": {
            "total_p95_ms": round(stages.get("total", {}).get("p95_ms", 60) * margin, 1),
            "detector_p95_ms": round(stages.get("detector", {}).get("p95_ms", 25) * margin, 1),
            "tracker_p95_ms": round(stages.get("tracker", {}).get("p95_ms", 2) * margin, 1),
            "pose_p95_ms": round(stages.get("pose", {}).get("p95_ms", 20) * margin, 1),
            "min_fps": round(report.get("actual_fps", 15) * 0.9, 1),
            # Detection quality gates: baseline recall − 2 percentage points.
            "min_person_recall": round(
                max(0.0, quality.get("person_recall", 0.0) - 0.02), 3
            ),
        },
    }
    # Remove comment key (not valid yaml key)
    gates.pop("# Gates generated from first baseline run. Review before committing.", None)
    path.write_text(
        "# Gates generated from first baseline run. Review before committing.\n"
        "# gate = measured_baseline × gate_margin_factor\n"
        + yaml.dump(gates, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
