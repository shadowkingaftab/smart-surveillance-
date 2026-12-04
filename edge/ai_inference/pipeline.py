"""Full edge inference pipeline: ingest → detect → track → pose → serialize.

Phase 2 build plan §Step 7 implementation.

Threading model (from the plan):
  ingestion thread (decode)
      └─ inference thread  (detector → tracker → pose → serializer)
              └─ serialization send thread (publisher)

The buffer holds at most N frames; when inference lags, the OLDEST frames are
dropped (never the newest) so output latency stays bounded.

A Prometheus-compatible ``/metrics`` HTTP endpoint is exposed on the edge node
when ``metrics_enabled=True`` (default port 9100).

Per-stage time budgets are enforced with warnings — the pipeline never kills a
stage mid-execution, but it logs when a budget is exceeded so the benchmark
harness can capture the data.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Sequence
from uuid import uuid4

import numpy as np

from common.models_schema import DetectionCategory, DetectionBox, FrameMetadata, PoseLandmarks
from edge.ai_inference.activity_analyzer import ActivityAnalyzer
from edge.ai_inference.detector import YoloDetector
from edge.ai_inference.ingest import IngestWorker
from edge.ai_inference.serializer import FrameSerializer
from edge.ai_inference.tracker import ByteTracker

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-stage budget defaults (ms) — replaced by measured baselines after Step 8
# ---------------------------------------------------------------------------
@dataclass
class StageBudgets:
    decode_letterbox_ms: float = 10.0
    detector_ms: float = 25.0
    tracker_ms: float = 2.0
    pose_ms: float = 20.0
    serializer_ms: float = 2.0
    total_target_ms: float = 60.0


# ---------------------------------------------------------------------------
# Per-camera metrics (exported via /metrics)
# ---------------------------------------------------------------------------
@dataclass
class CameraMetrics:
    camera_id: str
    # Latency accumulators (ms)
    detector_latency_ms: list[float] = field(default_factory=list)
    tracker_latency_ms: list[float] = field(default_factory=list)
    pose_latency_ms: list[float] = field(default_factory=list)
    serializer_latency_ms: list[float] = field(default_factory=list)
    total_latency_ms: list[float] = field(default_factory=list)
    # Frame counters
    frames_processed: int = 0
    frames_dropped: int = 0
    pose_stale_count: int = 0
    # Rolling FPS
    fps_window: list[float] = field(default_factory=list)
    # Budget breaches
    budget_breaches: int = 0

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    _window: int = 300  # keep last N samples for percentile calculation

    def record(
        self,
        *,
        detector_ms: float,
        tracker_ms: float,
        pose_ms: float,
        serializer_ms: float,
        total_ms: float,
        fps: float,
        pose_stale: int,
        budget_breach: bool,
    ) -> None:
        with self._lock:
            def _push(lst: list[float], val: float) -> None:
                lst.append(val)
                if len(lst) > self._window:
                    lst.pop(0)

            _push(self.detector_latency_ms, detector_ms)
            _push(self.tracker_latency_ms, tracker_ms)
            _push(self.pose_latency_ms, pose_ms)
            _push(self.serializer_latency_ms, serializer_ms)
            _push(self.total_latency_ms, total_ms)
            _push(self.fps_window, fps)
            self.frames_processed += 1
            self.pose_stale_count += pose_stale
            if budget_breach:
                self.budget_breaches += 1

    def p95(self, latencies: list[float]) -> float:
        if not latencies:
            return 0.0
        s = sorted(latencies)
        idx = int(len(s) * 0.95)
        return s[min(idx, len(s) - 1)]

    def to_prometheus(self) -> str:
        """Render this camera's metrics in Prometheus text format."""
        with self._lock:
            cam = self.camera_id
            lines = [
                f'edge_detector_latency_ms{{camera="{cam}",quantile="0.95"}} {self.p95(self.detector_latency_ms):.2f}',
                f'edge_tracker_latency_ms{{camera="{cam}",quantile="0.95"}} {self.p95(self.tracker_latency_ms):.2f}',
                f'edge_pose_latency_ms{{camera="{cam}",quantile="0.95"}} {self.p95(self.pose_latency_ms):.2f}',
                f'edge_serializer_latency_ms{{camera="{cam}",quantile="0.95"}} {self.p95(self.serializer_latency_ms):.2f}',
                f'edge_total_latency_ms{{camera="{cam}",quantile="0.95"}} {self.p95(self.total_latency_ms):.2f}',
                f'edge_fps{{camera="{cam}"}} {(sum(self.fps_window)/len(self.fps_window) if self.fps_window else 0):.2f}',
                f'edge_frames_processed_total{{camera="{cam}"}} {self.frames_processed}',
                f'edge_pose_stale_total{{camera="{cam}"}} {self.pose_stale_count}',
                f'edge_budget_breaches_total{{camera="{cam}"}} {self.budget_breaches}',
            ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Per-camera inference worker
# ---------------------------------------------------------------------------

class CameraInferenceWorker:
    """Consumes frames from one ``IngestWorker`` and runs the full pipeline.

    Shared resources (detector, tracker config, pose model) are passed in;
    each camera has its own ``ByteTracker`` and ``ActivityAnalyzer`` instance
    so their internal state never mixes.
    """

    def __init__(
        self,
        camera_id: str,
        ingest: IngestWorker,
        detector: YoloDetector,
        tracker: ByteTracker,
        activity_analyzer: ActivityAnalyzer,
        serializer: FrameSerializer,
        *,
        budgets: StageBudgets | None = None,
        reid_encoder: object | None = None,  # optional ReIdEncoder
    ) -> None:
        self.camera_id = camera_id
        self.ingest = ingest
        self.detector = detector
        self.tracker = tracker
        self.activity_analyzer = activity_analyzer
        self.serializer = serializer
        self.budgets = budgets or StageBudgets()
        self.reid_encoder = reid_encoder
        self.metrics = CameraMetrics(camera_id=camera_id)

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_captured_at: float | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name=f"inference-{self.camera_id}", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float | None = 5.0) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout)

    def _run(self) -> None:
        frame_index = 0
        while not self._stop.is_set():
            captured = self.ingest.get_latest()
            if captured is None:
                self._stop.wait(0.01)
                continue

            captured_at, frame = captured.captured_at, captured.frame
            fps = (
                1.0 / (captured_at - self._last_captured_at)
                if self._last_captured_at and captured_at > self._last_captured_at
                else 0.0
            )
            self._last_captured_at = captured_at
            frame_index += 1

            t_frame_start = time.perf_counter()

            # --- Stage: Detect ---
            t0 = time.perf_counter()
            try:
                detections = self.detector.infer(frame)
            except Exception:
                logger.exception("Detector failed for camera %s", self.camera_id)
                continue
            detector_ms = (time.perf_counter() - t0) * 1000.0
            if detector_ms > self.budgets.detector_ms:
                logger.debug(
                    "camera=%s detector budget %.1f ms exceeded (%.1f ms)",
                    self.camera_id, self.budgets.detector_ms, detector_ms,
                )

            # --- Optional: Re-ID embedding ---
            if self.reid_encoder is not None:
                detections = [
                    det.model_copy(update={
                        "appearance_embedding": self.reid_encoder.encode(frame, det)
                    }) if det.category == DetectionCategory.PERSON else det
                    for det in detections
                ]

            # --- Stage: Track ---
            t0 = time.perf_counter()
            tracked = self.tracker.update(detections, frame_index=frame_index)
            tracker_ms = (time.perf_counter() - t0) * 1000.0

            # --- Stage: Pose (crop scheduler + budget guard) ---
            t0 = time.perf_counter()
            persons = [d for d in tracked if d.category == DetectionCategory.PERSON]
            poses = self.activity_analyzer.analyze(frame, persons)
            pose_ms = (time.perf_counter() - t0) * 1000.0

            pose_stale = sum(
                1 for p in poses if p.activity_primitive == "pose_stale"
            )

            # --- Stage: Serialize + publish ---
            t0 = time.perf_counter()
            try:
                metadata = self.serializer.build_and_publish(
                    camera_id=self.camera_id,
                    frame=frame,
                    detections=tracked,
                    poses=poses,
                    fps=fps,
                    inference_latency_ms=(time.perf_counter() - t_frame_start) * 1000.0,
                    captured_at=captured_at,
                )
            except Exception:
                logger.exception("Serializer failed for camera %s", self.camera_id)
                continue
            serializer_ms = (time.perf_counter() - t0) * 1000.0

            total_ms = (time.perf_counter() - t_frame_start) * 1000.0
            budget_breach = total_ms > self.budgets.total_target_ms

            self.metrics.record(
                detector_ms=detector_ms,
                tracker_ms=tracker_ms,
                pose_ms=pose_ms,
                serializer_ms=serializer_ms,
                total_ms=total_ms,
                fps=fps,
                pose_stale=pose_stale,
                budget_breach=budget_breach,
            )
            # Also track ingest drop counter in metrics.
            self.metrics.frames_dropped = self.ingest.metrics.dropped_frames

            logger.info(
                "camera=%s det=%d tracked=%d poses=%d fps=%.1f "
                "total_ms=%.1f%s",
                self.camera_id,
                len(detections),
                len([d for d in tracked if d.local_track_id is not None]),
                len(poses),
                fps,
                total_ms,
                " [BUDGET]" if budget_breach else "",
            )


# ---------------------------------------------------------------------------
# Metrics HTTP endpoint
# ---------------------------------------------------------------------------

def _start_metrics_server(
    workers: list[CameraInferenceWorker],
    ingest_workers: list[IngestWorker],
    host: str = "0.0.0.0",
    port: int = 9100,
) -> threading.Thread:
    """Serve Prometheus-format metrics on ``/metrics`` in a daemon thread."""
    import http.server
    import socketserver

    def build_response() -> str:
        lines: list[str] = ["# HELP edge_* Edge node pipeline metrics"]
        for worker in workers:
            lines.append(worker.metrics.to_prometheus())
        for ingest in ingest_workers:
            cam = ingest.camera_id
            lines.append(f'edge_ingest_dropped_total{{camera="{cam}"}} {ingest.metrics.dropped_frames}')
            lines.append(f'edge_ingest_reconnects_total{{camera="{cam}"}} {ingest.metrics.reconnect_count}')
            lines.append(f'edge_ingest_total_frames{{camera="{cam}"}} {ingest.metrics.total_frames}')
        return "\n".join(lines) + "\n"

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass  # suppress noisy access logs

        def do_GET(self) -> None:
            if self.path != "/metrics":
                self.send_response(404)
                self.end_headers()
                return
            body = build_response().encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = socketserver.TCPServer((host, port), _Handler)
    server.allow_reuse_address = True

    def _serve() -> None:
        logger.info("Metrics server listening on %s:%d/metrics", host, port)
        server.serve_forever()

    t = threading.Thread(target=_serve, name="metrics-server", daemon=True)
    t.start()
    return t


# ---------------------------------------------------------------------------
# Convenience: build a full pipeline from config dicts
# ---------------------------------------------------------------------------

def build_pipeline_from_config(config: dict) -> dict:
    """Instantiate all pipeline components from loaded config dicts.

    Returns a dict with keys:
      ingest_workers    — list[IngestWorker]
      inference_workers — list[CameraInferenceWorker]
      serializer        — FrameSerializer
      metrics_thread    — threading.Thread | None
    """
    from edge.ai_inference.detector import YoloDetector
    from edge.ai_inference.activity_analyzer import ActivityAnalyzer
    from edge.ai_inference.tracker import ByteTracker
    from edge.ai_inference.serializer import FrameSerializer

    edge_cfg = config.get("edge", {})
    inf_cfg = config.get("inference", {})
    track_cfg = config.get("tracking", {})
    act_cfg = config.get("activity", {})
    budget_cfg = config.get("budgets", {})
    queue_cfg = config.get("queue", {})
    metrics_cfg = config.get("metrics", {})

    node_id = edge_cfg.get("node_id", "edge-01")

    # Detector (shared across cameras — ONNX Runtime sessions are thread-safe
    # for inference when using separate run() calls)
    detector = YoloDetector(
        inf_cfg["yolo_onnx_model"],
        input_size=inf_cfg.get("input_size", 640),
        confidence_threshold=inf_cfg.get("confidence_threshold", 0.35),
        iou_threshold=inf_cfg.get("iou_threshold", 0.45),
        output_format=inf_cfg.get("output_format", "auto"),
        class_names={int(k): v for k, v in inf_cfg.get("coco_class_override", {}).items()} or None,
        providers=inf_cfg.get("providers"),
    )

    # Optional Re-ID encoder
    reid_model = inf_cfg.get("reid_onnx_model")
    reid_encoder = None
    if reid_model:
        try:
            from edge.ai_inference.reid_encoder import ReIdEncoder  # type: ignore
            reid_encoder = ReIdEncoder(reid_model, providers=inf_cfg.get("providers"))
        except Exception:
            logger.warning("Re-ID encoder unavailable — skipping appearance embedding")

    # Serializer (shared — thread-safe publish queue inside)
    serializer = FrameSerializer(
        node_id,
        backend=queue_cfg.get("backend", "none"),
        redis_url=queue_cfg.get("redis_url", "redis://localhost:6379"),
        redis_stream=queue_cfg.get("redis_stream", "frame_metadata"),
        zeromq_endpoint=queue_cfg.get("zeromq_endpoint", "tcp://localhost:5555"),
        in_process_maxsize=queue_cfg.get("in_process_maxsize", 256),
    )

    budgets = StageBudgets(
        decode_letterbox_ms=budget_cfg.get("decode_letterbox_ms", 10.0),
        detector_ms=budget_cfg.get("detector_ms", 25.0),
        tracker_ms=budget_cfg.get("tracker_ms", 2.0),
        pose_ms=budget_cfg.get("pose_ms", 20.0),
        serializer_ms=budget_cfg.get("serializer_ms", 2.0),
        total_target_ms=budget_cfg.get("total_target_ms", 60.0),
    )

    ingest_workers: list[IngestWorker] = []
    inference_workers: list[CameraInferenceWorker] = []

    for cam_cfg in config.get("cameras", []):
        cam_id = cam_cfg["id"]
        source = cam_cfg["source"]
        fallbacks = cam_cfg.get("fallback_sources", [])
        sources = [source, *fallbacks]

        ingest = IngestWorker(
            cam_id,
            sources,
            buffer_size=edge_cfg.get("frame_buffer_size", 4),
            reconnect_delay=edge_cfg.get("reconnect_delay_seconds", 2.0),
        )

        tracker = ByteTracker(
            max_age=track_cfg.get("max_age_frames", 30),
            min_hits=track_cfg.get("min_hits", 3),
            iou_threshold=track_cfg.get("iou_threshold", 0.3),
        )

        pose_model = inf_cfg.get("pose_onnx_model")
        activity_analyzer = ActivityAnalyzer(
            pose_model,
            pose_input_width=act_cfg.get("pose_input_width", 192),
            pose_input_height=act_cfg.get("pose_input_height", 256),
            max_crops_per_frame=act_cfg.get("max_pose_crops_per_frame", 5),
            pose_budget_ms=act_cfg.get("pose_budget_ms", 20.0),
            providers=inf_cfg.get("providers"),
        )

        worker = CameraInferenceWorker(
            cam_id, ingest, detector, tracker, activity_analyzer, serializer,
            budgets=budgets, reid_encoder=reid_encoder,
        )

        ingest_workers.append(ingest)
        inference_workers.append(worker)

    metrics_thread = None
    if metrics_cfg.get("enabled", True):
        metrics_thread = _start_metrics_server(
            inference_workers,
            ingest_workers,
            host=metrics_cfg.get("host", "0.0.0.0"),
            port=metrics_cfg.get("port", 9100),
        )

    return {
        "ingest_workers": ingest_workers,
        "inference_workers": inference_workers,
        "serializer": serializer,
        "metrics_thread": metrics_thread,
    }


# ---------------------------------------------------------------------------
# Backward-compatibility shim for camera_worker.py and main.py (Phase 1)
# ---------------------------------------------------------------------------

class EdgeInferencePipeline:
    """Thin compatibility wrapper for Phase 1 callers (camera_worker.py).

    Phase 1 callers create this class and call ``.process(frame, camera_id)``.
    It delegates to ``YoloDetector`` and ``ActivityAnalyzer`` directly.
    Use the Phase 2 ``CameraInferenceWorker`` for new code.
    """

    def __init__(
        self,
        detector: "YoloDetector",
        activity_analyzer: "ActivityAnalyzer",
        edge_node_id: str,
        reid_encoder: object | None = None,
    ) -> None:
        import time as _time
        from datetime import datetime as _datetime, timezone as _tz
        from uuid import uuid4 as _uuid4
        self.detector = detector
        self.activity_analyzer = activity_analyzer
        self.edge_node_id = edge_node_id
        self.reid_encoder = reid_encoder
        self._last_ts_ms: int = 0
        self._time = _time
        self._datetime = _datetime
        self._tz = _tz
        self._uuid4 = _uuid4

    def process(
        self,
        frame: "np.ndarray",
        camera_id: str,
        *,
        fps: float = 0.0,
        timestamp_ms: int | None = None,
        captured_at: float | None = None,
    ) -> "FrameMetadata":
        import time as _time
        if timestamp_ms is None:
            timestamp_ms = max(self._last_ts_ms + 1, _time.monotonic_ns() // 1_000_000)
        if timestamp_ms <= self._last_ts_ms:
            timestamp_ms = self._last_ts_ms + 1
        self._last_ts_ms = timestamp_ms

        started = _time.perf_counter()
        detections = self.detector.infer(frame)
        # ActivityAnalyzer Phase 2 API: analyze(frame, person_detections)
        from common.models_schema import DetectionCategory
        persons = [d for d in detections if d.category == DetectionCategory.PERSON]
        try:
            poses = self.activity_analyzer.analyze(frame, persons)
        except TypeError:
            # Phase 1 analyzer (MediaPipe) only takes frame + timestamp_ms
            poses = self.activity_analyzer.analyze(frame, timestamp_ms)  # type: ignore

        h, w = frame.shape[:2]
        return FrameMetadata(
            frame_id=str(self._uuid4()),
            edge_node_id=self.edge_node_id,
            camera_id=camera_id,
            timestamp=(
                self._datetime.fromtimestamp(captured_at, self._tz.utc)
                if captured_at is not None
                else self._datetime.now(self._tz.utc)
            ),
            resolution={"width": w, "height": h},
            fps=fps,
            inference_latency_ms=(_time.perf_counter() - started) * 1000,
            detections=detections,
            poses=poses,
        )

    def close(self) -> None:
        try:
            self.activity_analyzer.close()  # type: ignore
        except AttributeError:
            pass

    def __enter__(self) -> "EdgeInferencePipeline":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
