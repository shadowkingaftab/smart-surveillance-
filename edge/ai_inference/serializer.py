"""FrameMetadata serializer and local queue publisher.

Phase 2 build plan §Step 6 implementation.

Assembles ``FrameMetadata`` strictly from ``common/models_schema.py`` — no new
fields are invented here.  Extensions must go through the schema so backend
validation stays intact.

Supported queue backends:
  none      — log-only (useful for testing)
  redis     — publish to a Redis Stream (requires ``redis`` package)
  zeromq    — publish to a ZeroMQ PUSH socket (requires ``pyzmq`` package)

Both backends are optional.  Missing packages degrade to the "none" backend
with a warning logged at construction time, so the pipeline can run without
a broker installed.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import numpy as np

from common.models_schema import DetectionBox, FrameMetadata, PoseLandmarks

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Queue backend abstractions
# ---------------------------------------------------------------------------

class _BasePublisher:
    def publish(self, payload: str) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass


class _NullPublisher(_BasePublisher):
    def publish(self, payload: str) -> None:
        logger.debug("FrameMetadata (null backend): %s…", payload[:120])


class _RedisPublisher(_BasePublisher):
    def __init__(self, redis_url: str, stream_name: str) -> None:
        try:
            import redis as redis_lib  # type: ignore
        except ImportError:
            raise RuntimeError(
                "redis package not installed. Run: pip install redis"
            )
        self._client = redis_lib.from_url(redis_url, decode_responses=True)
        self._stream = stream_name
        logger.info("RedisPublisher: connected to %s stream=%s", redis_url, stream_name)

    def publish(self, payload: str) -> None:
        try:
            self._client.xadd(self._stream, {"data": payload})
        except Exception:
            logger.exception("RedisPublisher: xadd failed")

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass


class _ZmqPublisher(_BasePublisher):
    def __init__(self, endpoint: str) -> None:
        try:
            import zmq  # type: ignore
        except ImportError:
            raise RuntimeError(
                "pyzmq package not installed. Run: pip install pyzmq"
            )
        self._ctx = zmq.Context()
        self._socket = self._ctx.socket(zmq.PUSH)
        self._socket.connect(endpoint)
        logger.info("ZmqPublisher: connected to %s", endpoint)

    def publish(self, payload: str) -> None:
        try:
            self._socket.send_string(payload, flags=1)  # NOBLOCK
        except Exception:
            logger.exception("ZmqPublisher: send failed")

    def close(self) -> None:
        try:
            self._socket.close()
            self._ctx.term()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Serializer
# ---------------------------------------------------------------------------

class FrameSerializer:
    """Builds ``FrameMetadata`` from raw pipeline outputs and publishes it.

    Args:
        edge_node_id:        Node identifier from config.
        backend:             "none" | "redis" | "zeromq".
        redis_url:           Required when backend == "redis".
        redis_stream:        Stream name when backend == "redis".
        zeromq_endpoint:     ZeroMQ PUSH endpoint when backend == "zeromq".
        in_process_maxsize:  Depth of the Python-side publish queue (back-pressure
                             buffer between inference threads and the network
                             send thread).  Oldest items dropped when full.
    """

    def __init__(
        self,
        edge_node_id: str,
        *,
        backend: str = "none",
        redis_url: str = "redis://localhost:6379",
        redis_stream: str = "frame_metadata",
        zeromq_endpoint: str = "tcp://localhost:5555",
        in_process_maxsize: int = 256,
    ) -> None:
        self.edge_node_id = edge_node_id
        self._publisher: _BasePublisher

        try:
            if backend == "redis":
                self._publisher = _RedisPublisher(redis_url, redis_stream)
            elif backend == "zeromq":
                self._publisher = _ZmqPublisher(zeromq_endpoint)
            else:
                if backend != "none":
                    logger.warning("Unknown queue backend %r — using null publisher", backend)
                self._publisher = _NullPublisher()
        except RuntimeError as exc:
            logger.warning("Queue backend %r unavailable (%s) — using null publisher", backend, exc)
            self._publisher = _NullPublisher()

        # In-process publish queue with oldest-drop semantics.
        self._publish_queue: queue.Queue[str] = queue.Queue(maxsize=in_process_maxsize)
        self._stop = threading.Event()
        self._send_thread = threading.Thread(
            target=self._send_loop, name="serializer-send", daemon=True
        )
        self._send_thread.start()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_and_publish(
        self,
        *,
        camera_id: str,
        frame: np.ndarray,
        detections: list[DetectionBox],
        poses: list[PoseLandmarks],
        fps: float,
        inference_latency_ms: float,
        captured_at: float | None = None,
    ) -> FrameMetadata:
        """Assemble a ``FrameMetadata`` object and enqueue it for publishing.

        Returns the assembled object so the caller can pass it to downstream
        in-process consumers (e.g. the camera worker log line, threat scorer).
        """
        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        metadata = FrameMetadata(
            frame_id=str(uuid4()),
            edge_node_id=self.edge_node_id,
            camera_id=camera_id,
            timestamp=(
                datetime.fromtimestamp(captured_at, timezone.utc)
                if captured_at is not None
                else datetime.now(timezone.utc)
            ),
            resolution={"width": w, "height": h},
            fps=fps,
            inference_latency_ms=inference_latency_ms,
            detections=detections,
            poses=poses,
        )
        serialized = metadata.model_dump_json()
        serialization_ms = (time.perf_counter() - t0) * 1000.0
        logger.debug(
            "serializer camera=%s frame=%s detections=%d poses=%d "
            "serialization_ms=%.2f payload_bytes=%d",
            camera_id, metadata.frame_id, len(detections), len(poses),
            serialization_ms, len(serialized),
        )
        self._enqueue(serialized)
        return metadata

    def close(self) -> None:
        self._stop.set()
        if self._send_thread.is_alive():
            self._send_thread.join(timeout=5.0)
        self._publisher.close()

    def __enter__(self) -> "FrameSerializer":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _enqueue(self, payload: str) -> None:
        """Push payload; drop oldest if the queue is full."""
        while True:
            try:
                self._publish_queue.put_nowait(payload)
                return
            except queue.Full:
                try:
                    self._publish_queue.get_nowait()
                except queue.Empty:
                    pass

    def _send_loop(self) -> None:
        while not self._stop.is_set():
            try:
                payload = self._publish_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            self._publisher.publish(payload)
