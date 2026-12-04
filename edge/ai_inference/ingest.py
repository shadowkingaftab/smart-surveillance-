"""RTSP ingestion worker — thread-safe frame buffer with reconnect and drop policy.

One ``IngestWorker`` per camera source.  It runs a dedicated capture thread,
pushes decoded frames into a bounded ``queue.Queue``, and enforces the
oldest-frame-drop policy so the inference thread always sees the freshest data.

Design constraints (from Phase 2 build plan):
- Decode on a dedicated thread; never block it.
- When the buffer is full, drop the OLDEST frame (not the newest) and
  increment the ``dropped_frames`` counter that is exported in metrics.
- Reconnect with exponential back-off (cap at 60 s) on stream loss.
- Expose a ``/metrics``-compatible counter for dropped frames and reconnects.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import NamedTuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_BACKOFF_BASE: float = 1.0    # seconds for the first reconnect attempt
_BACKOFF_MAX: float = 60.0    # cap
_BACKOFF_FACTOR: float = 2.0  # exponential multiplier


class CapturedFrame(NamedTuple):
    """A single decoded camera frame together with its wall-clock capture time."""
    captured_at: float    # time.time() at the moment the frame was read
    frame: np.ndarray     # HxWx3 BGR image


@dataclass
class IngestMetrics:
    """Counters updated by the ingest worker; read by the metrics exporter."""
    dropped_frames: int = 0
    reconnect_count: int = 0
    total_frames: int = 0
    # Timestamps
    last_frame_at: float = field(default=0.0)
    last_reconnect_at: float = field(default=0.0)


class IngestWorker:
    """Captures frames from an RTSP (or any OpenCV-compatible) source.

    Args:
        camera_id:       Unique identifier used in log messages and metrics.
        sources:         Ordered list of URIs / device indices.  On failure the
                         worker cycles through them in order.
        buffer_size:     Maximum frames held before oldest-drop triggers.
        reconnect_delay: Initial reconnect back-off in seconds.
    """

    def __init__(
        self,
        camera_id: str,
        sources: list[str | int],
        *,
        buffer_size: int = 4,
        reconnect_delay: float = 2.0,
    ) -> None:
        if not sources:
            raise ValueError("At least one camera source is required")
        if buffer_size < 1:
            raise ValueError("buffer_size must be >= 1")
        if reconnect_delay <= 0:
            raise ValueError("reconnect_delay must be > 0")

        self.camera_id = camera_id
        self.sources = list(sources)
        self.buffer_size = buffer_size
        self.reconnect_delay = reconnect_delay

        self.metrics = IngestMetrics()
        # Non-blocking queue; we manage the drop policy ourselves.
        self._queue: queue.Queue[CapturedFrame] = queue.Queue(maxsize=buffer_size)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the background capture thread."""
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name=f"ingest-{self.camera_id}",
            daemon=True,
        )
        self._thread.start()
        logger.info("IngestWorker[%s] started — sources: %s", self.camera_id, self.sources)

    def stop(self, timeout: float | None = 5.0) -> None:
        """Signal the capture thread to stop and wait for it."""
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout)
        logger.info(
            "IngestWorker[%s] stopped — total_frames=%d dropped=%d reconnects=%d",
            self.camera_id,
            self.metrics.total_frames,
            self.metrics.dropped_frames,
            self.metrics.reconnect_count,
        )

    def get(self, timeout: float = 1.0) -> CapturedFrame | None:
        """Block until a frame is available or *timeout* seconds have elapsed."""
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def get_latest(self) -> CapturedFrame | None:
        """Drain the queue and return only the most recent frame, discarding stale ones."""
        latest: CapturedFrame | None = None
        discarded = 0
        while True:
            try:
                frame = self._queue.get_nowait()
                if latest is not None:
                    # Discard the frame we were about to keep — newer one arrived.
                    discarded += 1
                latest = frame
            except queue.Empty:
                break
        # These discards are caused by the consumer draining; don't count them
        # as "dropped" (which tracks produce-side overflow).
        return latest

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    def __enter__(self) -> "IngestWorker":
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _put_frame(self, frame: CapturedFrame) -> None:
        """Push *frame* into the queue; drop the OLDEST entry if full."""
        while True:
            try:
                self._queue.put_nowait(frame)
                return
            except queue.Full:
                # Drop the oldest frame to make room for the newest.
                try:
                    self._queue.get_nowait()
                    self.metrics.dropped_frames += 1
                except queue.Empty:
                    pass  # race: another consumer drained it; retry put

    def _capture_loop(self) -> None:
        source_index = 0
        backoff = self.reconnect_delay

        while not self._stop.is_set():
            source = self.sources[source_index]
            cap = cv2.VideoCapture(source)

            if not cap.isOpened():
                cap.release()
                logger.warning(
                    "IngestWorker[%s] cannot open source %s — retrying in %.1f s",
                    self.camera_id, source, backoff,
                )
                self.metrics.reconnect_count += 1
                self.metrics.last_reconnect_at = time.time()
                self._stop.wait(backoff)
                backoff = min(backoff * _BACKOFF_FACTOR, _BACKOFF_MAX)
                source_index = (source_index + 1) % len(self.sources)
                continue

            # Successfully opened — reset back-off.
            backoff = self.reconnect_delay
            logger.info("IngestWorker[%s] connected to source %s", self.camera_id, source)

            try:
                while not self._stop.is_set():
                    ok, raw_frame = cap.read()
                    if not ok:
                        logger.warning(
                            "IngestWorker[%s] read failed on source %s — reconnecting",
                            self.camera_id, source,
                        )
                        source_index = (source_index + 1) % len(self.sources)
                        self.metrics.reconnect_count += 1
                        self.metrics.last_reconnect_at = time.time()
                        break

                    captured_at = time.time()
                    self.metrics.total_frames += 1
                    self.metrics.last_frame_at = captured_at
                    self._put_frame(CapturedFrame(captured_at=captured_at, frame=raw_frame))
            finally:
                cap.release()

            # Only pause before retry on single-source setups to avoid busy-loop.
            if not self._stop.is_set() and len(self.sources) == 1:
                self._stop.wait(backoff)
                backoff = min(backoff * _BACKOFF_FACTOR, _BACKOFF_MAX)
