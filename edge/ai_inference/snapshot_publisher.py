"""Push the latest frame of each camera to the central service as a JPEG still.

The operations screen asks the central API for `/cameras/{id}/snapshot.jpg`, but
that service holds no camera handles: cameras live in the edge process. So the
edge downscales the frame it just read and POSTs it, throttled per camera.
"""

from __future__ import annotations

import logging
import threading
import urllib.error
import urllib.request
from urllib.parse import quote

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class SnapshotPublisher:
    def __init__(self, *, base_url: str, token: str | None, interval_seconds: float = 1.0,
                 max_width: int = 960, jpeg_quality: int = 70,
                 timeout_seconds: float = 2.0) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("Snapshot base URL must use HTTP or HTTPS")
        if interval_seconds <= 0 or max_width <= 0:
            raise ValueError("Snapshot interval and width must be positive")
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.interval_seconds = interval_seconds
        self.max_width = max_width
        self.jpeg_quality = int(min(95, max(30, jpeg_quality)))
        self.timeout_seconds = timeout_seconds
        self._last_sent: dict[str, float] = {}
        self._lock = threading.Lock()
        self._warned = False

    @classmethod
    def from_config(cls, config: dict[str, object], token: str | None) -> SnapshotPublisher | None:
        settings = dict(((config.get("edge") or {}).get("snapshot_publish")) or {})
        if not settings.get("enabled"):
            return None
        base_url = str(settings.get("central_api_url") or "").strip()
        if not base_url:
            return None
        if not token:
            logger.warning(
                "Snapshot publishing is enabled but the API token is not set; stills stay off")
            return None
        return cls(
            base_url=base_url, token=token,
            interval_seconds=float(settings.get("interval_seconds", 1.0)),
            max_width=int(settings.get("max_width", 960)),
            jpeg_quality=int(settings.get("jpeg_quality", 70)),
        )

    def publish(self, camera_id: str, frame: np.ndarray, captured_at: float) -> bool:
        """Send one still if this camera is due. Never raises into the capture loop."""
        if frame is None or frame.size == 0:
            return False
        with self._lock:
            previous = self._last_sent.get(camera_id)
            if previous is not None and captured_at - previous < self.interval_seconds:
                return False
            self._last_sent[camera_id] = captured_at

        try:
            encoded = self._encode(frame)
        except cv2.error as error:
            logger.warning("Could not encode a still for camera %s: %s", camera_id, error)
            return False
        if encoded is None:
            return False
        return self._post(camera_id, encoded)

    def _encode(self, frame: np.ndarray) -> bytes | None:
        height, width = frame.shape[:2]
        if width > self.max_width:
            scale = self.max_width / float(width)
            frame = cv2.resize(frame, (self.max_width, max(1, int(round(height * scale)))),
                               interpolation=cv2.INTER_AREA)
        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        return buffer.tobytes() if ok else None

    def _post(self, camera_id: str, payload: bytes) -> bool:
        request = urllib.request.Request(
            f"{self.base_url}/cameras/{quote(camera_id, safe='')}/snapshot",
            data=payload,
            headers={"Content-Type": "image/jpeg", "Authorization": f"Bearer {self.token}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                return 200 <= response.status < 300
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            if not self._warned:
                logger.warning("Snapshot delivery to %s failed: %s", self.base_url, error)
                self._warned = True
            return False
