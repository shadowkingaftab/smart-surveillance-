"""RTMPose ONNX top-down pose engine and deterministic activity classifier.

Phase 2 build plan §Step 5 implementation.

Design:
- One ``onnxruntime.InferenceSession`` for RTMPose-tiny (256 × 192 input).
- Crop scheduler: per frame, processes at most K person crops ordered by
  priority (new tracks first, then tracks flagged suspicious).
- Budget guard: if K crops collectively exceed ``pose_budget_ms``, reduce K
  and mark skipped tracks ``pose_stale``.
- Activity classification is DETERMINISTIC rules over keypoint geometry and
  a short time-series buffer — no learned classifier.
- Falls back to a stub (zero keypoints, tag "pose_unavailable") when no ONNX
  model is provided, so the rest of the pipeline can run without a pose model.

Supported activity primitives (Phase 2):
  standing, sitting, crouching, walking, running, arms_raised, pose_stale, pose_unavailable
"""

from __future__ import annotations

import logging
import time
from collections import deque
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from common.models_schema import DetectionBox, KeypointLandmark, PoseLandmarks

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# COCO 17-keypoint names (RTMPose output order)
# ---------------------------------------------------------------------------
_KP_NAMES = (
    "nose",
    "left_eye", "right_eye",
    "left_ear", "right_ear",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
)
_KP_INDEX = {name: idx for idx, name in enumerate(_KP_NAMES)}
NUM_KEYPOINTS = len(_KP_NAMES)

# ---------------------------------------------------------------------------
# History buffer for per-track time-series analysis
# ---------------------------------------------------------------------------
_HISTORY_LEN = 10   # frames kept per track for motion analysis


class _TrackHistory:
    """Rolling per-track keypoint + velocity buffer."""

    def __init__(self) -> None:
        self.hip_y: deque[float] = deque(maxlen=_HISTORY_LEN)
        self.hip_x: deque[float] = deque(maxlen=_HISTORY_LEN)
        self.last_seen_frame: int = -1

    def push(self, hip_x: float, hip_y: float, frame_id: int) -> None:
        self.hip_x.append(hip_x)
        self.hip_y.append(hip_y)
        self.last_seen_frame = frame_id

    @property
    def hip_oscillation(self) -> float:
        """Peak-to-peak vertical hip movement over the history window."""
        if len(self.hip_y) < 2:
            return 0.0
        return float(max(self.hip_y) - min(self.hip_y))

    @property
    def horizontal_velocity(self) -> float:
        """Average frame-to-frame horizontal hip displacement (absolute value)."""
        if len(self.hip_x) < 2:
            return 0.0
        displacements = [abs(self.hip_x[i] - self.hip_x[i - 1]) for i in range(1, len(self.hip_x))]
        return float(sum(displacements) / len(displacements))


# ---------------------------------------------------------------------------
# Preprocessing helpers (shared with detector letterbox style)
# ---------------------------------------------------------------------------

def _letterbox_crop(
    crop: np.ndarray,
    target_w: int,
    target_h: int,
) -> tuple[np.ndarray, float, int, int]:
    """Letterbox-resize a BGR crop to (target_h, target_w)."""
    h, w = crop.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (target_w - new_w) // 2, (target_h - new_h) // 2
    canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    canvas[pad_y: pad_y + new_h, pad_x: pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


def _crop_person(
    frame: np.ndarray,
    bbox: "BoundingBox",  # noqa: F821  (imported above from schema)
    padding: float = 0.15,
) -> np.ndarray:
    """Extract a padded person crop from *frame*."""
    h, w = frame.shape[:2]
    bx1, by1, bx2, by2 = bbox.x_min, bbox.y_min, bbox.x_max, bbox.y_max
    bw, bh = bx2 - bx1, by2 - by1
    px, py = bw * padding, bh * padding
    x1 = max(0, int(bx1 - px))
    y1 = max(0, int(by1 - py))
    x2 = min(w, int(bx2 + px))
    y2 = min(h, int(by2 + py))
    return frame[y1:y2, x1:x2]


# ---------------------------------------------------------------------------
# Deterministic activity rules
# ---------------------------------------------------------------------------

def _classify_activity(
    kps: list[KeypointLandmark],
    history: _TrackHistory,
) -> str:
    """Return an activity primitive from keypoint geometry and motion history.

    Rules (Phase 2):
      arms_raised   — wrist(s) above shoulder(s) with sufficient visibility
      running       — high horizontal velocity AND notable hip oscillation
      walking       — moderate horizontal velocity
      crouching     — knee angle (hip-knee-ankle) sharply bent AND hips low
      sitting        — hip y close to knee y AND knee angle moderate
      standing      — default upright posture
    """
    idx = _KP_INDEX
    vis_ok = 0.3  # minimum keypoint visibility to trust it

    def kp(name: str) -> KeypointLandmark | None:
        i = idx.get(name)
        if i is None or i >= len(kps):
            return None
        point = kps[i]
        return point if point.visibility >= vis_ok else None

    # --- arms_raised ---
    lw, rw = kp("left_wrist"), kp("right_wrist")
    ls, rs = kp("left_shoulder"), kp("right_shoulder")
    if lw and ls and rw and rs:
        if lw.y < ls.y or rw.y < rs.y:
            return "arms_raised"

    # --- motion-based: walking / running ---
    horiz_v = history.horizontal_velocity
    osc = history.hip_oscillation
    if horiz_v > 0.04 and osc > 0.02:
        return "running"
    if horiz_v > 0.015:
        return "walking"

    # --- posture-based: crouching / sitting / standing ---
    lh, rh = kp("left_hip"), kp("right_hip")
    lk, rk = kp("left_knee"), kp("right_knee")
    la, ra = kp("left_ankle"), kp("right_ankle")

    if all(x is not None for x in (lh, lk, la)):
        assert lh and lk and la
        # Knee angle in image-y space (smaller = more bent)
        thigh_v = (lk.y - lh.y)
        shin_v = (la.y - lk.y)
        # Hip-to-knee drop normalised by person height proxy
        hip_knee_drop = lk.y - lh.y
        # Crouching: hips very close to knees (compressed posture)
        if 0 < hip_knee_drop < 0.08 and thigh_v < 0.08:
            return "crouching"
        # Sitting: hips and knees at similar y, shins nearly horizontal
        if abs(lh.y - lk.y) < 0.12 and abs(shin_v) < 0.05:
            return "sitting"

    return "standing"


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class ActivityAnalyzer:
    """Top-down RTMPose ONNX pose engine with deterministic activity classification.

    Args:
        model_path:          Path to RTMPose-tiny ONNX file, or ``None`` to run
                             in stub mode (zero keypoints, tag "pose_unavailable").
        pose_input_width:    Model input width in pixels (default: 192).
        pose_input_height:   Model input height in pixels (default: 256).
        max_crops_per_frame: Crop scheduler budget K (default: 5).
        pose_budget_ms:      Per-frame wall-clock budget for all pose crops
                             combined.  If exceeded, remaining crops are skipped
                             and tagged "pose_stale".
        providers:           ONNX Runtime execution providers.
        history_ttl_frames:  Frames of inactivity before a track's history is
                             discarded (default: 60).
    """

    def __init__(
        self,
        model_path: str | Path | None,
        *,
        pose_input_width: int = 192,
        pose_input_height: int = 256,
        max_crops_per_frame: int = 5,
        pose_budget_ms: float = 20.0,
        providers: list[str] | None = None,
        history_ttl_frames: int = 60,
    ) -> None:
        self.pose_input_width = pose_input_width
        self.pose_input_height = pose_input_height
        self.max_crops_per_frame = max_crops_per_frame
        self.pose_budget_ms = pose_budget_ms
        self.history_ttl_frames = history_ttl_frames

        self._session = None
        self._input_name: str | None = None

        if model_path is not None:
            path = Path(model_path)
            if not path.is_file():
                raise FileNotFoundError(f"RTMPose ONNX model not found: {path}")
            import onnxruntime as ort
            _providers = providers or ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(str(path), providers=_providers)
            self._input_name = self._session.get_inputs()[0].name
            logger.info("ActivityAnalyzer: loaded RTMPose from %s", path)
        else:
            logger.warning("ActivityAnalyzer: no model_path given — running in stub mode")

        # Per-track history: track_id → _TrackHistory
        self._history: dict[int, _TrackHistory] = {}
        self._frame_id: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(
        self,
        frame: np.ndarray,
        person_detections: Sequence[DetectionBox],
        *,
        suspicious_track_ids: set[int] | None = None,
    ) -> list[PoseLandmarks]:
        """Run pose estimation on person crops and classify activity.

        Args:
            frame:                BGR HxWx3 image.
            person_detections:    ``DetectionBox`` objects with category PERSON.
                                  Only those with a ``local_track_id`` are
                                  eligible for the history-based motion rules.
            suspicious_track_ids: Track IDs currently flagged as suspicious;
                                  they are prioritised in the crop scheduler.

        Returns:
            One ``PoseLandmarks`` per processed detection, plus one stub entry
            with tag "pose_stale" for each detection skipped by the budget guard.
        """
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be a non-empty HxWx3 BGR image")

        self._frame_id += 1
        self._evict_stale_history()

        persons = [d for d in person_detections if d.category.value == "person"]
        if not persons:
            return []

        # Prioritise: suspicious tracks → tracks without history (new) → rest.
        flag_ids = suspicious_track_ids or set()

        def priority(det: DetectionBox) -> int:
            tid = det.local_track_id
            if tid in flag_ids:
                return 0
            if tid is None or tid not in self._history:
                return 1
            return 2

        ordered = sorted(persons, key=priority)
        to_process = ordered[: self.max_crops_per_frame]
        to_skip = ordered[self.max_crops_per_frame:]

        results: list[PoseLandmarks] = []
        budget_start = time.perf_counter()

        for det in to_process:
            # Check cumulative budget before each crop.
            elapsed_ms = (time.perf_counter() - budget_start) * 1000.0
            if elapsed_ms >= self.pose_budget_ms:
                logger.debug(
                    "ActivityAnalyzer: budget %.1f ms exceeded after %.1f ms — "
                    "marking remaining tracks pose_stale",
                    self.pose_budget_ms, elapsed_ms,
                )
                to_skip.append(det)
                continue

            poses = self._run_pose(frame, det)
            results.extend(poses)

        # Stale entries for budget-skipped detections.
        for det in to_skip:
            results.append(PoseLandmarks(
                person_track_id=det.local_track_id,
                landmarks=[],
                activity_primitive="pose_stale",
            ))

        return results

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _run_pose(
        self,
        frame: np.ndarray,
        det: DetectionBox,
    ) -> list[PoseLandmarks]:
        """Extract keypoints for one person crop and classify activity."""
        track_id = det.local_track_id

        if self._session is None:
            # Stub mode.
            return [PoseLandmarks(
                person_track_id=track_id,
                landmarks=[],
                activity_primitive="pose_unavailable",
            )]

        crop = _crop_person(frame, det.bbox)
        if crop.size == 0:
            return []

        canvas, scale, pad_x, pad_y = _letterbox_crop(
            crop, self.pose_input_width, self.pose_input_height
        )
        # BGR → RGB, normalise, HWC → CHW, add batch dim.
        tensor = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))[None]  # (1, 3, H, W)

        try:
            outputs = self._session.run(None, {self._input_name: tensor})
        except Exception:
            logger.exception("ActivityAnalyzer: ORT inference failed for track %s", track_id)
            return []

        keypoints = self._decode_keypoints(outputs, scale, pad_x, pad_y, crop, frame, det)
        if not keypoints:
            return []

        # Update history.
        history = self._get_history(track_id)
        lh = next((k for k in keypoints if k.name == "left_hip"), None)
        rh = next((k for k in keypoints if k.name == "right_hip"), None)
        if lh and rh:
            hip_x = (lh.x + rh.x) / 2.0
            hip_y = (lh.y + rh.y) / 2.0
            history.push(hip_x, hip_y, self._frame_id)

        activity = _classify_activity(keypoints, history)

        return [PoseLandmarks(
            person_track_id=track_id,
            landmarks=keypoints,
            activity_primitive=activity,
        )]

    def _decode_keypoints(
        self,
        outputs: list[np.ndarray],
        scale: float,
        pad_x: int,
        pad_y: int,
        crop: np.ndarray,
        frame: np.ndarray,
        det: DetectionBox,
    ) -> list[KeypointLandmark]:
        """Decode RTMPose output into ``KeypointLandmark`` objects in frame coords.

        RTMPose outputs: (1, K, 3) where last dim is [x_in_crop, y_in_crop, score]
        or (1, K, 2) + separate score tensor — handle both.
        """
        raw = np.asarray(outputs[0])
        raw = raw.squeeze(0)  # (K, 2 or 3)

        if raw.ndim == 1:
            raw = raw[np.newaxis, :]

        num_kps = min(raw.shape[0], NUM_KEYPOINTS)
        scores: np.ndarray | None = None
        if raw.shape[-1] == 3:
            scores = raw[:, 2]
        elif len(outputs) > 1:
            scores = np.asarray(outputs[1]).squeeze()

        crop_h, crop_w = crop.shape[:2]
        # Offset of the crop within the full frame.
        bx1 = int(det.bbox.x_min)
        by1 = int(det.bbox.y_min)

        frame_h, frame_w = frame.shape[:2]
        keypoints: list[KeypointLandmark] = []

        for i in range(num_kps):
            # Model x/y are in the letterboxed canvas space.
            cx, cy = float(raw[i, 0]), float(raw[i, 1])
            vis = float(scores[i]) if scores is not None else 1.0

            # Remove letterbox padding and undo scale to get crop coords.
            crop_x = (cx - pad_x) / scale
            crop_y = (cy - pad_y) / scale

            # Add crop offset to get full-frame pixel coords.
            frame_x = (bx1 + crop_x) / frame_w
            frame_y = (by1 + crop_y) / frame_h

            keypoints.append(KeypointLandmark(
                landmark_id=i,
                name=_KP_NAMES[i] if i < len(_KP_NAMES) else f"kp_{i}",
                x=float(np.clip(frame_x, 0.0, 1.0)),
                y=float(np.clip(frame_y, 0.0, 1.0)),
                z=0.0,
                visibility=float(np.clip(vis, 0.0, 1.0)),
            ))

        return keypoints

    def _get_history(self, track_id: int | None) -> _TrackHistory:
        if track_id is None:
            return _TrackHistory()
        if track_id not in self._history:
            self._history[track_id] = _TrackHistory()
        return self._history[track_id]

    def _evict_stale_history(self) -> None:
        stale_cutoff = self._frame_id - self.history_ttl_frames
        stale = [tid for tid, h in self._history.items() if h.last_seen_frame < stale_cutoff]
        for tid in stale:
            del self._history[tid]
