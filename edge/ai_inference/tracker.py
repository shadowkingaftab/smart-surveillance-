"""ByteTrack-style multi-object tracker for edge camera detections.

This is a pure-Python, deterministic implementation of the core ByteTrack
algorithm (Zhang et al., 2022).  No learned weights.  All state is plain
dataclasses — fully inspectable and unit-testable.

Key design points (Phase 2 build plan §Step 4):
- Assigns a ``local_track_id`` (integer, per-camera, monotonically increasing).
- Maintains per-track state: age (frames since last match), last-seen frame
  index, velocity estimate (pixels/frame in bbox-centre space).
- Tracks that miss more than ``max_age`` frames are closed (removed).
- Two-pass association: high-confidence detections first, then low-confidence
  detections are matched to unconfirmed / recently-lost tracks.

The public interface is ``ByteTracker.update(detections, frame_index)``
which returns the same list of ``DetectionBox`` objects annotated with their
assigned ``local_track_id``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from common.models_schema import BoundingBox, DetectionBox

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal track state
# ---------------------------------------------------------------------------

class TrackState:
    NEW = "new"          # Confirmed fewer than min_hits times
    TRACKED = "tracked"
    LOST = "lost"
    REMOVED = "removed"


@dataclass
class Track:
    track_id: int
    bbox: BoundingBox                   # most recent matched bbox (pixel coords)
    score: float                        # most recent detection confidence
    state: str = TrackState.NEW
    hits: int = 0                       # consecutive successful matches
    age: int = 0                        # frames since last successful match
    frame_id: int = 0                   # last frame where this track was updated

    # Kalman-free velocity: centre displacement (dx, dy) in pixels per frame.
    _prev_centre: tuple[float, float] | None = field(default=None, repr=False)
    velocity: tuple[float, float] = field(default=(0.0, 0.0), repr=False)

    @property
    def centre(self) -> tuple[float, float]:
        return (
            (self.bbox.x_min + self.bbox.x_max) / 2.0,
            (self.bbox.y_min + self.bbox.y_max) / 2.0,
        )

    def predict(self) -> BoundingBox:
        """Return a predicted bbox for the current frame using constant-velocity."""
        dx, dy = self.velocity
        cx = (self.bbox.x_min + self.bbox.x_max) / 2.0 + dx
        cy = (self.bbox.y_min + self.bbox.y_max) / 2.0 + dy
        w = self.bbox.x_max - self.bbox.x_min
        h = self.bbox.y_max - self.bbox.y_min
        return BoundingBox(
            x_min=cx - w / 2, y_min=cy - h / 2,
            x_max=cx + w / 2, y_max=cy + h / 2,
        )

    def update(self, bbox: BoundingBox, score: float, frame_id: int) -> None:
        new_centre = (
            (bbox.x_min + bbox.x_max) / 2.0,
            (bbox.y_min + bbox.y_max) / 2.0,
        )
        if self._prev_centre is not None:
            self.velocity = (
                new_centre[0] - self._prev_centre[0],
                new_centre[1] - self._prev_centre[1],
            )
        self._prev_centre = new_centre
        self.bbox = bbox
        self.score = score
        self.hits += 1
        self.age = 0
        self.frame_id = frame_id
        self.state = TrackState.TRACKED

    def mark_missed(self) -> None:
        self.age += 1
        if self.state == TrackState.TRACKED:
            self.state = TrackState.LOST


# ---------------------------------------------------------------------------
# IoU helpers
# ---------------------------------------------------------------------------

def _iou(a: BoundingBox, b: BoundingBox) -> float:
    ix1, iy1 = max(a.x_min, b.x_min), max(a.y_min, b.y_min)
    ix2, iy2 = min(a.x_max, b.x_max), min(a.y_max, b.y_max)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a.x_max - a.x_min) * (a.y_max - a.y_min)
    area_b = (b.x_max - b.x_min) * (b.y_max - b.y_min)
    return inter / (area_a + area_b - inter)


def _iou_matrix(
    tracks: list[Track],
    detections: list[DetectionBox],
    predict: bool = True,
) -> np.ndarray:
    """Return an [len(tracks) x len(detections)] IoU cost matrix (1 - IoU)."""
    if not tracks or not detections:
        return np.empty((len(tracks), len(detections)), dtype=np.float32)
    cost = np.ones((len(tracks), len(detections)), dtype=np.float32)
    for i, track in enumerate(tracks):
        pred_box = track.predict() if predict else track.bbox
        for j, det in enumerate(detections):
            cost[i, j] = 1.0 - _iou(pred_box, det.bbox)
    return cost


def _greedy_assign(
    cost: np.ndarray, threshold: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Hungarian-lite: greedy matching on a cost matrix.

    Returns (matches, unmatched_track_indices, unmatched_det_indices).
    ``threshold`` is in cost units (1 - IoU), so 0.7 means IoU ≥ 0.3.
    """
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))

    # Use scipy if available for the proper Hungarian solution; otherwise greedy.
    try:
        from scipy.optimize import linear_sum_assignment  # type: ignore
        row_ind, col_ind = linear_sum_assignment(cost)
        matches, unmatched_t, unmatched_d = [], set(range(cost.shape[0])), set(range(cost.shape[1]))
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] <= threshold:
                matches.append((r, c))
                unmatched_t.discard(r)
                unmatched_d.discard(c)
        return matches, list(unmatched_t), list(unmatched_d)
    except ImportError:
        pass

    # Greedy fallback.
    flat = np.argsort(cost.ravel())
    n_t, n_d = cost.shape
    used_t: set[int] = set()
    used_d: set[int] = set()
    matches: list[tuple[int, int]] = []
    for idx in flat:
        r, c = divmod(int(idx), n_d)
        if cost[r, c] > threshold:
            break
        if r not in used_t and c not in used_d:
            matches.append((r, c))
            used_t.add(r)
            used_d.add(c)
    unmatched_t = [i for i in range(n_t) if i not in used_t]
    unmatched_d = [j for j in range(n_d) if j not in used_d]
    return matches, unmatched_t, unmatched_d


# ---------------------------------------------------------------------------
# Public tracker
# ---------------------------------------------------------------------------

class ByteTracker:
    """Per-camera ByteTrack tracker.

    Args:
        max_age:        Frames a track can go unmatched before removal.
        min_hits:       Consecutive matches needed to promote a track to TRACKED.
        iou_threshold:  IoU threshold used for track–detection association.
        high_thresh:    Detections above this score go to the high-confidence pass.
    """

    def __init__(
        self,
        *,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        high_thresh: float = 0.5,
    ) -> None:
        if max_age < 1:
            raise ValueError("max_age must be >= 1")
        if not 0 < iou_threshold < 1:
            raise ValueError("iou_threshold must be in (0, 1)")

        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.high_thresh = high_thresh

        self._tracks: list[Track] = []
        self._next_id: int = 1
        self._frame_id: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        detections: Sequence[DetectionBox],
        frame_index: int | None = None,
    ) -> list[DetectionBox]:
        """Associate detections with existing tracks and return annotated boxes.

        Each returned ``DetectionBox`` has its ``local_track_id`` filled in.
        Detections that could not be associated (genuinely new objects) start
        a new track and are returned with the new ID.
        """
        self._frame_id = frame_index if frame_index is not None else self._frame_id + 1
        dets = list(detections)

        if not dets:
            for track in self._tracks:
                track.mark_missed()
            self._tracks = [t for t in self._tracks if t.age <= self.max_age]
            return []

        # Split into high- and low-confidence detections (ByteTrack two-pass).
        high_dets = [d for d in dets if d.confidence >= self.high_thresh]
        low_dets = [d for d in dets if d.confidence < self.high_thresh]

        active_tracks = [t for t in self._tracks if t.state != TrackState.REMOVED]

        # --- Pass 1: match high-confidence detections to all active tracks ---
        cost1 = _iou_matrix(active_tracks, high_dets)
        matches1, unmatched_t1, unmatched_d1 = _greedy_assign(cost1, 1.0 - self.iou_threshold)

        matched_track_ids: set[int] = set()
        result_map: dict[int, int] = {}  # det index in `dets` → track_id

        for ti, di in matches1:
            track = active_tracks[ti]
            track.update(high_dets[di].bbox, high_dets[di].confidence, self._frame_id)
            matched_track_ids.add(ti)
            # Map back to index in original `dets` list
            original_idx = dets.index(high_dets[di])
            result_map[original_idx] = track.track_id

        # --- Pass 2: match low-confidence dets to LOST tracks only ---
        lost_tracks = [active_tracks[ti] for ti in unmatched_t1 if active_tracks[ti].state == TrackState.LOST]
        cost2 = _iou_matrix(lost_tracks, low_dets)
        matches2, _, unmatched_d2 = _greedy_assign(cost2, 1.0 - self.iou_threshold)

        for ti, di in matches2:
            track = lost_tracks[ti]
            track.update(low_dets[di].bbox, low_dets[di].confidence, self._frame_id)
            original_idx = dets.index(low_dets[di])
            result_map[original_idx] = track.track_id

        # --- Mark remaining active tracks as missed ---
        matched_active_set = {active_tracks[ti].track_id for ti, _ in matches1}
        matched_lost_set = {lost_tracks[ti].track_id for ti, _ in matches2}
        for track in active_tracks:
            if track.track_id not in matched_active_set | matched_lost_set:
                track.mark_missed()

        # --- Initialise new tracks for unmatched high-confidence detections ---
        for di in unmatched_d1:
            det = high_dets[di]
            new_track = Track(
                track_id=self._next_id,
                bbox=det.bbox,
                score=det.confidence,
                state=TrackState.NEW,
                hits=1,
                age=0,
                frame_id=self._frame_id,
            )
            self._next_id += 1
            self._tracks.append(new_track)
            original_idx = dets.index(det)
            result_map[original_idx] = new_track.track_id

        # --- Remove expired tracks ---
        self._tracks = [t for t in self._tracks if t.age <= self.max_age]

        # --- Build output: annotate each detection with its track_id ---
        output: list[DetectionBox] = []
        for idx, det in enumerate(dets):
            track_id = result_map.get(idx)
            if track_id is not None:
                # Only return tracks that have been confirmed (min_hits reached)
                # OR are brand-new (hits == 1) so the caller sees all candidates.
                track = next((t for t in self._tracks if t.track_id == track_id), None)
                if track is None or (track.state == TrackState.NEW and track.hits < self.min_hits):
                    # Unconfirmed — still return it but with no track_id yet.
                    output.append(det.model_copy(update={"local_track_id": None}))
                else:
                    output.append(det.model_copy(update={"local_track_id": track_id}))
            else:
                output.append(det.model_copy(update={"local_track_id": None}))

        return output

    @property
    def active_tracks(self) -> list[Track]:
        """All tracks currently in TRACKED or LOST state."""
        return [t for t in self._tracks if t.state in (TrackState.TRACKED, TrackState.LOST)]

    def track_by_id(self, track_id: int) -> Track | None:
        return next((t for t in self._tracks if t.track_id == track_id), None)

    def reset(self) -> None:
        """Clear all track state (useful between test runs)."""
        self._tracks.clear()
        self._next_id = 1
        self._frame_id = 0
