# Phase 2 Benchmark Harness

**Purpose:** Measure per-stage latency, FPS, and detection quality against a hand-annotated validation set.

**Philosophy (from the build plan):**
- Gates are set AFTER the first baseline run on YOUR own footage, NOT copied from papers or other systems.
- Published benchmark numbers from YOLO papers are approximate and exist only to rank candidates; our gates come from OUR measurements.

---

## Quick Start

1. **Export or download the ONNX models** to the `models/` directory:
   - `models/yolov8n.onnx` — YOLOv8n detector
   - `models/rtmpose_tiny.onnx` — RTMPose-tiny pose model (optional — see note below)

2. **Record a representative video clip** (or use a live RTSP feed):
   ```bash
   # Example: 2-minute clip from your actual camera
   ffmpeg -i rtsp://user:pass@192.168.1.10/stream -t 120 -c copy validation_clip.mp4
   ```

3. **Run the benchmark** (without annotations first to verify the pipeline works):
   ```bash
   python -m bench.rtsp_benchmark --video validation_clip.mp4
   ```

   This prints a JSON report to stdout with per-stage p50/p95 latency and actual FPS.

4. **Annotate a small validation subset** (~100–300 frames) with ground-truth person bounding boxes:
   - Use any tool (LabelImg, CVAT, VIA, or write a quick script).
   - Save in the JSON format documented below (see `annotation_format.json`).

5. **Run the benchmark with annotations** to measure detection quality:
   ```bash
   python -m bench.rtsp_benchmark --video validation_clip.mp4 \
       --annotations validation_clip_gt.json \
       --output baseline_report.json
   ```

6. **Review the baseline report** (`baseline_report.json`) and the automatically-generated `bench/gates.yaml`.

7. **Commit the gates** to version control:
   ```bash
   git add bench/gates.yaml baseline_report.json
   git commit -m "Phase 2: baseline gates from measured performance"
   ```

---

## Annotation Format

A JSON array of frame-level ground-truth objects:

```json
[
  {
    "frame_index": 0,
    "detections": [
      {
        "label": "person",
        "bbox": {"x_min": 50, "y_min": 100, "x_max": 150, "y_max": 300}
      }
    ]
  },
  {
    "frame_index": 10,
    "detections": [
      {
        "label": "person",
        "bbox": {"x_min": 60, "y_min": 110, "x_max": 160, "y_max": 310}
      },
      {
        "label": "person",
        "bbox": {"x_min": 200, "y_min": 50, "x_max": 280, "y_max": 250}
      }
    ]
  }
]
```

**Fields:**
- `frame_index` — zero-based frame number in the video
- `detections` — array of bounding boxes
  - `label` — object class (currently only `"person"` is evaluated)
  - `bbox` — `{x_min, y_min, x_max, y_max}` in pixel coordinates

**You do NOT need to annotate every frame** — annotate a sparse subset (e.g., every 10th frame) covering a range of scene densities.

---

## Gates

The first run creates `bench/gates.yaml`:

```yaml
gate_margin_factor: 1.25   # baseline × 1.25 gives a 25% slack
gates:
  total_p95_ms: 75.0       # p95 end-to-end latency
  detector_p95_ms: 32.0
  tracker_p95_ms: 2.5
  pose_p95_ms: 25.0
  min_fps: 13.5            # 90% of measured FPS
  min_person_recall: 0.88  # measured recall − 2 percentage points
```

**Gate semantics:**
- If `total_p95_ms` on a CI run > the gate → build fails.
- If `min_person_recall` < the gate → build fails.

**Tuning:** adjust `gate_margin_factor` or individual gate values as needed after soak tests reveal the real variance.

---

## CI Integration

Add a CI step (GitHub Actions, GitLab CI, Jenkins):

```yaml
# .github/workflows/benchmark.yml
- name: Run Phase 2 benchmark
  run: |
    python -m bench.rtsp_benchmark --video validation_clip.mp4 \
        --annotations validation_clip_gt.json \
        --output ci_report.json
    python bench/ci_check.py ci_report.json
```

`bench/ci_check.py` (not yet written — left for Step 8 completion):
- Loads `ci_report.json` and `bench/gates.yaml`.
- Compares each metric to its gate.
- Exits 0 (success) or 1 (failure) so the CI job status reflects the gate result.

---

## Notes

- **RTMPose model:** If you don't have `rtmpose_tiny.onnx` yet, the pipeline runs in stub mode (zero keypoints, activity tag `pose_unavailable`). The detector and tracker still work normally.
- **Live RTSP:** Use `--rtsp rtsp://user:pass@host/stream` to benchmark a live feed. Gates measured from live feeds include network jitter, so consider running on a recorded clip for reproducible baselines.
- **Webcam:** Use `--webcam 0` to benchmark your laptop camera (useful for smoke-testing on a dev box before deploying to edge hardware).

---

## What's Next (Phase 2 Milestones)

**Week 1:** Ingestion + detector + serializer end-to-end on one RTSP feed.

**Week 2:** Tracker + activity analyzer + crop budgeting.

**Week 3:** Benchmark harness + hand-annotated validation set + measured gates (you are here).

**Week 4:** Packaging (Docker image, manifest, per-device engine build) + 24h soak test.
