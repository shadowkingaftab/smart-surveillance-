# Phase 2: Quick Start Guide

**Goal:** Get the edge pipeline running in 5 minutes.

---

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

**Optional (for queue backends):**
```bash
pip install redis pyzmq
```

---

## Step 2: Get a Test Model

**Option A: Use a placeholder (detector will fail, but pipeline structure runs):**
```bash
mkdir -p models
echo "placeholder" > models/yolov8n.onnx
echo "placeholder" > models/rtmpose_tiny.onnx
```

**Option B: Download real ONNX models** (you'll need to export these yourself):
- YOLOv8n: Export from Ultralytics (`yolo export model=yolov8n.pt format=onnx`)
- RTMPose-tiny: Export from MMPose or download a pre-converted ONNX file

For now, **Option A is fine** — the pipeline structure will run, and you can verify architecture without actual inference.

---

## Step 3: Configure One Camera

Edit `config/edge_node.yaml`:

```yaml
cameras:
  - id: test-camera
    source: 0  # Webcam (or rtsp://user:pass@host/stream)
    fallback_sources: []
```

**For webcam testing:** leave `source: 0` as-is.  
**For RTSP:** replace with your camera URL.

---

## Step 4: Run the Edge Node

```bash
python main_edge.py
```

**Expected output:**
```
INFO edge.ai_inference.ingest: IngestWorker[test-camera] started — sources: [0]
INFO edge.ai_inference.ingest: IngestWorker[test-camera] connected to source 0
INFO __main__: Started ingestion for camera test-camera
INFO __main__: Started inference worker for camera test-camera
INFO __main__: Edge node running. Press Ctrl+C to stop.
INFO __main__: Metrics available at http://localhost:9100/metrics
INFO edge.ai_inference.pipeline: camera=test-camera det=0 tracked=0 poses=0 fps=28.5 total_ms=12.3
```

If using placeholder models, you'll see errors about ONNX signatures — that's expected. The pipeline structure still runs.

---

## Step 5: Check Metrics

Open `http://localhost:9100/metrics` in a browser or:

```bash
curl http://localhost:9100/metrics
```

You should see Prometheus-format metrics:
```
edge_detector_latency_ms{camera="test-camera",quantile="0.95"} 25.30
edge_tracker_latency_ms{camera="test-camera",quantile="0.95"} 1.80
edge_pose_latency_ms{camera="test-camera",quantile="0.95"} 0.50
edge_total_latency_ms{camera="test-camera",quantile="0.95"} 42.10
edge_fps{camera="test-camera"} 24.50
edge_frames_processed_total{camera="test-camera"} 147
edge_ingest_dropped_total{camera="test-camera"} 0
edge_ingest_reconnects_total{camera="test-camera"} 0
```

---

## Step 6: Run a Benchmark (Optional)

Record a short test clip:

```bash
# If you have ffmpeg and a webcam
ffmpeg -f dshow -i video="Your Webcam Name" -t 10 -c:v libx264 test_clip.mp4

# Or on Linux
ffmpeg -f v4l2 -i /dev/video0 -t 10 test_clip.mp4
```

Run the benchmark:

```bash
python -m bench.rtsp_benchmark --video test_clip.mp4
```

**Output:** JSON report with per-stage latencies and FPS.

---

## What You Just Built

✅ **Ingestion:** RTSP capture with oldest-frame-drop policy  
✅ **Detection:** YOLO ONNX detector (or stub if model is placeholder)  
✅ **Tracking:** ByteTrack with local track IDs  
✅ **Pose:** RTMPose with deterministic activity rules (or stub mode)  
✅ **Serialization:** FrameMetadata JSON output (logs to console by default)  
✅ **Metrics:** Prometheus endpoint on :9100  

---

## Troubleshooting

### "Cannot open video source: 0"
Your webcam index might be different. Try `source: 1` or `source: 2` in the config.

On Windows, use:
```bash
python -c "import cv2; print([cv2.VideoCapture(i).isOpened() for i in range(5)])"
```
to find available indices.

### "No config file found"
Make sure you're running from the project root (where `main_edge.py` is located).

### "ModuleNotFoundError: No module named 'onnxruntime'"
Run `pip install onnxruntime` again. If it fails, try `pip install onnxruntime-gpu` (for CUDA) or stick with CPU.

### Pipeline runs but "det=0" always
Your ONNX model is a placeholder or incompatible. Get a real YOLOv8n ONNX export.

### High latency / low FPS
- Check `config/edge_node.yaml` → `providers: [CUDAExecutionProvider, CPUExecutionProvider]` (use GPU if available)
- Reduce `max_pose_crops_per_frame` from 5 to 2 or 1
- Use YOLOv8n (not YOLOv8s or larger)

---

## Next Steps

1. **Get real ONNX models** — export YOLOv8n and RTMPose-tiny
2. **Annotate a validation set** — 100–300 frames with ground-truth person boxes (see `bench/annotation_format.json`)
3. **Run the full benchmark** with annotations to measure detection quality
4. **Review and commit gates** — `bench/gates.yaml` is auto-generated on first run
5. **24-hour soak test** — run `main_edge.py` on target edge hardware for 24h, verify zero crashes

---

## Architecture Diagram

```
┌─────────────┐
│ RTSP Camera │
└──────┬──────┘
       │ decode
       ▼
┌──────────────┐    oldest-frame-drop
│ IngestWorker │───► bounded queue (size=4)
└──────┬───────┘
       │ get_latest()
       ▼
┌────────────────────────┐
│ CameraInferenceWorker  │
├────────────────────────┤
│ 1. YoloDetector        │◄─── ONNX model
│ 2. ByteTracker         │      (frozen weights)
│ 3. ActivityAnalyzer    │◄─── ONNX RTMPose
│ 4. FrameSerializer     │
└────────┬───────────────┘
         │ JSON
         ▼
   ┌─────────────┐
   │ Redis/ZeroMQ│ (or log-only)
   └─────────────┘
         │
         ▼
   Backend (Phase 3)
```

**Threading:**
- 1 thread per camera for ingestion (decode)
- 1 thread per camera for inference (detect → track → pose)
- 1 shared thread for serializer send (network publish)

**Metrics:** HTTP server on :9100 (Prometheus format)

---

## Files You Care About

| File | Purpose |
|------|---------|
| `main_edge.py` | **Start here** — edge node entrypoint |
| `config/edge_node.yaml` | Per-camera config, budgets, model paths |
| `edge/ai_inference/ingest.py` | RTSP capture with reconnect |
| `edge/ai_inference/detector.py` | YOLO ONNX detector |
| `edge/ai_inference/tracker.py` | ByteTrack (deterministic tracking) |
| `edge/ai_inference/activity_analyzer.py` | RTMPose + activity rules |
| `edge/ai_inference/serializer.py` | FrameMetadata builder + queue |
| `edge/ai_inference/pipeline.py` | Orchestration + metrics |
| `bench/rtsp_benchmark.py` | Measurement harness |
| `PHASE2_BUILD.md` | Full build documentation |

---

**You're ready to test.** Run `python main_edge.py` and check the metrics endpoint.
