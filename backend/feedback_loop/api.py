"""Authenticated REST and WebSocket interface for the central security service."""

from __future__ import annotations

import hmac
import importlib.util
import os
import time
import asyncio
from collections import deque
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from fastapi import (
    FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile, WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, Response

from backend.alerting.notifier import AlertNotifier
from backend.feedback_loop.audit_manager import AuditManager, OperatorActionRequest
from backend.threat_assessment.processor import CentralMetadataProcessor, CentralProcessingResult
from common.models_schema import FrameMetadata
from config.config_loader import load_config

if TYPE_CHECKING:
    from edge.ai_inference.pipeline import EdgeInferencePipeline

def _derive_camera_zones(settings: dict[str, object]) -> None:
    """Fill tracking.camera_zones from the site plan so alerts carry place names."""
    tracking = settings.setdefault("tracking", {})
    if not isinstance(tracking, dict) or tracking.get("camera_zones"):
        return
    site = settings.get("site") or {}
    zone_names = {zone.get("id"): zone.get("name") for zone in site.get("zones") or []}
    derived = {
        str(camera.get("id")): zone_names[camera.get("zone")]
        for camera in site.get("cameras") or []
        if zone_names.get(camera.get("zone"))
    }
    if derived:
        tracking["camera_zones"] = derived


config = load_config()
_derive_camera_zones(config)
feedback_config = config.get("feedback_loop", {})
api_token = os.getenv(feedback_config.get("token_environment_variable", "SMARTSURVEILLANCE_API_TOKEN"))
max_clip_bytes = int(feedback_config.get("max_clip_size_mb", 250)) * 1024 * 1024
feedback_directory = Path(feedback_config.get("directory", "feedback"))
if not feedback_directory.is_absolute():
    feedback_directory = Path(__file__).resolve().parents[2] / feedback_directory

processor = CentralMetadataProcessor.from_config(config)
notifier = AlertNotifier.from_config(config.get("alerting", {}))
audit = AuditManager(feedback_directory)
app = FastAPI(title="Smart Surveillance Security Integration", version="1.0.0")
project_root = Path(__file__).resolve().parents[2]
static_directory = Path(__file__).with_name("static")
dashboard_path = static_directory / "ops.html"
console_path = static_directory / "console.html"
dashboard_inference_lock = asyncio.Lock()
dashboard_pipeline: EdgeInferencePipeline | None = None

# Screen state the edge pipeline does not persist: the most recent frame per
# camera (so the operations screen can show a still instead of a live stream),
# the alert ring the screen backfills from, and per-track camera observations.
_last_frames: dict[str, dict[str, object]] = {}
_recent_alerts: deque[dict[str, object]] = deque(maxlen=64)
_track_observations: dict[str, deque[dict[str, object]]] = {}
_alert_reviews: dict[str, dict[str, object]] = {}


def _record_result(metadata: FrameMetadata, result: CentralProcessingResult) -> None:
    stamp = metadata.timestamp.isoformat()
    for alert in result.alerts:
        payload = alert.model_dump(mode="json")
        if all(item["alert_id"] != payload["alert_id"] for item in _recent_alerts):
            _recent_alerts.append(payload)
    for assignment in result.tracking.assignments:
        if not assignment.global_track_id:
            continue
        series = _track_observations.setdefault(assignment.global_track_id, deque(maxlen=8))
        if series and series[-1]["camera_id"] == assignment.camera_id:
            series[-1]["at"] = stamp
            continue
        series.append({"camera_id": assignment.camera_id,
                       "zone": assignment.location, "at": stamp})


def _dump_tracking(tracking: object) -> object:
    """TrackingResult is a dataclass, not a Pydantic model, so it has no model_dump."""
    dump = getattr(tracking, "model_dump", None)
    if callable(dump):
        return dump(mode="json")
    return asdict(tracking) if is_dataclass(tracking) else {"assignments": [], "active_tracks": []}


def _site_payload() -> dict[str, object]:
    site = dict(config.get("site") or {})
    configured = {str(item.get("id")) for item in (config.get("cameras") or [])}
    cameras = []
    for camera in site.get("cameras") or []:
        frame = _last_frames.get(str(camera.get("id")))
        cameras.append({
            **camera,
            "configured": str(camera.get("id")) in configured,
            "floor": next((zone.get("floor") for zone in site.get("zones") or []
                           if zone.get("id") == camera.get("zone")), None),
            "frame_at": frame["captured_at"] if frame else None,
            "resolution": frame["resolution"] if frame else None,
        })
    return {
        "name": site.get("name", "Site"),
        "plan": site.get("plan") or {"width": 890, "height": 682},
        "floors": site.get("floors") or [],
        "zones": site.get("zones") or [],
        "cameras": cameras,
        "node_id": dict(config.get("edge") or {}).get("node_id", "edge-01"),
        "tracking": {
            "max_track_age_seconds": (config.get("tracking") or {}).get("max_track_age_seconds", 8),
            "cross_camera_max_seconds": (config.get("tracking") or {}).get("cross_camera_max_seconds", 90),
        },
        "limits": {"max_clip_size_mb": feedback_config.get("max_clip_size_mb", 250)},
    }


def _authorize_query_token(token: str | None, authorization: str | None) -> None:
    """Allow `?token=` for <img> loads that cannot set an Authorization header."""
    if not api_token:
        raise HTTPException(status_code=503, detail="API token is not configured")
    if token and hmac.compare_digest(token, api_token):
        return
    _authorize(authorization)


def _model_path(key: str) -> Path:
    configured = Path(str(config.get("inference", {}).get(key, "")))
    return configured if configured.is_absolute() else project_root / configured


def _dashboard_status() -> dict[str, object]:
    inference = config.get("inference", {})
    required_files = {
        "YOLO ONNX model": _model_path("yolo_onnx_model"),
        "MediaPipe pose model": _model_path("pose_task_model"),
    }
    missing = [f"{name} not found: {path}" for name, path in required_files.items() if not path.is_file()]
    for module in ("onnxruntime", "mediapipe"):
        if importlib.util.find_spec(module) is None:
            missing.append(f"Python package not installed: {module}")
    return {
        "inference_ready": not missing,
        "missing_requirements": missing,
        "sample_interval_ms": 1000,
        "api_token_configured": bool(api_token),
    }


def _create_dashboard_pipeline() -> EdgeInferencePipeline:
    from edge.ai_inference.activity_analyzer import ActivityAnalyzer
    from edge.ai_inference.detector import YoloDetector
    from edge.ai_inference.pipeline import EdgeInferencePipeline
    from edge.ai_inference.reid_encoder import ReIdEncoder

    inference = config.get("inference", {})
    providers = inference.get("providers")
    detector = YoloDetector(
        _model_path("yolo_onnx_model"),
        input_size=int(inference.get("input_size", 640)),
        confidence_threshold=float(inference.get("confidence_threshold", 0.35)),
        iou_threshold=float(inference.get("iou_threshold", 0.45)),
        output_format=str(inference.get("output_format", "auto")),
        class_names={int(key): value for key, value in inference.get("class_names", {}).items()} or None,
        providers=providers,
    )
    reid_path = inference.get("reid_onnx_model")
    reid = ReIdEncoder(_model_path("reid_onnx_model"), providers=providers) if reid_path else None
    return EdgeInferencePipeline(
        detector, ActivityAnalyzer(_model_path("pose_task_model")),
        str(config.get("edge", {}).get("node_id", "edge-01")), reid,
    )


def _authorize(authorization: str | None) -> None:
    if not api_token:
        raise HTTPException(status_code=503, detail="API token is not configured")
    scheme, _, supplied = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(supplied, api_token):
        raise HTTPException(status_code=401, detail="Invalid bearer token",
                            headers={"WWW-Authenticate": "Bearer"})


@app.get("/", include_in_schema=False)
async def dashboard() -> FileResponse:
    return FileResponse(dashboard_path, media_type="text/html")


@app.get("/console", include_in_schema=False)
async def laptop_console() -> FileResponse:
    return FileResponse(console_path, media_type="text/html")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/site")
async def site_plan() -> dict[str, object]:
    """Plan geometry and camera placement. No footage, no alerts, no token needed."""
    return _site_payload()


@app.get("/dashboard/alerts")
async def dashboard_alerts(authorization: str | None = Header(default=None)) -> dict[str, object]:
    _authorize(authorization)
    return {"alerts": [dict(alert, review=_alert_reviews.get(str(alert["alert_id"])))
                       for alert in reversed(_recent_alerts)]}


@app.get("/dashboard/tracks")
async def dashboard_tracks(authorization: str | None = Header(default=None)) -> dict[str, object]:
    _authorize(authorization)
    return {"tracks": [{"global_track_id": key, "observations": list(value)}
                       for key, value in _track_observations.items()]}


@app.get("/cameras/{camera_id}/snapshot.jpg", include_in_schema=False)
async def camera_snapshot(camera_id: str, token: str | None = Query(default=None),
                          authorization: str | None = Header(default=None)) -> Response:
    _authorize_query_token(token, authorization)
    frame = _last_frames.get(camera_id)
    if not frame:
        raise HTTPException(status_code=404, detail="No frame captured for this camera yet")
    return Response(content=frame["jpeg"], media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.post("/cameras/{camera_id}/snapshot", status_code=202)
async def ingest_snapshot(camera_id: str, request: Request,
                          authorization: str | None = Header(default=None)) -> dict[str, object]:
    """Accept a still pushed by the edge so /snapshot.jpg can serve it."""
    _authorize(authorization)
    if not camera_id or len(camera_id) > 128:
        raise HTTPException(status_code=422, detail="Invalid camera ID")
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="Empty snapshot body")
    if len(body) > 4 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Snapshots are limited to 4 MB")
    if not body.startswith(b"\xff\xd8"):
        raise HTTPException(status_code=415, detail="Snapshots must be JPEG")
    decoded = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
    if decoded is None:
        raise HTTPException(status_code=400, detail="Could not decode the snapshot")
    height, width = decoded.shape[:2]
    _last_frames[camera_id] = {
        "jpeg": body,
        # IMREAD_REDUCED_COLOR_2 halves each axis, so scale back for the true size.
        "resolution": {"width": int(width) * 2, "height": int(height) * 2},
        "captured_at": datetime.now(timezone.utc).isoformat(),
    }
    return {"status": "stored", "camera_id": camera_id}


@app.get("/dashboard/status")
async def dashboard_status() -> dict[str, object]:
    return _dashboard_status()


@app.post("/dashboard/frame")
async def analyze_dashboard_frame(
    camera_id: str = Form(min_length=1, max_length=128),
    file: UploadFile = File(),
    authorization: str | None = Header(default=None),
) -> dict[str, object]:
    global dashboard_pipeline
    _authorize(authorization)
    if not _dashboard_status()["inference_ready"]:
        raise HTTPException(status_code=503, detail="Inference models or runtime packages are not ready")
    if file.content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(status_code=415, detail="Send a JPEG or PNG camera frame")
    content = await file.read(5 * 1024 * 1024 + 1)
    await file.close()
    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Camera frames must be 5 MB or smaller")
    async with dashboard_inference_lock:
        if dashboard_pipeline is None:
            try:
                dashboard_pipeline = await asyncio.to_thread(_create_dashboard_pipeline)
            except Exception as exc:
                raise HTTPException(status_code=503, detail=f"Could not initialize inference: {exc}") from exc
        frame = await asyncio.to_thread(
            lambda: cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        )
        if frame is None:
            raise HTTPException(status_code=400, detail="Could not decode the uploaded camera frame")
        try:
            metadata = await asyncio.to_thread(
                dashboard_pipeline.process, frame, camera_id,
                timestamp_ms=time.monotonic_ns() // 1_000_000,
            )
            result = await asyncio.to_thread(processor.process, metadata)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Frame inference failed: {exc}") from exc
    for alert in result.alerts:
        await notifier.dispatch(alert)
    _last_frames[camera_id] = {
        "jpeg": content,
        "resolution": metadata.resolution,
        "captured_at": metadata.timestamp.isoformat(),
    }
    _record_result(metadata, result)
    await asyncio.to_thread(audit.log_processing, metadata, result)
    return {
        "metadata": metadata.model_dump(mode="json"),
        "tracking": _dump_tracking(result.tracking),
        "assessments": [item.model_dump(mode="json") for item in result.assessments],
        "alerts": [item.model_dump(mode="json") for item in result.alerts],
    }


@app.post("/metadata")
async def ingest_metadata(metadata: FrameMetadata,
                          authorization: str | None = Header(default=None)) -> dict[str, object]:
    _authorize(authorization)
    result = await processor.process_and_dispatch(metadata, notifier)
    _record_result(metadata, result)
    audit.log_processing(metadata, result)
    return {
        "tracking": _dump_tracking(result.tracking),
        "assessments": [item.model_dump(mode="json") for item in result.assessments],
        "alerts": [item.model_dump(mode="json") for item in result.alerts],
    }


@app.post("/alerts/{alert_id}/action")
async def record_operator_action(alert_id: str, action: OperatorActionRequest,
                                 authorization: str | None = Header(default=None)) -> dict[str, str]:
    _authorize(authorization)
    if not alert_id or len(alert_id) > 128:
        raise HTTPException(status_code=422, detail="Invalid alert ID")
    audit.log_operator_action(alert_id, action)
    _alert_reviews[alert_id] = {
        "action": action.action,
        "operator_id": action.operator_id,
        "at": datetime.now(timezone.utc).isoformat(),
    }
    return {"status": "recorded", "alert_id": alert_id}


@app.post("/alerts/{alert_id}/clip", status_code=201)
async def save_flagged_clip(alert_id: str, file: UploadFile,
                            authorization: str | None = Header(default=None)) -> dict[str, object]:
    _authorize(authorization)
    extension = Path(file.filename or "").suffix.lower()
    if extension not in {".mp4", ".mkv", ".avi", ".mov", ".webm"}:
        raise HTTPException(status_code=415, detail="Upload a supported video file")
    try:
        path, size = audit.save_clip(alert_id, extension, file.file, max_clip_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    finally:
        await file.close()
    audit.log_clip(alert_id, path, size)
    return {"status": "saved", "alert_id": alert_id, "clip_path": str(path), "size_bytes": size}


@app.websocket("/ws/alerts")
async def alert_websocket(websocket: WebSocket) -> None:
    offered_protocols = [item.strip() for item in websocket.headers.get("sec-websocket-protocol", "").split(",")]
    try:
        if "bearer" in offered_protocols and len(offered_protocols) > 1:
            _authorize(f"Bearer {offered_protocols[1]}")
        else:
            _authorize(websocket.headers.get("authorization"))
    except HTTPException as exc:
        await websocket.close(code=4401 if exc.status_code == 401 else 1013, reason=exc.detail)
        return
    await websocket.accept(subprotocol="bearer" if "bearer" in offered_protocols else None)
    try:
        async for event in notifier.dashboard_events():
            await websocket.send_json(event)
    except WebSocketDisconnect:
        pass
