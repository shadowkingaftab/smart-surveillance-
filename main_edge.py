"""Phase 2 edge node main entrypoint — start all configured cameras.

Usage:
    python main_edge.py                           # loads config/edge_node.yaml
    python main_edge.py --config custom.yaml      # explicit config path

This is the Phase 2 (Step 7) implementation: wired orchestration with per-stage
budgets, Prometheus /metrics endpoint, and ingest → detect → track → pose →
serialize pipeline.

Differences from main.py (old version):
  - Uses IngestWorker (oldest-frame-drop policy) instead of CameraProcessor
  - Uses ByteTracker for local track IDs
  - Uses upgraded ActivityAnalyzer with ONNX RTMPose and deterministic rules
  - Uses FrameSerializer for queue publishing (Redis / ZeroMQ / none)
  - Exposes /metrics on port 9100 (configurable)
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
from pathlib import Path

# Ensure the project root is on sys.path.
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config.config_loader import load_config
from edge.ai_inference.pipeline import build_pipeline_from_config

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 edge node pipeline")
    parser.add_argument(
        "--config",
        metavar="PATH",
        default=None,
        help="Path to config file (default: config/edge_node.yaml, then config/config.yaml)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    # Load config: prefer edge_node.yaml, fall back to config.yaml.
    config_path: Path | None = None
    if args.config:
        config_path = Path(args.config)
    else:
        edge_yaml = _PROJECT_ROOT / "config" / "edge_node.yaml"
        config_yaml = _PROJECT_ROOT / "config" / "config.yaml"
        if edge_yaml.is_file():
            config_path = edge_yaml
            logger.info("Loading config from %s", config_path)
        elif config_yaml.is_file():
            config_path = config_yaml
            logger.info("Loading config from %s (edge_node.yaml not found)", config_path)
        else:
            raise SystemExit(
                "No config file found. Create config/edge_node.yaml or use --config."
            )

    config = load_config(config_path)

    if not config.get("cameras"):
        raise SystemExit("No cameras configured. Add camera entries to your config file.")

    logger.info("Building pipeline from config...")
    pipeline_parts = build_pipeline_from_config(config)

    ingest_workers = pipeline_parts["ingest_workers"]
    inference_workers = pipeline_parts["inference_workers"]
    serializer = pipeline_parts["serializer"]
    metrics_thread = pipeline_parts["metrics_thread"]

    # Start all workers.
    for ingest in ingest_workers:
        ingest.start()
        logger.info("Started ingestion for camera %s", ingest.camera_id)

    for worker in inference_workers:
        worker.start()
        logger.info("Started inference worker for camera %s", worker.camera_id)

    # Wait for shutdown signal.
    shutdown = threading.Event()

    def _signal_handler(*_: object) -> None:
        logger.info("Shutdown signal received")
        shutdown.set()

    signal.signal(signal.SIGINT, _signal_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _signal_handler)

    logger.info("Edge node running. Press Ctrl+C to stop.")
    if metrics_thread:
        logger.info("Metrics available at http://localhost:9100/metrics")

    try:
        shutdown.wait()
    finally:
        logger.info("Stopping all workers...")
        for worker in inference_workers:
            worker.stop()
        for ingest in ingest_workers:
            ingest.stop()
        serializer.close()
        logger.info("Shutdown complete.")


if __name__ == "__main__":
    main()
