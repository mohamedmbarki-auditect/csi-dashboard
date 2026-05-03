#!/usr/bin/env python3
"""CSI Server Dashboard v2 - Entry Point.

Real-time WiFi CSI visualization with:
- FastAPI + WebSocket (10 Hz updates, not 1 Hz like v1)
- uPlot frontend (60fps capable vs Chart.js)
- SQLite storage (queryable history, time-range filters)
- Shannon + Spectral Entropy features (NEW)
- Modular architecture (collector/processor/storage/app)

Usage:
    python run.py [--config CONFIG] [--port PORT] [--no-serial]
"""

import argparse
import asyncio
import logging
import sys
import os
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from server.config import load_config
from server.collector import ESP32SerialCollector
from server.processor import CSIProcessor
from server.storage import CSIStorage
from server.app import create_app


def setup_logging(config):
    """Configure logging from config."""
    log_cfg = config.get("logging", {})
    level = getattr(logging, log_cfg.get("level", "INFO").upper(), logging.INFO)

    handlers = [logging.StreamHandler()]
    log_file = log_cfg.get("file")
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
    )


def main():
    parser = argparse.ArgumentParser(description="CSI Server Dashboard v2")
    parser.add_argument("--config", type=str, default=None, help="Config YAML path")
    parser.add_argument("--port", type=int, default=None, help="Web server port")
    parser.add_argument(
        "--no-serial", action="store_true", help="Skip serial connection (demo mode)"
    )
    parser.add_argument("--host", type=str, default=None, help="Bind host")
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config)
    logger = logging.getLogger("csi_v2")

    server_cfg = config.get("server", {})
    host = args.host or server_cfg.get("host", "0.0.0.0")
    port = args.port or server_cfg.get("port", 8080)

    logger.info("=" * 60)
    logger.info("CSI Server Dashboard v2 — Real-time WiFi Sensing")
    logger.info("=" * 60)
    logger.info(f"Host: {host}:{port}")
    logger.info(
        f"Serial: {'disabled (demo mode)' if args.no_serial else 'auto-detect'}"
    )
    logger.info(
        f"Storage: {config.get('storage', {}).get('db_path', 'data/csi_data.db')}"
    )
    logger.info(
        f"WebSocket update rate: {server_cfg.get('ws_update_interval', 0.1) * 1000:.0f}ms"
    )

    # Initialize components
    collector = ESP32SerialCollector(config)
    processor = CSIProcessor(config)
    storage = CSIStorage(config)

    if args.no_serial:
        # Patch collector to provide demo data
        import time
        import numpy as np

        class DemoCollector:
            is_connected = True
            packets_parsed = 0
            packets_csi = 0

            def start(self):
                self._running = True
                self._t = 0

            def stop(self):
                self._running = False

            def get_frame(self):
                self._t += 0.01
                self.packets_parsed += 1
                self.packets_csi += 1
                if self.packets_parsed % 10 != 0:
                    return None
                from server.models import CSIFrame

                n_sc = 52
                t = self._t
                # Simulate CSI with some variation
                amp = 10 + 3 * np.sin(2 * np.pi * 0.5 * t + np.arange(n_sc) * 0.1)
                amp += np.random.randn(n_sc) * 0.5
                phase = np.random.randn(n_sc) * 0.3 + np.arange(n_sc) * 0.05
                csi = amp * np.exp(1j * phase)
                return CSIFrame(
                    timestamp=time.time(),
                    csi_data=csi.astype(np.complex64),
                    rssi=-45 + np.random.randn() * 2,
                    mac_address="aa:bb:cc:dd:ee:ff",
                    channel=11,
                    bandwidth=20,
                )

            def set_channel(self, ch):
                return True

        collector = DemoCollector()
        logger.info("Demo mode: generating simulated CSI data")

    # Create FastAPI app
    app = create_app(config, collector, processor, storage)

    # Run with uvicorn
    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
