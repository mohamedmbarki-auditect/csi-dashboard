"""FastAPI WebSocket Server for CSI Server Dashboard v2.

Real-time streaming of CSI data to browser via WebSocket,
plus REST API for historical data queries and settings.
"""

import asyncio
import json
import time
import logging
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, List, Optional, Set
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class SettingsUpdate(BaseModel):
    """Settings update from frontend."""

    enable_hampel: Optional[bool] = None
    enable_lowpass: Optional[bool] = None
    lowpass_cutoff: Optional[float] = None
    enable_reorder: Optional[bool] = None
    enable_carrier_null: Optional[bool] = None
    enable_phase_unwrap: Optional[bool] = None
    enable_agc: Optional[bool] = None
    enable_phase_center: Optional[bool] = None
    enable_rssi_smooth: Optional[bool] = None
    agc_gain: Optional[float] = None
    rssi_alpha: Optional[float] = None
    detection_method: Optional[str] = None


class ConnectionManager:
    """Manages WebSocket connections."""

    def __init__(self):
        self.active_connections: Set[WebSocket] = set()

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active_connections.add(ws)
        logger.info(f"Client connected. Total: {len(self.active_connections)}")

    def disconnect(self, ws: WebSocket):
        self.active_connections.discard(ws)
        logger.info(f"Client disconnected. Total: {len(self.active_connections)}")

    async def broadcast(self, message: str):
        disconnected = set()
        for ws in self.active_connections:
            try:
                await ws.send_text(message)
            except Exception:
                disconnected.add(ws)
        for ws in disconnected:
            self.active_connections.discard(ws)

    async def broadcast_json(self, data: Dict[str, Any]):
        msg = json.dumps(data, default=float)
        await self.broadcast(msg)


def create_app(config: Dict[str, Any], collector, processor, storage):
    """Create and configure the FastAPI application."""
    app = FastAPI(title="CSI Dashboard v2", version="2.0.0")
    manager = ConnectionManager()
    server_cfg = config.get("server", {})

    def _dcn_train_background(det, mgr, detector_version):
        """Run DCN training in a background thread, broadcast progress."""
        import asyncio
        det._train()
        # Discard stale results (e.g. from before a shape-change reset)
        if hasattr(det, "_processor_version") and det._processor_version != detector_version:
            return
        if det._train_error:
            try:
                loop = asyncio.get_event_loop()
                loop.create_task(mgr.broadcast_json({
                    "type": "dcn_train_error",
                    "data": {"error": det._train_error},
                }))
            except Exception:
                pass

    # Channel persistence file
    channel_file = Path(__file__).parent.parent / "data" / "channel.txt"

    def _load_channel() -> Optional[int]:
        """Load persisted channel from disk."""
        try:
            if channel_file.exists():
                ch = int(channel_file.read_text().strip())
                if 1 <= ch <= 165:
                    return ch
        except (ValueError, OSError):
            pass
        return None

    def _save_channel(ch: int):
        """Persist channel to disk."""
        try:
            channel_file.parent.mkdir(parents=True, exist_ok=True)
            channel_file.write_text(str(ch))
        except OSError as e:
            logger.warning(f"Failed to persist channel: {e}")

    # State
    persisted_channel = _load_channel()
    state = {
        "running": True,
        "frame_count": 0,
        "calibration_complete": False,
        "last_emit_time": 0.0,
        "settings": {
            "enable_hampel": config.get("processing", {}).get("enable_hampel", False),
            "enable_lowpass": config.get("processing", {}).get("enable_lowpass", False),
            "lowpass_cutoff": config.get("processing", {}).get("lowpass_cutoff", 11.0),
            "enable_reorder": config.get("processing", {})
            .get("filters", {})
            .get("enable_reorder", False),
            "enable_carrier_null": config.get("processing", {})
            .get("filters", {})
            .get("enable_carrier_null", False),
            "enable_phase_unwrap": config.get("processing", {})
            .get("filters", {})
            .get("enable_phase_unwrap", False),
            "enable_agc": config.get("processing", {})
            .get("filters", {})
            .get("enable_agc", False),
            "enable_phase_center": config.get("processing", {})
            .get("filters", {})
            .get("enable_phase_center", True),
            "enable_rssi_smooth": config.get("processing", {})
            .get("filters", {})
            .get("enable_rssi_smooth", False),
            "rssi_alpha": config.get("processing", {})
            .get("filters", {})
            .get("rssi_alpha", 0.02),
            "detection_method": config.get("detection", {}).get("algorithm", "mvs"),
        },
        "seen_macs": set(),
        "mac_filter": None,
        "connected": False,
        "mac_stats": {},  # mac -> {channel, rssi, pkt_count, last_time, pkt_rate}
        "configured_channel": persisted_channel,  # what WE told ESP32 to use
        "current_channel": None,  # derived from most active MAC
    }

    # Mount static files
    static_dir = Path(__file__).parent.parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/")
    async def index():
        return FileResponse(str(static_dir / "index.html"))

    @app.get("/api/status")
    async def get_status():
        return {
            "running": state["running"],
            "frame_count": state["frame_count"],
            "calibration_complete": state["calibration_complete"],
            "calibration_progress": processor.calibration_progress,
            "connected": collector.is_connected,
            "seen_macs": list(state["seen_macs"]),
            "mac_stats": state["mac_stats"],
            "mac_filter": state["mac_filter"],
            "packets_parsed": collector.packets_parsed,
            "packets_csi": collector.packets_csi,
            "connected_clients": len(manager.active_connections),
            "configured_channel": state["configured_channel"],
            "current_channel": state["current_channel"],
        }

    @app.get("/api/settings")
    async def get_settings():
        return state["settings"]

    @app.post("/api/settings")
    async def update_settings(update: SettingsUpdate):
        changes = update.model_dump(exclude_none=True)
        state["settings"].update(changes)
        processor.update_settings(changes)
        if "detection_method" in changes:
            processor.set_detection_method(changes["detection_method"])
        await manager.broadcast_json({"type": "settings", "data": state["settings"]})
        return {"status": "ok", "updated": list(changes.keys())}

    @app.post("/api/recalibrate")
    async def recalibrate():
        processor.reset()
        state["calibration_complete"] = False
        await manager.broadcast_json({"type": "status", "data": {"calibrating": True}})
        return {"status": "ok"}

    @app.post("/api/recalibrate-detection")
    async def recalibrate_detection():
        if processor.detector:
            processor.detector.reset()
        await manager.broadcast_json(
            {"type": "status", "data": {"detection_calibrating": True}}
        )
        return {"status": "ok"}

    @app.post("/api/dcn-phase")
    async def set_dcn_phase(request: Request):
        body = await request.json()
        phase = int(body.get("phase", 0))
        det = processor.detector
        from server.detector import DCNDetector
        if not isinstance(det, DCNDetector):
            return {"status": "error", "detail": "DCN not selected"}
        old_phase = det.phase
        processor.set_dcn_phase(phase)
        if det.phase == old_phase and phase != old_phase:
            return {"status": "error", "detail": "Transition rejected (not enough samples?)"}
        if det.phase == DCNDetector.PHASE_TRAINING:
            loop = asyncio.get_event_loop()
            version = processor._detector_version
            det._processor_version = version
            loop.run_in_executor(None, _dcn_train_background, det, manager, version)
            return {"status": "ok", "phase": det.phase, "training": True}
        return {"status": "ok", "phase": det.phase}

    @app.get("/api/detection-status")
    async def detection_status():
        det = processor.detector
        if det is None:
            return {"method": None, "calibrated": False, "progress": 0.0}
        from server.detector import DCNDetector

        result = {
            "method": state["settings"].get("detection_method", "mvs"),
            "calibrated": det.is_calibrated,
            "progress": det.calibration_progress,
        }
        if isinstance(det, DCNDetector):
            result["dcn_progress"] = det.get_calibration_progress()
        return result

    # Valid WiFi primaries: 2.4 GHz (1-13) plus 5 GHz U-NII allowlist.
    # Anything else (e.g. 14, 22, 50) is a typo, not a real channel.
    _VALID_CHANNELS = frozenset(
        list(range(1, 14)) + [
            36, 40, 44, 48, 52, 56, 60, 64,
            100, 104, 108, 112, 116, 120, 124, 128, 132, 136, 140, 144,
            149, 153, 157, 161, 165,
        ]
    )

    @app.post("/api/channel")
    async def set_channel(request: Request):
        body = await request.json()
        channel = int(body.get("channel", 0))
        if channel not in _VALID_CHANNELS:
            raise HTTPException(
                status_code=400,
                detail="Invalid channel. Use 1-13 (2.4 GHz) or "
                       "36/40/44/48/52/56/60/64/100-144/149/153/157/161/165 (5 GHz).",
            )
        ok = collector.set_channel(channel)
        if ok:
            state["configured_channel"] = channel
            _save_channel(channel)
            processor.reset()
            state["calibration_complete"] = False
            # Broadcast to all connected clients
            await manager.broadcast_json(
                {
                    "type": "channel_changed",
                    "data": {"channel": channel},
                }
            )
            return {"status": "ok", "channel": channel}
        raise HTTPException(status_code=503, detail="Serial not connected")

    @app.post("/api/esp-command")
    async def send_esp_command(request: Request):
        body = await request.json()
        cmd = body.get("cmd", "").strip()
        if not cmd:
            return {"status": "error", "detail": "Empty command"}
        allowed_prefixes = ("CONFIG ", "BW ", "CSI ", "STATUS", "STATS", "TIME ", "GAIN ", "CALIBRATE")
        if not any(cmd.upper().startswith(p) for p in allowed_prefixes):
            return {"status": "error", "detail": f"Command not allowed: {cmd}"}
        ok = collector.send_command(cmd)
        if ok:
            return {"status": "ok", "cmd": cmd}
        return {"status": "error", "detail": "Serial not connected"}

    @app.post("/api/mac-filter")
    async def set_mac_filter(request: Request):
        body = await request.json()
        mac = body.get("mac") or None
        state["mac_filter"] = mac
        return {"status": "ok", "mac_filter": mac}

    @app.get("/api/history")
    async def get_history(start: float = 0, end: float = 0, limit: int = 5000):
        if end == 0:
            end = time.time()
        if start == 0:
            start = end - 300  # Last 5 minutes
        rows = storage.query_features(start, end, limit)
        return {"data": rows, "count": len(rows)}

    @app.get("/api/time-range")
    async def get_time_range():
        tr = storage.get_time_range()
        if tr:
            return {"start": tr[0], "end": tr[1]}
        return {"start": None, "end": None}

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket):
        await manager.connect(ws)
        try:
            while True:
                # Receive settings/commands from client
                data = await ws.receive_text()
                try:
                    msg = json.loads(data)
                    if msg.get("type") == "settings":
                        changes = msg.get("data", {})
                        state["settings"].update(changes)
                        processor.update_settings(changes)
                        if "detection_method" in changes:
                            processor.set_detection_method(changes["detection_method"])
                    elif msg.get("type") == "recalibrate":
                        processor.reset()
                        state["calibration_complete"] = False
                    elif msg.get("type") == "recalibrate_detection":
                        if processor.detector:
                            processor.detector.reset()
                    elif msg.get("type") == "dcn_phase":
                        processor.set_dcn_phase(int(msg.get("phase", 0)))
                    elif msg.get("type") == "mac_filter":
                        state["mac_filter"] = msg.get("mac")
                    elif msg.get("type") == "channel":
                        ch = int(msg.get("channel", 0))
                        if ch in _VALID_CHANNELS:
                            collector.set_channel(ch)
                            state["configured_channel"] = ch
                            _save_channel(ch)
                    elif msg.get("type") == "esp_command":
                        cmd = msg.get("cmd", "").strip()
                        if cmd:
                            collector.send_command(cmd)
                except json.JSONDecodeError:
                    pass
        except WebSocketDisconnect:
            manager.disconnect(ws)
        except Exception:
            manager.disconnect(ws)

    async def processing_loop():
        emit_interval = server_cfg.get("ws_update_interval", 0.1)
        max_pts = server_cfg.get("max_history_points", 5000)
        loop = asyncio.get_event_loop()
        executor = ThreadPoolExecutor(max_workers=2)
        last_frame_time = time.time()
        watchdog_timeout = 30.0

        def _process(frame):
            try:
                processed = processor.process_frame(frame)
                if processed is None:
                    return None, None
                features = processor.extract_features(processed)
                return processed, features
            except Exception as e:
                logger.warning(f"Frame processing error: {e}")
                return None, None

        while state["running"]:
            try:
                frame = collector.get_frame()
                if frame is None:
                    if (time.time() - last_frame_time) > watchdog_timeout:
                        logger.warning(
                            f"No frames for {watchdog_timeout}s, restarting collector"
                        )
                        try:
                            collector.stop()
                            collector.start()
                            processor.reset()
                            state["calibration_complete"] = False
                        except Exception as e:
                            logger.error(f"Collector restart failed: {e}")
                        last_frame_time = time.time()
                    await asyncio.sleep(0.01)
                    continue

                last_frame_time = time.time()

                # MAC tracking
                if frame.mac_address and frame.mac_address not in state["seen_macs"]:
                    state["seen_macs"].add(frame.mac_address)

                # Per-MAC stats
                mac = frame.mac_address
                if mac:
                    now = time.time()
                    ms = state["mac_stats"]
                    if mac not in ms:
                        ms[mac] = {
                            "channel": frame.channel,
                            "rssi": frame.rssi,
                            "pkt_count": 0,
                            "last_time": now,
                            "pkt_rate": 0,
                            "n_sub": frame.n_subcarriers,
                        }
                    ms[mac]["channel"] = frame.channel
                    ms[mac]["rssi"] = frame.rssi
                    ms[mac]["n_sub"] = frame.n_subcarriers
                    ms[mac]["pkt_count"] += 1
                    elapsed = now - ms[mac]["last_time"]
                    if elapsed >= 2.0:
                        ms[mac]["pkt_rate"] = round(ms[mac]["pkt_count"] / elapsed, 1)
                        ms[mac]["pkt_count"] = 0
                        ms[mac]["last_time"] = now

                # Derive current channel from most active MAC (highest pkt_rate)
                if state["mac_stats"]:
                    best_mac = max(
                        state["mac_stats"].items(), key=lambda x: x[1]["pkt_rate"]
                    )
                    state["current_channel"] = best_mac[1]["channel"]

                gain_info = {
                    "agc_gain": frame.agc_gain,
                    "fft_gain": frame.fft_gain,
                    "compensate_gain": round(frame.compensate_gain, 4),
                }

                # Broadcast MAC stats every 2s
                if mac and state["frame_count"] % 20 == 0:
                    mac_info = {
                        m: {
                            "ch": s["channel"],
                            "rssi": round(s["rssi"], 1),
                            "pkt_s": s["pkt_rate"],
                            "n_sub": s.get("n_sub", 0),
                        }
                        for m, s in state["mac_stats"].items()
                    }
                    await manager.broadcast_json(
                        {
                            "type": "mac_update",
                            "data": {
                                "macs": list(state["seen_macs"]),
                                "stats": mac_info,
                                "current_channel": state["current_channel"],
                            },
                        }
                    )

                # MAC filter
                if state["mac_filter"] and frame.mac_address != state["mac_filter"]:
                    continue

                state["frame_count"] += 1

                # Process frame in thread to avoid blocking event loop
                processed, features = await loop.run_in_executor(executor, _process, frame)
                if processed is None:
                    continue

                # Run presence detection
                detection = processor.run_detection()

                # Store to SQLite
                feat_dict = {
                    "timestamp": features.timestamp,
                    "mean_amplitude": features.mean_amplitude,
                    "std_amplitude": features.std_amplitude,
                    "variance": features.variance,
                    "spatial_turbulence": features.spatial_turbulence,
                    "entropy": features.entropy,
                    "kurtosis": features.kurtosis,
                    "skewness": features.skewness,
                    "iqr": features.iqr,
                    "spectral_entropy": features.spectral_entropy,
                    "rssi_mean": features.rssi_mean,
                    "detection_score": detection.probability if detection else 0.0,
                    "presence_detected": int(detection.detected) if detection else 0,
                    "confidence": detection.confidence if detection else 0.0,
                }
                storage.store_features(feat_dict)

                # Store spectrum every 10th frame to save space
                if state["frame_count"] % 10 == 0:
                    storage.store_spectrum(
                        features.timestamp,
                        processed.amplitude,
                        processed.phase,
                        processed.rssi,
                        processed.mac_address,
                        processed.channel,
                    )

                # Throttle WebSocket pushes
                now = time.time()
                if now - state["last_emit_time"] < emit_interval:
                    continue
                state["last_emit_time"] = now

                # Build WebSocket message
                ts = features.timestamp

                # Check calibration
                if processor.is_calibrated and not state["calibration_complete"]:
                    state["calibration_complete"] = True

                # Broadcast update
                presence_data = None
                if detection:
                    presence_data = {
                        "probability": detection.probability,
                        "detected": detection.detected,
                        "confidence": detection.confidence,
                        "threshold": detection.threshold,
                        "metric_value": detection.metric_value,
                        "method": detection.metadata.get("algorithm", "unknown"),
                    }
                    from server.detector import DCNDetector

                    if isinstance(processor.detector, DCNDetector):
                        presence_data["dcn_progress"] = (
                            processor.detector.get_calibration_progress()
                        )

                await manager.broadcast_json(
                    {
                        "type": "update",
                        "data": {
                            "timestamp": ts,
                            "features": {
                                "mean_amplitude": features.mean_amplitude,
                                "std_amplitude": features.std_amplitude,
                                "variance": features.variance,
                                "spatial_turbulence": features.spatial_turbulence,
                                "entropy": features.entropy,
                                "kurtosis": features.kurtosis,
                                "skewness": features.skewness,
                                "iqr": features.iqr,
                                "spectral_entropy": features.spectral_entropy,
                                "rssi_mean": features.rssi_mean,
                            },
                            "spectrum": {
                                "amplitude": processed.amplitude.tolist(),
                                "phase": (
                                    processed.phase_centered
                                    if processed.phase_centered is not None
                                    else processed.phase
                                ).tolist(),
                            },
                            "presence": presence_data,
                            "gain": gain_info,
                            "status": {
                                "frame_count": state["frame_count"],
                                "calibration_complete": state["calibration_complete"],
                                "calibration_progress": processor.calibration_progress,
                                "connected": collector.is_connected,
                            },
                        },
                    }
                )
            except Exception as e:
                logger.error(f"Processing loop error: {e}", exc_info=True)
                await asyncio.sleep(1.0)

    @app.on_event("startup")
    async def startup():
        collector.start()
        storage.start()
        # Restore persisted channel on ESP32
        if state["configured_channel"] is not None:
            await asyncio.sleep(1.0)  # wait for serial to be ready
            ok = collector.set_channel(state["configured_channel"])
            if ok:
                logger.info(
                    f"Restored channel {state['configured_channel']} from persistence"
                )
            else:
                logger.warning("Could not restore channel — serial not ready yet")
        asyncio.create_task(processing_loop())
        logger.info("CSI Dashboard v2 server started")

    @app.on_event("shutdown")
    async def shutdown():
        state["running"] = False
        collector.stop()
        storage.stop()
        logger.info("CSI Dashboard v2 server stopped")

    return app
