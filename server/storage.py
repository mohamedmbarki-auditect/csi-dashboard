"""SQLite Storage for CSI Server Dashboard v2.

Stores time-series data for all plotted values, enabling
historical playback and time-range queries.
"""

import sqlite3
import json
import time
import logging
import numpy as np
from typing import Optional, List, Dict, Any, Tuple
from threading import Thread, Lock
from pathlib import Path
from collections import deque

logger = logging.getLogger(__name__)


class CSIStorage:
    """Thread-safe SQLite storage for CSI time-series data."""

    def __init__(self, config: Dict[str, Any]):
        storage_cfg = config.get("storage", {})
        self.db_path = storage_cfg.get("db_path", "data/csi_data.db")
        self.batch_size = storage_cfg.get("batch_size", 100)
        self.flush_interval = storage_cfg.get("flush_interval", 2.0)
        self.retention_days = storage_cfg.get("retention_days", 7)

        self._lock = Lock()
        self._running = False
        self._flush_thread: Optional[Thread] = None

        # Batch buffers
        self._feature_buffer: deque = deque(maxlen=self.batch_size * 2)
        self._spectrum_buffer: deque = deque(maxlen=self.batch_size * 2)

        # Ensure directory exists
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        """Create tables if they don't exist."""
        with self._connect() as conn:
            conn.executescript("""
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;
                PRAGMA cache_size=-64000;

                CREATE TABLE IF NOT EXISTS features (
                    timestamp REAL PRIMARY KEY,
                    mean_amplitude REAL,
                    std_amplitude REAL,
                    variance REAL,
                    spatial_turbulence REAL,
                    entropy REAL,
                    kurtosis REAL,
                    skewness REAL,
                    iqr REAL,
                    spectral_entropy REAL,
                    rssi_mean REAL,
                    detection_score REAL DEFAULT 0,
                    presence_detected INTEGER DEFAULT 0,
                    confidence REAL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS spectrum (
                    timestamp REAL PRIMARY KEY,
                    amplitude BLOB,
                    phase BLOB,
                    rssi REAL,
                    mac TEXT,
                    channel INTEGER
                );

                CREATE INDEX IF NOT EXISTS idx_features_ts ON features(timestamp);
                CREATE INDEX IF NOT EXISTS idx_spectrum_ts ON spectrum(timestamp);
            """)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def start(self):
        """Start background flush thread."""
        self._running = True
        self._flush_thread = Thread(target=self._flush_loop, daemon=True)
        self._flush_thread.start()

    def stop(self):
        """Stop and flush remaining data."""
        self._running = False
        self._flush_all()
        if self._flush_thread:
            self._flush_thread.join(timeout=5.0)
        logger.info("Storage stopped, all data flushed")

    def store_features(self, features: Dict[str, Any]):
        """Queue a feature row for batch insert."""
        self._feature_buffer.append(features)

    def store_spectrum(
        self,
        timestamp: float,
        amplitude: np.ndarray,
        phase: np.ndarray,
        rssi: float,
        mac: str,
        channel: int,
    ):
        """Queue a spectrum snapshot for batch insert."""
        self._spectrum_buffer.append(
            {
                "timestamp": timestamp,
                "amplitude": amplitude.astype(np.float32).tobytes(),
                "phase": phase.astype(np.float32).tobytes(),
                "rssi": rssi,
                "mac": mac,
                "channel": channel,
            }
        )

    def query_features(
        self, start_time: float, end_time: float, limit: int = 5000
    ) -> List[Dict[str, Any]]:
        """Query feature time-series data."""
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT timestamp, mean_amplitude, std_amplitude, variance,
                          spatial_turbulence, entropy, kurtosis, skewness,
                          iqr, spectral_entropy, rssi_mean,
                          detection_score, presence_detected, confidence
                   FROM features
                   WHERE timestamp BETWEEN ? AND ?
                   ORDER BY timestamp
                   LIMIT ?""",
                (start_time, end_time, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def query_spectrum_count(self, start_time: float, end_time: float) -> int:
        """Count spectrum snapshots in time range."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM spectrum WHERE timestamp BETWEEN ? AND ?",
                (start_time, end_time),
            ).fetchone()
            return row[0] if row else 0

    def get_latest_spectrum(self) -> Optional[Dict[str, Any]]:
        """Get the most recent spectrum snapshot."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT timestamp, amplitude, phase, rssi, mac, channel FROM spectrum ORDER BY timestamp DESC LIMIT 1"
            ).fetchone()
            if row:
                n = 52  # n_subcarriers
                return {
                    "timestamp": row[0],
                    "amplitude": np.frombuffer(row[1], dtype=np.float32)[:n].tolist(),
                    "phase": np.frombuffer(row[2], dtype=np.float32)[:n].tolist(),
                    "rssi": row[3],
                    "mac": row[4],
                    "channel": row[5],
                }
            return None

    def get_time_range(self) -> Optional[Tuple[float, float]]:
        """Get the earliest and latest timestamps in the database."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT MIN(timestamp), MAX(timestamp) FROM features"
            ).fetchone()
            if row and row[0]:
                return (row[0], row[1])
            return None

    def _flush_loop(self):
        """Background thread: flush buffers to SQLite periodically."""
        while self._running:
            time.sleep(self.flush_interval)
            self._flush_all()

    def _flush_all(self):
        """Flush all buffered data to SQLite."""
        self._flush_features()
        self._flush_spectra()
        self._cleanup_old_data()

    def _flush_features(self):
        """Flush feature buffer to SQLite."""
        if not self._feature_buffer:
            return
        rows = []
        with self._lock:
            while self._feature_buffer:
                rows.append(self._feature_buffer.popleft())

        if not rows:
            return

        try:
            with self._connect() as conn:
                conn.executemany(
                    """INSERT OR REPLACE INTO features
                       (timestamp, mean_amplitude, std_amplitude, variance,
                        spatial_turbulence, entropy, kurtosis, skewness,
                        iqr, spectral_entropy, rssi_mean,
                        detection_score, presence_detected, confidence)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    [
                        (
                            r.get("timestamp", 0),
                            r.get("mean_amplitude", 0),
                            r.get("std_amplitude", 0),
                            r.get("variance", 0),
                            r.get("spatial_turbulence", 0),
                            r.get("entropy", 0),
                            r.get("kurtosis", 0),
                            r.get("skewness", 0),
                            r.get("iqr", 0),
                            r.get("spectral_entropy", 0),
                            r.get("rssi_mean", 0),
                            r.get("detection_score", 0),
                            int(r.get("presence_detected", False)),
                            r.get("confidence", 0),
                        )
                        for r in rows
                    ],
                )
            logger.debug(f"Flushed {len(rows)} feature rows")
        except Exception as e:
            logger.error(f"Failed to flush features: {e}")

    def _flush_spectra(self):
        """Flush spectrum buffer to SQLite."""
        if not self._spectrum_buffer:
            return
        rows = []
        with self._lock:
            while self._spectrum_buffer:
                rows.append(self._spectrum_buffer.popleft())

        if not rows:
            return

        try:
            with self._connect() as conn:
                conn.executemany(
                    """INSERT OR REPLACE INTO spectrum
                       (timestamp, amplitude, phase, rssi, mac, channel)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    [
                        (
                            r["timestamp"],
                            r["amplitude"],
                            r["phase"],
                            r["rssi"],
                            r["mac"],
                            r["channel"],
                        )
                        for r in rows
                    ],
                )
            logger.debug(f"Flushed {len(rows)} spectrum rows")
        except Exception as e:
            logger.error(f"Failed to flush spectra: {e}")

    def _cleanup_old_data(self):
        """Delete data older than retention period."""
        if self.retention_days <= 0:
            return
        cutoff = time.time() - (self.retention_days * 86400)
        try:
            with self._connect() as conn:
                conn.execute("DELETE FROM features WHERE timestamp < ?", (cutoff,))
                conn.execute("DELETE FROM spectrum WHERE timestamp < ?", (cutoff,))
        except Exception as e:
            logger.error(f"Failed to cleanup old data: {e}")
