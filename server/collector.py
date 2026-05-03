"""ESP32 CSI Serial Collector for Dashboard v2.

Reads CSI data from ESP32 via USB Serial (proven os.read+select approach).
Parses CSV-formatted CSI_DATA lines into CSIFrame objects.

ESP32-CSI-Tool output format:
    CSI_DATA,role,mac,rssi,rate,sig_mode,mcs,bandwidth,smoothing,
    not_sounding,aggregation,stbc,fec_coding,sgi,noise_floor,
    ampdu_cnt,channel,secondary_channel,local_timestamp,ant,
    sig_len,rx_state,real_time_set,real_timestamp,len,
    [imag0 real0 imag1 real1 ... imagN realN]
"""

import os
import re
import select
import time
import logging
import numpy as np
import serial
import serial.tools.list_ports
from typing import Optional, Dict, Any, List
from threading import Thread, Event, Lock
from collections import deque
from pathlib import Path

from .models import CSIFrame

logger = logging.getLogger(__name__)

# ANSI escape code regex for stripping ESP32 debug output
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]|\x1b\].*?\x07|\x1b\[.*?[a-zA-Z]")


def detect_esp32_port() -> Optional[str]:
    """Auto-detect ESP32 serial port."""
    ports = serial.tools.list_ports.comports()
    for port in ports:
        desc = (port.description or "").lower()
        dev = (port.device or "").lower()
        vid = port.vid or 0
        pid = port.pid or 0

        # ESP32-S3 USB Serial JTAG: VID=0x303A, PID=0x1001
        if vid == 0x303A and pid == 0x1001:
            return port.device
        # FTDI/CP2102 UART
        if vid in (0x0403, 0x10C4) and ("serial" in desc or "uart" in desc):
            return port.device
        # ttyACM / ttyUSB on Linux
        if "ttyacm" in dev or "ttyusb" in dev:
            return port.device
        # cu.usbserial / cu.usbmodem on macOS
        if "usbserial" in dev or "usbmodem" in dev:
            return port.device
        # Description-based
        if any(kw in desc for kw in ("jtag", "esp", "cp210", "ch340", "ftdi")):
            return port.device
    return None


class ESP32SerialCollector:
    """Collects CSI frames from ESP32 via USB Serial."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        serial_cfg = config.get("serial", {})
        coll_cfg = config.get("collection", {})

        self.port = serial_cfg.get("port", "auto")
        self.baud_rate = serial_cfg.get("baud_rate", 115200)
        self.reconnect_attempts = serial_cfg.get("reconnect_attempts", 10)
        self.reconnect_delay = serial_cfg.get("reconnect_delay", 2.0)
        self.buffer_size = coll_cfg.get("buffer_size", 256)

        self._serial_fd: Optional[int] = None
        self._serial_port: Optional[serial.Serial] = None
        self._running = False
        self._thread: Optional[Thread] = None
        self._buffer: deque = deque(maxlen=self.buffer_size)
        self._lock = Lock()

        # Stats
        self.packets_parsed = 0
        self.packets_dropped = 0
        self.packets_csi = 0
        self.is_connected = False

    def start(self):
        """Start the background collection thread."""
        if self._running:
            return
        self._running = True
        self._thread = Thread(target=self._collection_loop, daemon=True)
        self._thread.start()
        logger.info("ESP32 collector started")

    def stop(self):
        """Stop collection."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)
        self._close_serial()
        logger.info("ESP32 collector stopped")

    def get_frame(self) -> Optional[CSIFrame]:
        """Get the next available CSI frame (non-blocking)."""
        with self._lock:
            if self._buffer:
                return self._buffer.popleft()
        return None

    def set_channel(self, channel: int) -> bool:
        """Send channel change command to ESP32."""
        return self.send_command(f"CHANNEL {channel}")

    def send_command(self, cmd: str) -> bool:
        """Send an arbitrary command to ESP32 over serial."""
        if self._serial_port and self._serial_port.is_open:
            try:
                self._serial_port.write(f"{cmd}\n".encode())
                logger.info(f"Sent ESP32 command: {cmd}")
                return True
            except Exception as e:
                logger.error(f"Failed to send command '{cmd}': {e}")
        return False

    def _open_serial(self) -> bool:
        """Open serial connection to ESP32."""
        port = self.port
        if port == "auto":
            port = detect_esp32_port()
            if not port:
                logger.warning("No ESP32 detected")
                return False

        try:
            self._serial_port = serial.Serial(
                port=port,
                baudrate=self.baud_rate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=0.1,
            )
            self._serial_fd = self._serial_port.fileno()
            self.is_connected = True
            logger.info(f"Connected to ESP32 on {port}")
            return True
        except serial.SerialException as e:
            logger.error(f"Failed to open {port}: {e}")
            return False

    def _close_serial(self):
        """Close serial connection."""
        self.is_connected = False
        self._serial_fd = None
        if self._serial_port:
            try:
                self._serial_port.close()
            except Exception:
                pass
            self._serial_port = None

    def _collection_loop(self):
        """Background thread: read serial, parse CSI frames."""
        buf = ""
        reconnect_count = 0

        while self._running:
            if not self.is_connected:
                if not self._open_serial():
                    reconnect_count += 1
                    if reconnect_count >= self.reconnect_attempts:
                        logger.error(
                            f"Failed to connect after {reconnect_count} attempts"
                        )
                        time.sleep(self.reconnect_delay * 5)
                        reconnect_count = 0
                    else:
                        time.sleep(self.reconnect_delay)
                    continue
                reconnect_count = 0

            # Use os.read + select for ESP32-S3 USB Serial JTAG reliability
            try:
                if self._serial_fd is not None:
                    r, _, _ = select.select([self._serial_fd], [], [], 0.1)
                    if r:
                        data = os.read(self._serial_fd, 4096)
                        text = data.decode("utf-8", errors="replace")
                    else:
                        continue
                else:
                    continue
            except (OSError, serial.SerialException) as e:
                logger.warning(f"Serial read error: {e}")
                self._close_serial()
                continue

            # Strip ANSI codes
            text = ANSI_RE.sub("", text)
            buf += text

            # Process complete lines
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                line = line.strip()
                if not line:
                    continue

                try:
                    frame = self._parse_line(line)
                except Exception as e:
                    logger.warning(f"Unexpected parse error, dropping frame: {e}")
                    self.packets_dropped += 1
                    frame = None
                if frame is not None:
                    with self._lock:
                        self._buffer.append(frame)

    def _parse_line(self, line: str) -> Optional[CSIFrame]:
        """Parse a CSI_DATA line into a CSIFrame."""
        if not line.startswith("CSI_DATA,"):
            return None

        self.packets_parsed += 1
        parts = line.split(",")

        if len(parts) < 26:
            self.packets_dropped += 1
            return None

        try:
            mac = parts[2].strip()
            rssi = float(parts[3])
            bandwidth = int(parts[7])
            channel = int(parts[16])

            # Everything from field 25 onwards: CSI data [+ optional gain fields]
            tail = ",".join(parts[25:])

            agc_gain = 0
            fft_gain = 0
            compensate_gain = 1.0

            if "]" in tail:
                csi_part, _, gain_part = tail.partition("]")
                csi_raw = csi_part.replace("[", " ").strip()

                gain_fields = gain_part.strip().lstrip(",").split(",")
                if len(gain_fields) >= 3:
                    try:
                        agc_gain = int(gain_fields[0])
                        fft_gain = int(gain_fields[1])
                        compensate_gain = float(gain_fields[2])
                    except ValueError:
                        pass
            else:
                csi_raw = tail.replace("[", " ").replace("]", " ").strip()

            csi_values = []
            for val_str in csi_raw.split():
                val_str = val_str.strip()
                if not val_str:
                    continue
                try:
                    csi_values.append(int(val_str))
                except ValueError:
                    continue

            if len(csi_values) < 2:
                self.packets_dropped += 1
                return None

            n_pairs = len(csi_values) // 2
            imag = np.array(csi_values[0::2][:n_pairs], dtype=np.int16)
            real = np.array(csi_values[1::2][:n_pairs], dtype=np.int16)
            complex_csi = real.astype(np.float32) + 1j * imag.astype(np.float32)

            self.packets_csi += 1

            return CSIFrame(
                timestamp=time.time(),
                csi_data=complex_csi,
                rssi=rssi,
                mac_address=mac,
                channel=channel,
                bandwidth=bandwidth,
                agc_gain=agc_gain,
                fft_gain=fft_gain,
                compensate_gain=compensate_gain,
            )

        except (ValueError, IndexError, OverflowError):
            self.packets_dropped += 1
            return None
