"""Data models for CSI Server Dashboard v2."""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import numpy as np


@dataclass
class CSIFrame:
    """A single CSI frame from ESP32."""

    timestamp: float
    csi_data: np.ndarray  # Complex CSI (int8 interleaved parsed to complex64)
    rssi: float
    mac_address: str
    channel: int
    bandwidth: int
    agc_gain: int = 0              # Raw AGC gain from esp_csi_gain_ctrl
    fft_gain: int = 0              # Raw FFT gain from esp_csi_gain_ctrl
    compensate_gain: float = 1.0   # Compensation factor applied on-device
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def amplitude(self) -> np.ndarray:
        return np.abs(self.csi_data)

    @property
    def phase(self) -> np.ndarray:
        return np.angle(self.csi_data)

    @property
    def n_subcarriers(self) -> int:
        return len(self.csi_data)


@dataclass
class ProcessedFrame:
    """A processed CSI frame with extracted features."""

    timestamp: float
    amplitude: np.ndarray  # Per-subcarrier amplitude
    phase: np.ndarray  # Per-subcarrier phase (raw)
    phase_delta: Optional[np.ndarray] = None  # Phase delta from previous frame
    phase_centered: Optional[np.ndarray] = None  # Phase referenced to center subcarrier
    rssi: float = 0.0
    rssi_smoothed: float = 0.0
    mac_address: str = ""
    channel: int = 0


@dataclass
class WindowFeatures:
    """Features extracted from a sliding window of CSI frames."""

    timestamp: float
    mean_amplitude: float
    std_amplitude: float
    variance: float
    spatial_turbulence: float  # Std across subcarriers
    entropy: float  # Shannon entropy of amplitude distribution
    kurtosis: float
    skewness: float
    iqr: float  # Inter-quartile range
    spectral_entropy: float  # Entropy of FFT magnitudes
    rssi_mean: float
    detection_score: float = 0.0
    presence_detected: bool = False
    confidence: float = 0.0


@dataclass
class DashboardUpdate:
    """Data packet sent to the frontend via WebSocket."""

    type: str  # "spectrum" | "features" | "detection" | "status"
    timestamp: float
    data: Dict[str, Any]


@dataclass
class SettingsState:
    """Current settings state, synchronized between backend and frontend."""

    detector: str = "mvs"
    threshold_mode: str = "auto"
    threshold_factor: float = 1.1
    enable_hampel: bool = False
    enable_lowpass: bool = False
    lowpass_cutoff: float = 11.0
    enable_reorder: bool = False
    enable_carrier_null: bool = False
    enable_phase_unwrap: bool = False
    enable_agc: bool = False
    enable_phase_center: bool = True
    enable_rssi_smooth: bool = False
    subcarrier_algorithm: str = "nbvi"
    band_size: int = 12
    wifi_channel: Optional[int] = None
    entropy_bins: int = 10
