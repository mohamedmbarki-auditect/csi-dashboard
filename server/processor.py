"""Signal Processing Pipeline for CSI Server Dashboard v2.

Processes raw CSI frames through a configurable filter pipeline,
extracts features including entropy, and manages sliding windows.
"""

import numpy as np
from scipy import signal as sp_signal, stats
from typing import Optional, Dict, Any, Tuple
from collections import deque
import math
import logging

from .models import CSIFrame, ProcessedFrame, WindowFeatures
from .detector import BaseDetector, DCNDetector, DetectionResult, create_detector

logger = logging.getLogger(__name__)


# =============================================================================
# Filter Classes (ported from v1, proven reliable)
# =============================================================================


class STOCorrector:
    """Removes mean Symbol Timing Offset from complex CSI."""

    def correct(self, complex_csi: np.ndarray) -> np.ndarray:
        n = len(complex_csi)
        sc_range = np.arange(n) - n // 2
        slope = np.angle(np.nansum(complex_csi[1:] * np.conj(complex_csi[:-1])))
        return complex_csi * np.exp(-1j * slope * sc_range)


class PhaseDeltaTracker:
    """Conjugate product phase delta: phi_t = arg(h_t * conj(h_{t-1}))."""

    def __init__(self):
        self.prev_csi: Optional[np.ndarray] = None

    def compute(self, complex_csi: np.ndarray) -> np.ndarray:
        if self.prev_csi is None or len(self.prev_csi) != len(complex_csi):
            self.prev_csi = complex_csi.copy()
            return np.zeros(len(complex_csi), dtype=np.float32)
        delta = np.angle(complex_csi * np.conj(self.prev_csi)).astype(np.float32)
        self.prev_csi = complex_csi.copy()
        return delta

    def reset(self):
        self.prev_csi = None


class SubcarrierReorderer:
    """Swap upper/lower halves for linear frequency order."""

    def reorder(self, data: np.ndarray) -> np.ndarray:
        half = len(data) // 2
        return np.concatenate([data[half:], data[:half]])


class CarrierNuller:
    """Zero guard carriers, interpolate DC."""

    GUARDS_20MHZ = [0, 1, 2, 3, 31, 32, 61, 62, 63]

    def null(self, amp: np.ndarray, phase: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        amp, phase = amp.copy(), phase.copy()
        guards = set(g for g in self.GUARDS_20MHZ if g < len(amp))
        for i in guards:
            if i < len(amp):
                amp[i] = 0
            if i < len(phase):
                phase[i] = 0
        # Interpolate DC
        dc = len(amp) // 2
        if dc in guards:
            left, right = dc - 1, dc + 1
            while left in guards and left >= 0:
                left -= 1
            while right in guards and right < len(amp):
                right += 1
            if 0 <= left and right < len(amp):
                amp[dc] = (amp[left] + amp[right]) / 2
                phase[dc] = np.angle(
                    (np.exp(1j * phase[left]) + np.exp(1j * phase[right])) / 2
                )
        return amp, phase


class AGCCompensator:
    """RSSI-based amplitude normalization.

    Compensates for ESP32 RX AGC by scaling amplitude so the total power
    matches what RSSI reports. Uses 10^(rssi/20) for amplitude (not /10),
    matching pyespargos. No arbitrary gain — values stay in natural units.
    """

    def compensate(self, amp: np.ndarray, rssi: float) -> np.ndarray:
        sq = np.sum(amp**2)
        if sq == 0:
            return amp
        s = np.sqrt(10 ** (rssi / 20.0) / sq)
        return amp * s


class PhaseCenterer:
    """References phase to the center (DC) subcarrier.

    Subtracts the center-subcarrier phase from all subcarriers so that
    the DC subcarrier is always at zero. Removes the global phase offset
    that varies arbitrarily between frames, making phase spectra meaningful.
    """

    def __init__(self, n_subcarriers: int = 52):
        self.center_idx = n_subcarriers // 2

    def center(self, phase: np.ndarray) -> np.ndarray:
        idx = min(self.center_idx, len(phase) - 1)
        return phase - phase[idx]


class RSSISmoother:
    """Exponential moving average for RSSI."""

    def __init__(self, alpha: float = 0.02):
        self.alpha = alpha
        self.value: Optional[float] = None

    def smooth(self, rssi: float) -> float:
        if self.value is None:
            self.value = float(rssi)
        else:
            self.value = self.alpha * rssi + (1 - self.alpha) * self.value
        return self.value

    def set_alpha(self, alpha: float):
        self.alpha = float(alpha)
        return self.value

    def reset(self):
        self.value = None


class LowPassFilter:
    """1st-order IIR Butterworth low-pass filter."""

    def __init__(self, cutoff_hz: float = 11.0, sample_rate_hz: float = 100.0):
        wc = math.tan(math.pi * cutoff_hz / sample_rate_hz)
        k = 1.0 + wc
        self.b0 = wc / k
        self.a1 = (wc - 1.0) / k
        self.x_prev = 0.0
        self.y_prev = 0.0
        self.initialized = False

    def filter_value(self, value: float) -> float:
        if not self.initialized:
            self.x_prev = value
            self.y_prev = value
            self.initialized = True
            return value
        y = self.b0 * value + self.b0 * self.x_prev - self.a1 * self.y_prev
        self.x_prev = value
        self.y_prev = y
        return y


class HampelFilter:
    """MAD-based outlier removal."""

    def __init__(self, window: int = 7, threshold: float = 5.0):
        self.window = window
        self.threshold = threshold
        self.buffer: deque = deque(maxlen=window)

    def filter_value(self, value: float) -> float:
        self.buffer.append(value)
        if len(self.buffer) < self.window:
            return value
        median = np.median(self.buffer)
        mad = np.median(np.abs(np.array(self.buffer) - median))
        if abs(value - median) > self.threshold * 1.4826 * mad:
            return float(median)
        return value


# =============================================================================
# Main Processor
# =============================================================================


class CSIProcessor:
    """Processes raw CSI frames through filter pipeline and extracts features."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        proc_cfg = config.get("processing", {})
        filt_cfg = proc_cfg.get("filters", {})

        self.n_subcarriers = proc_cfg.get("n_subcarriers", 52)
        self.window_size = proc_cfg.get("window_size", 75)
        self.entropy_bins = proc_cfg.get("entropy_bins", 10)

        # Initialize filters based on config
        self.sto_corrector = STOCorrector()
        self.phase_delta = PhaseDeltaTracker()
        self.reorderer = (
            SubcarrierReorderer() if filt_cfg.get("enable_reorder", False) else None
        )
        self.carrier_nuller = (
            CarrierNuller() if filt_cfg.get("enable_carrier_null", False) else None
        )
        self.agc_comp = AGCCompensator() if filt_cfg.get("enable_agc", False) else None
        self.phase_centerer = (
            PhaseCenterer(proc_cfg.get("n_subcarriers", 52))
            if filt_cfg.get("enable_phase_center", True)
            else None
        )
        self.rssi_smoother = (
            RSSISmoother(filt_cfg.get("rssi_alpha", 0.02))
            if filt_cfg.get("enable_rssi_smooth", False)
            else None
        )

        # Optional per-frame filters for detection values
        self.lowpass = (
            LowPassFilter(proc_cfg.get("lowpass_cutoff", 11.0))
            if proc_cfg.get("enable_lowpass", False)
            else None
        )
        self.hampel = (
            HampelFilter(
                proc_cfg.get("hampel_window", 7), proc_cfg.get("hampel_threshold", 5.0)
            )
            if proc_cfg.get("enable_hampel", False)
            else None
        )

        # Sliding window buffers
        self._amp_buffer: deque = deque(maxlen=self.window_size)
        self._rssi_buffer: deque = deque(maxlen=self.window_size)
        self._phase_buffer: deque = deque(maxlen=self.window_size)

        # Baseline calibration
        self._baseline_amp: Optional[np.ndarray] = None
        self._baseline_sum: Optional[np.ndarray] = None
        self._baseline_count = 0
        self._baseline_target = 100
        self._is_calibrated = False

        # Subcarrier count tracking (for shape-change detection)
        self._last_n_sub: int = 0

        # Detector version counter — incremented on shape change or method switch
        # prevents stale background training threads from overwriting fresh calibration
        self._detector_version: int = 0

        # Presence detection
        self._detection_method: str = config.get("detection", {}).get(
            "algorithm", "mvs"
        )
        self._detector: Optional[BaseDetector] = None
        self._last_detection: Optional[DetectionResult] = None
        self._init_detector()

    @property
    def is_calibrated(self) -> bool:
        return self._is_calibrated

    @property
    def calibration_progress(self) -> float:
        return min(1.0, self._baseline_count / self._baseline_target)

    def _init_detector(self):
        try:
            self._detector = create_detector(self._detection_method, self.config)
            logger.info(f"Detector initialized: {self._detection_method}")
        except ValueError as e:
            logger.warning(f"Failed to init detector: {e}")
            self._detector = None

    def set_detection_method(self, method: str):
        if method == self._detection_method and self._detector is not None:
            return
        self._detection_method = method
        self._detector = None
        self._last_detection = None
        self._detector_version += 1
        self._init_detector()

    def set_dcn_phase(self, phase: int):
        if isinstance(self._detector, DCNDetector):
            self._detector.set_phase(phase)

    @property
    def detector(self) -> Optional[BaseDetector]:
        return self._detector

    @property
    def last_detection(self) -> Optional[DetectionResult]:
        return self._last_detection

    def run_detection(self) -> Optional[DetectionResult]:
        if self._detector is None:
            return None
        window = self.get_window()
        if window is None:
            return None
        amp_window = window["amplitude"]

        # Guard: if window shape changed (subcarrier count), detector may be invalid
        if self._detector.is_calibrated:
            try:
                result = self._detector.detect(amp_window)
                self._last_detection = result
                return result
            except Exception as e:
                logger.warning(f"Detector error: {e}, resetting detector")
                try:
                    self._detector.reset()
                except Exception:
                    self._detector = None
                self._last_detection = None
                return None

        # Collect calibration
        try:
            self._detector.calibrate(amp_window)
        except Exception as e:
            logger.warning(f"Calibration error: {e}")
            return None
        result = self._detector.detect(amp_window)
        self._last_detection = result
        return result

    def reset(self):
        """Reset all state. Clears subcarrier lock so next frame re-establishes it."""
        self.phase_delta.reset()
        if self.rssi_smoother:
            self.rssi_smoother.reset()
        self._amp_buffer.clear()
        self._rssi_buffer.clear()
        self._phase_buffer.clear()
        self._baseline_amp = None
        self._baseline_sum = None
        self._baseline_count = 0
        self._is_calibrated = False
        self._last_n_sub = 0
        if self.phase_centerer:
            self.phase_centerer = PhaseCenterer(self.n_subcarriers)
        if self._detector:
            self._detector.reset()

    def process_frame(self, frame: CSIFrame) -> ProcessedFrame:
        """Process a single CSI frame through the filter pipeline."""
        csi = frame.csi_data.copy()

        # 1. STO correction on complex CSI
        csi = self.sto_corrector.correct(csi)

        # 2. Extract amplitude and phase
        amp = np.abs(csi)
        phase = np.angle(csi)

        # 3. Optional filters
        if self.reorderer:
            amp = self.reorderer.reorder(amp)
            phase = self.reorderer.reorder(phase)

        if self.carrier_nuller:
            amp, phase = self.carrier_nuller.null(amp, phase)

        if self.agc_comp:
            amp = self.agc_comp.compensate(amp, frame.rssi)

        # 4. Phase delta and center-referenced phase
        phase_delta = self.phase_delta.compute(csi)
        phase_centered = (
            self.phase_centerer.center(phase) if self.phase_centerer else phase
        )

        # 5. RSSI smoothing
        rssi_smoothed = frame.rssi
        if self.rssi_smoother:
            rssi_smoothed = self.rssi_smoother.smooth(frame.rssi)

        # 6. Baseline calibration
        if not self._is_calibrated:
            if self._baseline_sum is None or len(self._baseline_sum) != len(amp):
                self._baseline_sum = np.zeros_like(amp)
                self._baseline_count = 0
            self._baseline_sum += amp
            self._baseline_count += 1
            if self._baseline_count >= self._baseline_target:
                self._baseline_amp = self._baseline_sum / self._baseline_count
                self._is_calibrated = True
                logger.info(f"Processor calibrated with {self._baseline_count} frames")

        # 7. Add to sliding window
        n_sub = len(amp)
        if n_sub != self._last_n_sub:
            if self._last_n_sub != 0:
                logger.info(
                    f"Subcarrier count {self._last_n_sub} -> {n_sub}, clearing windows"
                )
            # Only reset shape-dependent state. Calibration self-adapts (line 389).
            self._amp_buffer.clear()
            self._phase_buffer.clear()
            self.phase_delta.reset()
            if self.phase_centerer:
                self.phase_centerer = PhaseCenterer(n_sub)
            if self._detector:
                try:
                    self._detector.reset()
                except Exception:
                    pass
                self._last_detection = None
            if isinstance(self._detector, DCNDetector):
                try:
                    self._detector.set_phase(DCNDetector.PHASE_COLLECTING_EMPTY)
                except Exception:
                    pass
            self._last_n_sub = n_sub
        self._amp_buffer.append(amp)
        self._rssi_buffer.append(frame.rssi)
        self._phase_buffer.append(phase)

        return ProcessedFrame(
            timestamp=frame.timestamp,
            amplitude=amp,
            phase=phase,
            phase_delta=phase_delta,
            phase_centered=phase_centered,
            rssi=frame.rssi,
            rssi_smoothed=rssi_smoothed,
            mac_address=frame.mac_address,
            channel=frame.channel,
        )

    def get_window(self) -> Optional[Dict[str, np.ndarray]]:
        """Get current sliding window data."""
        if len(self._amp_buffer) < 2:
            return None
        return {
            "amplitude": np.array(self._amp_buffer),  # (window, n_subcarriers)
            "phase": np.array(self._phase_buffer),
            "rssi": np.array(self._rssi_buffer),
        }

    def extract_features(self, processed: ProcessedFrame) -> WindowFeatures:
        """Extract features from current frame for time-series plots."""
        amp = processed.amplitude
        n = len(amp)

        # Basic statistics
        mean_amp = float(np.mean(amp))
        std_amp = float(np.std(amp))
        var_amp = float(np.var(amp))

        # Spatial turbulence: std across subcarriers
        spatial_turb = float(np.std(amp))

        # Shannon entropy of amplitude distribution
        entropy = self._shannon_entropy(amp)

        # Spectral entropy from FFT
        spectral_entropy = self._spectral_entropy(amp)

        # Higher-order statistics
        kurtosis = float(stats.kurtosis(amp, fisher=True))
        skewness = float(stats.skew(amp))

        # IQR
        q75, q25 = np.percentile(amp, [75, 25])
        iqr = float(q75 - q25)

        return WindowFeatures(
            timestamp=processed.timestamp,
            mean_amplitude=mean_amp,
            std_amplitude=std_amp,
            variance=var_amp,
            spatial_turbulence=spatial_turb,
            entropy=entropy,
            kurtosis=kurtosis,
            skewness=skewness,
            iqr=iqr,
            spectral_entropy=spectral_entropy,
            rssi_mean=processed.rssi_smoothed,
        )

    def _shannon_entropy(self, data: np.ndarray) -> float:
        """Compute Shannon entropy of data distribution."""
        if len(data) < 2:
            return 0.0
        hist, _ = np.histogram(data, bins=self.entropy_bins, density=False)
        hist = hist[hist > 0]  # Remove zeros
        if len(hist) == 0:
            return 0.0
        probs = hist / hist.sum()
        return float(-np.sum(probs * np.log2(probs)))

    def _spectral_entropy(self, data: np.ndarray) -> float:
        """Compute spectral entropy from FFT magnitudes."""
        if len(data) < 4:
            return 0.0
        fft_mag = np.abs(np.fft.rfft(data))[1:]  # Skip DC
        if len(fft_mag) == 0 or fft_mag.sum() == 0:
            return 0.0
        power = fft_mag**2
        power_norm = power / power.sum()
        power_norm = power_norm[power_norm > 0]
        return float(-np.sum(power_norm * np.log2(power_norm)))

    def update_settings(self, settings: Dict[str, Any]):
        """Update filter settings at runtime."""
        filt_cfg = self.config.get("processing", {}).get("filters", {})
        filt_cfg.update(settings)
        # Recreate filters that changed
        if "enable_agc" in settings:
            self.agc_comp = AGCCompensator() if settings["enable_agc"] else None
        if "enable_rssi_smooth" in settings:
            self.rssi_smoother = (
                RSSISmoother(filt_cfg.get("rssi_alpha", 0.02))
                if settings["enable_rssi_smooth"]
                else None
            )
        if "rssi_alpha" in settings and self.rssi_smoother is not None:
            self.rssi_smoother = RSSISmoother(float(settings["rssi_alpha"]))
        if "enable_reorder" in settings:
            self.reorderer = (
                SubcarrierReorderer() if settings["enable_reorder"] else None
            )
        if "enable_carrier_null" in settings:
            self.carrier_nuller = (
                CarrierNuller() if settings["enable_carrier_null"] else None
            )
        if "enable_phase_center" in settings:
            self.phase_centerer = (
                PhaseCenterer(self.n_subcarriers)
                if settings["enable_phase_center"]
                else None
            )
