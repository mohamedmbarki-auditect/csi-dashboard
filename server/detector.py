"""Presence Detection Algorithms for CSI Server Dashboard v2.

Three detection methods:
  - MVSDetector: Moving Variance Segmentation (ESPectre, robust)
  - IsolationForestDetector: sklearn anomaly detection (multi-feature)
  - DCNDetector: Deep Clustering Network with 2-phase live calibration

All detectors receive amplitude windows of shape (window_size, n_subcarriers).
"""

import logging
import numpy as np
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# =============================================================================
# Shared Data Types
# =============================================================================


@dataclass
class DetectionResult:
    """Result of presence detection for a single window."""

    probability: float  # 0.0–1.0, smoothed presence probability
    detected: bool  # True if probability > decision threshold (0.5)
    confidence: float  # raw confidence before EMA smoothing
    threshold: float  # current adaptive threshold value
    metric_value: float  # current metric (moving variance, anomaly score, etc.)
    metadata: Dict[str, Any] = field(default_factory=dict)


# =============================================================================
# Abstract Base
# =============================================================================


class BaseDetector(ABC):
    """Abstract base class for presence detectors."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config

    @property
    @abstractmethod
    def is_calibrated(self) -> bool:
        ...

    @property
    @abstractmethod
    def calibration_progress(self) -> float:
        ...

    @abstractmethod
    def calibrate(self, amplitude_window: np.ndarray) -> None:
        """Collect calibration data. Called while not calibrated."""
        ...

    @abstractmethod
    def detect(self, amplitude_window: np.ndarray) -> DetectionResult:
        """Run detection on a full amplitude window. Returns DetectionResult."""
        ...

    @abstractmethod
    def reset(self) -> None:
        """Clear all internal state."""
        ...


# =============================================================================
# MVS Detector — Moving Variance Segmentation
# =============================================================================


class MVSDetector(BaseDetector):
    """Moving Variance Segmentation detector.

    Algorithm (from ESPectre):
      1. Compute spatial turbulence (std across subcarriers) for each frame
      2. Store in circular buffer of size window_size
      3. Compute moving variance (variance of the turbulence buffer)
      4. Compare to adaptive threshold derived from empty-room calibration
      5. Probability = min(1.0, moving_variance / threshold), smoothed with EMA
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        det_cfg = config.get("detection", {}).get("mvs", {})

        self.window_size: int = det_cfg.get("window_size", 75)
        self.threshold_factor: float = det_cfg.get("threshold_factor", 1.1)
        self.threshold_mode: str = det_cfg.get("threshold_mode", "auto")
        self.calibration_samples: int = det_cfg.get("calibration_samples", 700)
        self.ema_alpha: float = 0.3  # probability smoothing

        # Turbulence circular buffer
        self._turb_buffer: deque = deque(maxlen=self.window_size)
        self._moving_variance: float = 0.0
        self._smoothed_probability: float = 0.0

        # Calibration
        self._calibration_buffer: List[float] = []
        self._is_calibrated: bool = False
        self._adaptive_threshold: Optional[float] = None

    @property
    def is_calibrated(self) -> bool:
        return self._is_calibrated

    @property
    def calibration_progress(self) -> float:
        if self._is_calibrated:
            return 1.0
        return min(1.0, len(self._calibration_buffer) / self.calibration_samples)

    def _spatial_turbulence(self, amp_window: np.ndarray) -> float:
        """Std across subcarriers for the latest frame in the window."""
        if amp_window.ndim == 2:
            return float(np.std(amp_window[-1]))
        return float(np.std(amp_window))

    def _compute_moving_variance(self) -> float:
        """Two-pass variance of the turbulence buffer."""
        if len(self._turb_buffer) < 2:
            return 0.0
        arr = np.array(self._turb_buffer)
        arr = arr[np.isfinite(arr)]
        if len(arr) < 2:
            return 0.0
        return float(np.var(arr))

    def calibrate(self, amplitude_window: np.ndarray) -> None:
        if self._is_calibrated:
            return

        turb = self._spatial_turbulence(amplitude_window)
        self._turb_buffer.append(turb)

        if len(self._turb_buffer) >= self.window_size:
            mv = self._compute_moving_variance()
            self._calibration_buffer.append(mv)

        if len(self._calibration_buffer) >= self.calibration_samples:
            cal = np.array(self._calibration_buffer)
            if self.threshold_mode == "min":
                self._adaptive_threshold = float(np.max(cal))
            else:  # 'auto'
                p95 = np.percentile(cal, 95)
                self._adaptive_threshold = float(p95 * self.threshold_factor)
            self._is_calibrated = True
            logger.info(
                f"MVS calibrated: threshold={self._adaptive_threshold:.6f} "
                f"({len(self._calibration_buffer)} samples)"
            )

    def detect(self, amplitude_window: np.ndarray) -> DetectionResult:
        turb = self._spatial_turbulence(amplitude_window)
        self._turb_buffer.append(turb)

        if len(self._turb_buffer) >= self.window_size:
            self._moving_variance = self._compute_moving_variance()
        else:
            self._moving_variance = 0.0

        threshold = self._adaptive_threshold or 1e-10
        raw_prob = min(1.0, self._moving_variance / threshold) if threshold > 0 else 0.0

        # EMA smoothing
        self._smoothed_probability = (
            self.ema_alpha * raw_prob
            + (1 - self.ema_alpha) * self._smoothed_probability
        )

        return DetectionResult(
            probability=self._smoothed_probability,
            detected=self._smoothed_probability > 0.5,
            confidence=raw_prob,
            threshold=threshold,
            metric_value=self._moving_variance,
            metadata={
                "algorithm": "MVS",
                "spatial_turbulence": turb,
                "moving_variance": self._moving_variance,
                "buffer_fill": len(self._turb_buffer),
            },
        )

    def reset(self) -> None:
        self._turb_buffer.clear()
        self._calibration_buffer.clear()
        self._is_calibrated = False
        self._adaptive_threshold = None
        self._moving_variance = 0.0
        self._smoothed_probability = 0.0


# =============================================================================
# Isolation Forest Detector
# =============================================================================


class IsolationForestDetector(BaseDetector):
    """Unsupervised anomaly detection via sklearn IsolationForest.

    Feature vector: [std, iqr, entropy, kurtosis] per window.
    Calibration: collect N feature vectors from empty room → fit model.
    Detection: predict + score_samples → probability via sigmoid mapping.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        det_cfg = config.get("detection", {}).get("isolation_forest", {})

        self.n_estimators: int = det_cfg.get("n_estimators", 100)
        self.contamination: float = det_cfg.get("contamination", 0.05)
        self.calibration_samples: int = det_cfg.get("calibration_samples", 500)
        self.feature_names: List[str] = det_cfg.get(
            "features", ["std", "iqr", "entropy", "kurtosis"]
        )
        self.ema_alpha: float = 0.3

        self._calibration_features: List[List[float]] = []
        self._is_calibrated: bool = False
        self._clf = None
        self._smoothed_probability: float = 0.0
        self._anomaly_score: float = 0.0
        self._clf_class = None

    def _ensure_sklearn(self):
        if self._clf_class is None:
            from sklearn.ensemble import IsolationForest

            self._clf_class = IsolationForest

    @property
    def is_calibrated(self) -> bool:
        return self._is_calibrated

    @property
    def calibration_progress(self) -> float:
        if self._is_calibrated:
            return 1.0
        return min(1.0, len(self._calibration_features) / self.calibration_samples)

    @staticmethod
    def _extract_features(amp: np.ndarray) -> Dict[str, float]:
        """Extract statistical features from amplitude window."""
        if amp.ndim == 2:
            data = amp.flatten()
        else:
            data = amp
        std = float(np.std(data))
        q75, q25 = np.percentile(data, [75, 25])
        iqr = float(q75 - q25)
        # Shannon entropy
        hist, _ = np.histogram(data, bins=10, density=False)
        hist = hist[hist > 0]
        probs = hist / hist.sum()
        entropy = float(-np.sum(probs * np.log2(probs))) if len(hist) > 0 else 0.0
        from scipy import stats as sp_stats

        kurtosis = float(sp_stats.kurtosis(data, fisher=True))
        return {"std": std, "iqr": iqr, "entropy": entropy, "kurtosis": kurtosis}

    def _feature_vector(self, amp: np.ndarray) -> List[float]:
        feats = self._extract_features(amp)
        return [feats.get(n, 0.0) for n in self.feature_names]

    def calibrate(self, amplitude_window: np.ndarray) -> None:
        if self._is_calibrated:
            return
        vec = self._feature_vector(amplitude_window)
        self._calibration_features.append(vec)
        if len(self._calibration_features) >= self.calibration_samples:
            self._finalize()

    def _finalize(self) -> None:
        self._ensure_sklearn()
        X = np.array(self._calibration_features)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        self._clf = self._clf_class(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            max_samples=min(256, len(X)),
            random_state=42,
            n_jobs=1,
        )
        self._clf.fit(X)
        self._is_calibrated = True
        logger.info(
            f"IsolationForest calibrated: {self.n_estimators} trees, "
            f"{len(self._calibration_features)} samples"
        )

    def detect(self, amplitude_window: np.ndarray) -> DetectionResult:
        feats = self._extract_features(amplitude_window)

        if not self._is_calibrated or self._clf is None:
            return DetectionResult(
                probability=0.0,
                detected=False,
                confidence=0.0,
                threshold=0.0,
                metric_value=0.0,
                metadata={
                    "algorithm": "IsolationForest",
                    "calibrating": True,
                    "samples": len(self._calibration_features),
                    "target": self.calibration_samples,
                    **feats,
                },
            )

        vec = self._feature_vector(amplitude_window)
        X = np.nan_to_num(np.array([vec]), nan=0.0, posinf=0.0, neginf=0.0)

        prediction = int(self._clf.predict(X)[0])
        raw_score = float(self._clf.score_samples(X)[0])
        self._anomaly_score = raw_score

        # score_samples: lower = more anomalous; decision boundary ≈ -0.5
        # Map to 0-1 probability via sigmoid-like transform
        is_anomaly = prediction == -1
        if is_anomaly:
            raw_prob = min(1.0, max(0.0, 1.0 - (raw_score + 0.5)))
        else:
            raw_prob = min(1.0, max(0.0, 0.5 + raw_score))

        self._smoothed_probability = (
            self.ema_alpha * raw_prob
            + (1 - self.ema_alpha) * self._smoothed_probability
        )

        return DetectionResult(
            probability=self._smoothed_probability,
            detected=self._smoothed_probability > 0.5,
            confidence=raw_prob,
            threshold=0.0,  # IF uses internal decision function
            metric_value=raw_score,
            metadata={
                "algorithm": "IsolationForest",
                "anomaly_score": raw_score,
                "prediction": prediction,
                **feats,
            },
        )

    def reset(self) -> None:
        self._calibration_features.clear()
        self._is_calibrated = False
        self._clf = None
        self._smoothed_probability = 0.0
        self._anomaly_score = 0.0


# =============================================================================
# DCN Detector — Deep Clustering Network (2-Phase Calibration)
# =============================================================================


class DCNDetector(BaseDetector):
    """Deep Clustering Network with 2-phase live calibration.

    Based on Tahir et al. (ICMLA 2023): unsupervised motion detection
    via joint reconstruction + clustering optimization.

    Button-controlled calibration:
      IDLE → (click "Record Empty") → COLLECTING_EMPTY
      COLLECTING_EMPTY → (click "Stop") → EMPTY_DONE
      EMPTY_DONE → (click "Record Movement") → COLLECTING_OCCUPIED
      COLLECTING_OCCUPIED → (click "Stop") → READY_TRAIN
      READY_TRAIN → (click "Train") → TRAINING → (auto) → CALIBRATED

    Architecture:
      Encoder: input → 100 → 500 → 10 (latent)
      Decoder: 10 → 500 → 100 → input
      Clustering: K-Means(K=2) on latent space

    Preprocessing per window:
      normalize by first frame → 2D DFT → log10(|DFT|+1) → central crop → flatten
    """

    PHASE_IDLE = 0
    PHASE_COLLECTING_EMPTY = 1
    PHASE_EMPTY_DONE = 2
    PHASE_COLLECTING_OCCUPIED = 3
    PHASE_READY_TRAIN = 4
    PHASE_TRAINING = 5
    PHASE_CALIBRATED = 6

    PHASE_NAMES = {
        0: "idle",
        1: "collecting_empty",
        2: "empty_done",
        3: "collecting_occupied",
        4: "ready_train",
        5: "training",
        6: "calibrated",
    }

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        det_cfg = config.get("detection", {}).get("dcn", {})

        self.min_phase1_samples: int = det_cfg.get("min_phase1_samples", 30)
        self.min_phase2_samples: int = det_cfg.get("min_phase2_samples", 30)
        self.latent_dim: int = det_cfg.get("latent_dim", 10)
        self.n_clusters: int = det_cfg.get("n_clusters", 2)
        self.epochs: int = det_cfg.get("epochs", 50)
        self.batch_size: int = det_cfg.get("batch_size", 32)
        self.lr: float = det_cfg.get("lr", 1e-3)
        self.crop_h: int = det_cfg.get("crop_h", 26)
        self.crop_w: int = det_cfg.get("crop_w", 38)
        self.ema_alpha: float = 0.3

        # Calibration state
        self.phase: int = self.PHASE_IDLE
        self._phase1_windows: List[np.ndarray] = []
        self._phase2_windows: List[np.ndarray] = []
        self._is_calibrated: bool = False
        self._smoothed_probability: float = 0.0

        # Model (created during training)
        self._autoencoder = None  # (encoder, decoder)
        self._kmeans = None
        self._presence_cluster: Optional[int] = None
        self._mean: Optional[np.ndarray] = None
        self._std: Optional[np.ndarray] = None

        self._torch = None
        self._nn = None

        self._train_epoch: int = 0
        self._train_loss: float = 0.0
        self._train_error: Optional[str] = None

    @property
    def is_calibrated(self) -> bool:
        return self._is_calibrated

    @property
    def calibration_progress(self) -> float:
        prog = self.get_calibration_progress()
        return prog.get("overall", 0.0)

    def get_calibration_progress(self) -> Dict[str, Any]:
        """Detailed phase-aware calibration progress."""
        if self._is_calibrated or self.phase == self.PHASE_CALIBRATED:
            return {
                "phase": self.PHASE_CALIBRATED,
                "phase_name": "calibrated",
                "overall": 1.0,
                "phase1_samples": len(self._phase1_windows),
                "phase2_samples": len(self._phase2_windows),
                "is_calibrated": True,
            }
        p1 = len(self._phase1_windows)
        p2 = len(self._phase2_windows)
        result = {
            "phase": self.phase,
            "phase_name": self.PHASE_NAMES.get(self.phase, "unknown"),
            "overall": 0.0,
            "phase1_samples": p1,
            "phase2_samples": p2,
            "is_calibrated": False,
        }
        if self.phase == self.PHASE_TRAINING:
            result["overall"] = self._train_epoch / max(1, self.epochs)
            result["train_epoch"] = self._train_epoch
            result["train_total"] = self.epochs
            result["train_loss"] = round(self._train_loss, 4)
            if self._train_error:
                result["train_error"] = self._train_error
        return result

    def set_phase(self, phase: int) -> None:
        """Advance DCN calibration state machine. Each transition is gated."""
        if phase == self.PHASE_COLLECTING_EMPTY and self.phase == self.PHASE_IDLE:
            self._phase1_windows.clear()
            self.phase = self.PHASE_COLLECTING_EMPTY
            logger.info("DCN: collecting empty-room samples (click Stop to finish)")
        # Stop collecting empty-room samples
        elif phase == self.PHASE_EMPTY_DONE and self.phase == self.PHASE_COLLECTING_EMPTY:
            if len(self._phase1_windows) < self.min_phase1_samples:
                logger.warning(
                    f"DCN: need at least {self.min_phase1_samples} empty samples, "
                    f"got {len(self._phase1_windows)}"
                )
                return
            self.phase = self.PHASE_EMPTY_DONE
            logger.info(
                f"DCN: empty-room done ({len(self._phase1_windows)} samples)"
            )
        # Start collecting occupied-room samples
        elif phase == self.PHASE_COLLECTING_OCCUPIED and self.phase == self.PHASE_EMPTY_DONE:
            self._phase2_windows.clear()
            self.phase = self.PHASE_COLLECTING_OCCUPIED
            logger.info("DCN: collecting occupied-room samples (click Stop to finish)")
        # Stop collecting occupied-room samples
        elif phase == self.PHASE_READY_TRAIN and self.phase == self.PHASE_COLLECTING_OCCUPIED:
            if len(self._phase2_windows) < self.min_phase2_samples:
                logger.warning(
                    f"DCN: need at least {self.min_phase2_samples} movement samples, "
                    f"got {len(self._phase2_windows)}"
                )
                return
            self.phase = self.PHASE_READY_TRAIN
            logger.info(
                f"DCN: occupied-room done ({len(self._phase2_windows)} samples). Ready to train."
            )
        # Start training
        elif phase == self.PHASE_TRAINING and self.phase == self.PHASE_READY_TRAIN:
            self.phase = self.PHASE_TRAINING
            self._train_epoch = 0
            self._train_loss = 0.0
            self._train_error = None
            logger.info("DCN: training...")
        # Reset
        elif phase == self.PHASE_IDLE:
            self.reset()
            logger.info("DCN reset to idle")

    def _ensure_torch(self):
        if self._torch is not None:
            return
        import torch
        import torch.nn as nn

        self._torch = torch
        self._nn = nn

    def _preprocess_window(self, amp: np.ndarray) -> np.ndarray:
        """Normalize → 2D DFT → log compress → central crop → flatten."""
        data = amp.copy()
        if data.ndim == 1:
            data = data.reshape(1, -1)
        ref = data[:, 0:1]
        ref = np.where(np.abs(ref) < 1e-10, 1.0, ref)
        data = data / ref
        dft = np.fft.fft2(data)
        mag = np.log10(np.abs(dft) + 1.0)
        h, w = mag.shape
        ch, cw = min(self.crop_h, h), min(self.crop_w, w)
        hs, ws = (h - ch) // 2, (w - cw) // 2
        cropped = mag[hs : hs + ch, ws : ws + cw]
        flat = cropped.flatten()
        return np.clip(flat, -10, 10)

    def _build_autoencoder(self, input_dim: int):
        torch = self._torch
        nn = self._nn

        class Encoder(nn.Module):
            def __init__(self, in_dim, latent):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(in_dim, 100),
                    nn.ReLU(),
                    nn.Linear(100, 500),
                    nn.ReLU(),
                    nn.Linear(500, latent),
                )

            def forward(self, x):
                return self.net(x)

        class Decoder(nn.Module):
            def __init__(self, latent, out_dim):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(latent, 500),
                    nn.ReLU(),
                    nn.Linear(500, 100),
                    nn.ReLU(),
                    nn.Linear(100, out_dim),
                )

            def forward(self, x):
                return self.net(x)

        return Encoder(input_dim, self.latent_dim), Decoder(
            self.latent_dim, input_dim
        )

    def calibrate(self, amplitude_window: np.ndarray) -> None:
        if self._is_calibrated:
            return

        if self.phase == self.PHASE_COLLECTING_EMPTY:
            processed = self._preprocess_window(amplitude_window)
            self._phase1_windows.append(processed)
        elif self.phase == self.PHASE_COLLECTING_OCCUPIED:
            processed = self._preprocess_window(amplitude_window)
            self._phase2_windows.append(processed)

    def _train(self) -> None:
        try:
            self._do_train()
        except Exception as e:
            self._train_error = str(e)
            self.phase = self.PHASE_READY_TRAIN
            logger.error(f"DCN training failed: {e}")

    def _do_train(self) -> None:
        self._ensure_torch()
        torch = self._torch
        nn = self._nn

        all_w = self._phase1_windows + self._phase2_windows
        X = np.array(all_w)
        X = np.nan_to_num(X, nan=0.0, posinf=10.0, neginf=-10.0)

        self._mean = X.mean(axis=0)
        self._std = X.std(axis=0)
        self._std[self._std < 1e-10] = 1.0
        X_norm = (X - self._mean) / self._std

        input_dim = X_norm.shape[1]
        encoder, decoder = self._build_autoencoder(input_dim)

        X_t = torch.tensor(X_norm, dtype=torch.float32)
        dataset = torch.utils.data.TensorDataset(X_t)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True
        )

        optimizer = torch.optim.Adam(
            list(encoder.parameters()) + list(decoder.parameters()), lr=self.lr
        )
        mse = nn.MSELoss()

        encoder.train()
        decoder.train()
        for epoch in range(self.epochs):
            total_loss = 0.0
            for (batch,) in loader:
                latent = encoder(batch)
                recon = decoder(latent)
                loss = mse(recon, batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            self._train_epoch = epoch + 1
            self._train_loss = total_loss
            logger.info(f"DCN epoch {epoch+1}/{self.epochs}, loss={total_loss:.4f}")

        # Latent representations
        encoder.eval()
        with torch.no_grad():
            all_latent = encoder(X_t).numpy()

        # K-Means
        from sklearn.cluster import KMeans

        self._kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        labels = self._kmeans.fit_predict(all_latent)

        # Determine presence cluster: higher variance = more turbulent = presence
        cluster_vars = []
        for c in range(self.n_clusters):
            mask = labels == c
            var = float(np.var(all_latent[mask])) if mask.sum() > 0 else 0.0
            cluster_vars.append((c, var))
        self._presence_cluster = max(cluster_vars, key=lambda x: x[1])[0]

        self._autoencoder = (encoder, decoder)
        self._is_calibrated = True
        self.phase = self.PHASE_CALIBRATED
        logger.info(f"DCN calibrated. Presence cluster={self._presence_cluster}")

    def detect(self, amplitude_window: np.ndarray) -> DetectionResult:
        if not self._is_calibrated or self._autoencoder is None:
            return DetectionResult(
                probability=0.0,
                detected=False,
                confidence=0.0,
                threshold=0.0,
                metric_value=0.0,
                metadata={
                    "algorithm": "DCN",
                    "phase": self.phase,
                    "phase_name": self.PHASE_NAMES.get(self.phase, "unknown"),
                    "empty_samples": len(self._phase1_windows),
                    "occupied_samples": len(self._phase2_windows),
                },
            )

        torch = self._torch
        encoder, decoder = self._autoencoder

        processed = self._preprocess_window(amplitude_window)
        processed = np.nan_to_num(processed, nan=0.0, posinf=10.0, neginf=-10.0)
        x = (processed - self._mean) / self._std
        x_t = torch.tensor(x, dtype=torch.float32).unsqueeze(0)

        encoder.eval()
        decoder.eval()
        with torch.no_grad():
            latent = encoder(x_t).numpy()
            recon = decoder(torch.tensor(latent, dtype=torch.float32))
            recon_error = float(torch.mean((recon - x_t) ** 2).item())

        cluster = int(self._kmeans.predict(latent)[0])
        is_presence = cluster == self._presence_cluster

        # Distance-based probability
        distances = self._kmeans.transform(latent)[0]
        if len(distances) >= 2:
            sorted_d = np.sort(distances)
            margin = (sorted_d[1] - sorted_d[0]) / (sorted_d[1] + 1e-10)
            raw_prob = min(1.0, max(0.0, margin * 2))
        else:
            raw_prob = 0.5

        if not is_presence:
            raw_prob = 1.0 - raw_prob

        self._smoothed_probability = (
            self.ema_alpha * raw_prob
            + (1 - self.ema_alpha) * self._smoothed_probability
        )

        return DetectionResult(
            probability=self._smoothed_probability,
            detected=self._smoothed_probability > 0.5,
            confidence=raw_prob,
            threshold=0.0,
            metric_value=recon_error,
            metadata={
                "algorithm": "DCN",
                "cluster": cluster,
                "presence_cluster": self._presence_cluster,
                "recon_error": recon_error,
                "latent_norm": float(np.linalg.norm(latent)),
            },
        )

    def reset(self) -> None:
        self.phase = self.PHASE_IDLE
        self._phase1_windows.clear()
        self._phase2_windows.clear()
        self._is_calibrated = False
        self._autoencoder = None
        self._kmeans = None
        self._presence_cluster = None
        self._mean = None
        self._std = None
        self._smoothed_probability = 0.0


# =============================================================================
# Factory
# =============================================================================


DETECTOR_REGISTRY = {
    "mvs": MVSDetector,
    "isolation_forest": IsolationForestDetector,
    "dcn": DCNDetector,
}


def create_detector(method: str, config: Dict[str, Any]) -> BaseDetector:
    """Factory: create a detector by name."""
    cls = DETECTOR_REGISTRY.get(method)
    if cls is None:
        raise ValueError(
            f"Unknown detector '{method}'. Available: {list(DETECTOR_REGISTRY.keys())}"
        )
    return cls(config)
