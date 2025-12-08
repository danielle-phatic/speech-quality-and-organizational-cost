"""Bandwidth limiting degradations.

Simulates bandwidth constraints like telephone quality (300-3400 Hz)
and various VoIP conditions using frequency filtering.

Example:
    >>> from speech_quality.degradation.bandwidth import BandwidthLimiter
    >>> limiter = BandwidthLimiter()
    >>> limiter.apply_telephone_filter("input.wav", "output.wav")
"""

from pathlib import Path

import numpy as np
import soundfile as sf
import structlog
from scipy import signal

logger = structlog.get_logger()


class BandwidthLimiter:
    """Apply bandwidth limiting through frequency filtering."""

    def __init__(self):
        """Initialize bandwidth limiter."""
        pass

    def apply_bandpass_filter(
        self,
        audio: np.ndarray,
        sr: int,
        low_cutoff_hz: int,
        high_cutoff_hz: int,
        filter_order: int = 8,
    ) -> np.ndarray:
        """Apply bandpass filter to audio.

        Args:
            audio: Input audio samples
            sr: Sample rate
            low_cutoff_hz: Low frequency cutoff
            high_cutoff_hz: High frequency cutoff
            filter_order: Butterworth filter order

        Returns:
            Filtered audio

        Example:
            >>> limiter = BandwidthLimiter()
            >>> audio, sr = librosa.load("audio.wav")
            >>> filtered = limiter.apply_bandpass_filter(audio, sr, 300, 3400)
        """
        # Normalize frequencies to Nyquist frequency
        nyquist = sr / 2

        # Validate cutoff frequencies against Nyquist limit
        if low_cutoff_hz >= nyquist:
            raise ValueError(
                f"Low cutoff frequency ({low_cutoff_hz} Hz) must be less than "
                f"Nyquist frequency ({nyquist} Hz) for sample rate {sr} Hz"
            )
        if high_cutoff_hz >= nyquist:
            raise ValueError(
                f"High cutoff frequency ({high_cutoff_hz} Hz) must be less than "
                f"Nyquist frequency ({nyquist} Hz) for sample rate {sr} Hz"
            )
        if low_cutoff_hz <= 0:
            raise ValueError(f"Low cutoff frequency must be positive, got {low_cutoff_hz} Hz")
        if high_cutoff_hz <= low_cutoff_hz:
            raise ValueError(
                f"High cutoff ({high_cutoff_hz} Hz) must be greater than "
                f"low cutoff ({low_cutoff_hz} Hz)"
            )

        low = low_cutoff_hz / nyquist
        high = high_cutoff_hz / nyquist

        # Design Butterworth bandpass filter
        sos = signal.butter(filter_order, [low, high], btype="band", output="sos")

        # Apply filter
        filtered_audio = signal.sosfilt(sos, audio)

        return filtered_audio

    def apply_bandwidth_degradation(
        self,
        input_path: Path,
        output_path: Path,
        low_cutoff_hz: int,
        high_cutoff_hz: int,
        filter_order: int = 8,
    ) -> tuple[bool, float]:
        """Apply bandwidth limitation to audio file.

        Args:
            input_path: Path to input audio
            output_path: Path to save degraded audio
            low_cutoff_hz: Low frequency cutoff
            high_cutoff_hz: High frequency cutoff
            filter_order: Filter order

        Returns:
            Tuple of (success, actual_bandwidth_hz)

        Example:
            >>> limiter = BandwidthLimiter()
            >>> success, bw = limiter.apply_bandwidth_degradation(
            ...     Path("clean.wav"),
            ...     Path("telephone.wav"),
            ...     300, 3400
            ... )
        """
        try:
            # Load audio
            audio, sr = sf.read(input_path)

            # Apply bandpass filter
            filtered_audio = self.apply_bandpass_filter(
                audio, sr, low_cutoff_hz, high_cutoff_hz, filter_order
            )

            # Save degraded audio
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(output_path, filtered_audio, sr)

            # Calculate actual bandwidth
            actual_bandwidth = high_cutoff_hz - low_cutoff_hz

            logger.info(
                "bandwidth_degradation_applied",
                input=str(input_path),
                output=str(output_path),
                bandwidth_hz=f"{low_cutoff_hz}-{high_cutoff_hz}",
                actual_bandwidth_hz=actual_bandwidth,
            )

            return True, actual_bandwidth

        except Exception as e:
            logger.error("bandwidth_degradation_failed", error=str(e), input=str(input_path))
            return False, 0.0

    def apply_telephone_filter(self, input_path: Path, output_path: Path) -> bool:
        """Apply traditional telephone bandwidth (300-3400 Hz).

        Args:
            input_path: Path to input audio
            output_path: Path to save degraded audio

        Returns:
            True if successful
        """
        success, _ = self.apply_bandwidth_degradation(input_path, output_path, 300, 3400)
        return success

    def apply_voip_filter(
        self, input_path: Path, output_path: Path, quality: str = "medium"
    ) -> bool:
        """Apply VoIP bandwidth filtering.

        Args:
            input_path: Path to input audio
            output_path: Path to save degraded audio
            quality: 'low' (50-7000 Hz), 'medium' (50-12000 Hz), or 'high' (50-14000 Hz)

        Returns:
            True if successful
        """
        # Note: Values must be below Nyquist (8000 Hz for 16kHz sample rate)
        bandwidth_map = {"low": (50, 7000), "medium": (50, 7000), "high": (50, 7500)}

        if quality not in bandwidth_map:
            logger.error("invalid_voip_quality", quality=quality)
            return False

        low_hz, high_hz = bandwidth_map[quality]
        success, _ = self.apply_bandwidth_degradation(input_path, output_path, low_hz, high_hz)
        return success
