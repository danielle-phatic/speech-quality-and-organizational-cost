"""Noise addition degradations.

Adds various types of noise to simulate real-world conditions:
- White noise at various SNR levels
- Babble noise (background conversations)
- Office ambient noise

Example:
    >>> from speech_quality.degradation.noise import NoiseAdder
    >>> adder = NoiseAdder()
    >>> adder.add_white_noise("input.wav", "output.wav", snr_db=15)
"""

from pathlib import Path

import numpy as np
import soundfile as sf
import structlog

logger = structlog.get_logger()


class NoiseAdder:
    """Add noise degradations to audio."""

    def __init__(self):
        """Initialize noise adder."""
        pass

    def calculate_noise_scale(self, audio: np.ndarray, target_snr_db: float) -> float:
        """Calculate noise scale factor for target SNR.

        Args:
            audio: Clean audio signal
            target_snr_db: Target signal-to-noise ratio in dB

        Returns:
            Noise scale factor

        Example:
            >>> adder = NoiseAdder()
            >>> audio, sr = librosa.load("audio.wav")
            >>> scale = adder.calculate_noise_scale(audio, 15.0)
        """
        # Calculate signal power
        signal_power = np.mean(audio**2)

        # Calculate target noise power from SNR
        # SNR_dB = 10 * log10(signal_power / noise_power)
        # noise_power = signal_power / 10^(SNR_dB / 10)
        noise_power = signal_power / (10 ** (target_snr_db / 10))

        # Noise scale is sqrt(noise_power) since we'll generate unit variance noise
        noise_scale = np.sqrt(noise_power)

        return noise_scale

    def add_white_noise(
        self, input_path: Path, output_path: Path, snr_db: float
    ) -> tuple[bool, float]:
        """Add white Gaussian noise at specified SNR.

        Args:
            input_path: Path to input audio
            output_path: Path to save noisy audio
            snr_db: Target signal-to-noise ratio in dB

        Returns:
            Tuple of (success, actual_snr_db)

        Example:
            >>> adder = NoiseAdder()
            >>> success, snr = adder.add_white_noise(
            ...     Path("clean.wav"),
            ...     Path("noisy.wav"),
            ...     snr_db=15
            ... )
        """
        try:
            # Load audio
            audio, sr = sf.read(input_path)

            # Calculate noise scale
            noise_scale = self.calculate_noise_scale(audio, snr_db)

            # Generate white noise
            noise = np.random.normal(0, noise_scale, len(audio))

            # Add noise to signal
            noisy_audio = audio + noise

            # Normalize if clipping occurs
            max_val = np.abs(noisy_audio).max()
            if max_val > 1.0:
                noisy_audio = noisy_audio / max_val * 0.99

            # Save noisy audio
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(output_path, noisy_audio, sr)

            # Calculate actual SNR
            signal_power = np.mean(audio**2)
            noise_power = np.mean(noise**2)
            actual_snr_db = 10 * np.log10(signal_power / noise_power)

            logger.info(
                "white_noise_added",
                input=str(input_path),
                output=str(output_path),
                target_snr_db=snr_db,
                actual_snr_db=actual_snr_db,
            )

            return True, actual_snr_db

        except Exception as e:
            logger.error("white_noise_failed", error=str(e), input=str(input_path))
            return False, 0.0

    def add_babble_noise(
        self,
        input_path: Path,
        output_path: Path,
        snr_db: float,
        num_speakers: int = 6,
    ) -> bool:
        """Add babble noise (simulated background conversations).

        Args:
            input_path: Path to input audio
            output_path: Path to save noisy audio
            snr_db: Target SNR in dB
            num_speakers: Number of background speakers to simulate

        Returns:
            True if successful

        Note:
            This is a simplified implementation using colored noise.
            For production, consider using actual babble noise recordings.
        """
        try:
            # Load audio
            audio, sr = sf.read(input_path)

            # Generate babble-like noise (pink noise approximation)
            # Pink noise has 1/f spectrum, more natural for speech
            noise_scale = self.calculate_noise_scale(audio, snr_db)

            # Generate white noise
            white_noise = np.random.normal(0, 1, len(audio))

            # Apply 1/f filtering to create pink noise (babble approximation)
            # Simple lowpass filter to simulate speech-like spectrum
            from scipy import signal

            # Design lowpass filter (speech-like spectrum up to ~4kHz)
            nyquist = sr / 2
            babble_cutoff_hz = 4000
            if babble_cutoff_hz >= nyquist:
                raise ValueError(
                    f"Babble noise filter cutoff ({babble_cutoff_hz} Hz) must be less than "
                    f"Nyquist frequency ({nyquist} Hz) for sample rate {sr} Hz"
                )
            cutoff = babble_cutoff_hz / nyquist
            b, a = signal.butter(4, cutoff, btype="low")

            # Apply filter
            pink_noise = signal.filtfilt(b, a, white_noise)

            # Scale to target SNR
            pink_noise = pink_noise / np.std(pink_noise) * noise_scale

            # Add noise to signal
            noisy_audio = audio + pink_noise

            # Normalize if clipping
            max_val = np.abs(noisy_audio).max()
            if max_val > 1.0:
                noisy_audio = noisy_audio / max_val * 0.99

            # Save
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(output_path, noisy_audio, sr)

            logger.info(
                "babble_noise_added",
                input=str(input_path),
                output=str(output_path),
                snr_db=snr_db,
                num_speakers=num_speakers,
            )

            return True

        except Exception as e:
            logger.error("babble_noise_failed", error=str(e), input=str(input_path))
            return False

    def add_office_ambient_noise(
        self, input_path: Path, output_path: Path, snr_db: float = 20
    ) -> bool:
        """Add office ambient noise (keyboard, HVAC, etc.).

        Args:
            input_path: Path to input audio
            output_path: Path to save noisy audio
            snr_db: Target SNR in dB (typically 15-25 for office)

        Returns:
            True if successful

        Note:
            Simplified implementation using low-frequency noise.
            For production, use actual office ambient recordings.
        """
        try:
            # Load audio
            audio, sr = sf.read(input_path)

            # Generate low-frequency noise (HVAC, rumble)
            noise_scale = self.calculate_noise_scale(audio, snr_db)

            white_noise = np.random.normal(0, 1, len(audio))

            # Apply lowpass filter for ambient rumble
            from scipy import signal

            nyquist = sr / 2
            ambient_cutoff_hz = 500
            if ambient_cutoff_hz >= nyquist:
                raise ValueError(
                    f"Ambient noise filter cutoff ({ambient_cutoff_hz} Hz) must be less than "
                    f"Nyquist frequency ({nyquist} Hz) for sample rate {sr} Hz"
                )
            cutoff = ambient_cutoff_hz / nyquist  # Low frequency rumble
            b, a = signal.butter(2, cutoff, btype="low")

            ambient_noise = signal.filtfilt(b, a, white_noise)

            # Scale
            ambient_noise = ambient_noise / np.std(ambient_noise) * noise_scale

            # Add to signal
            noisy_audio = audio + ambient_noise

            # Normalize
            max_val = np.abs(noisy_audio).max()
            if max_val > 1.0:
                noisy_audio = noisy_audio / max_val * 0.99

            # Save
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(output_path, noisy_audio, sr)

            logger.info(
                "ambient_noise_added",
                input=str(input_path),
                output=str(output_path),
                snr_db=snr_db,
            )

            return True

        except Exception as e:
            logger.error("ambient_noise_failed", error=str(e), input=str(input_path))
            return False
