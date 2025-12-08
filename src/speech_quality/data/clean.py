"""Audio cleaning and preprocessing.

Performs:
- Resampling to target sample rate
- Mono conversion
- Silence trimming
- Normalization
- Metadata standardization

Example:
    >>> from speech_quality.data.clean import AudioCleaner
    >>> cleaner = AudioCleaner()
    >>> cleaner.clean_file("input.wav", "output.wav")
"""

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import structlog

from speech_quality.core.config import get_config

logger = structlog.get_logger()


class AudioCleaner:
    """Clean and preprocess audio files."""

    def __init__(self):
        """Initialize cleaner with configuration."""
        self.config = get_config()
        self.processing_config = self.config.datasets.processing

    def clean_audio(
        self,
        audio: np.ndarray,
        sr: int,
        normalize: bool = True,
        trim_silence: bool = False,
        remove_dc_offset: bool = True,
    ) -> tuple[np.ndarray, int]:
        """Clean audio data.

        Args:
            audio: Input audio samples
            sr: Sample rate
            normalize: Whether to normalize amplitude
            trim_silence: Whether to trim leading/trailing silence
            remove_dc_offset: Whether to remove DC offset

        Returns:
            Tuple of (cleaned audio, sample rate)

        Example:
            >>> cleaner = AudioCleaner()
            >>> audio, sr = librosa.load("audio.wav", sr=None)
            >>> clean_audio, sr = cleaner.clean_audio(audio, sr)
        """
        # Remove DC offset
        if remove_dc_offset:
            audio = audio - np.mean(audio)

        # Convert to mono if needed
        if len(audio.shape) > 1:
            audio = librosa.to_mono(audio.T)

        # Resample if needed
        target_sr = self.processing_config.target_sample_rate
        if sr != target_sr:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
            sr = target_sr

        # Trim silence
        if trim_silence:
            audio, _ = librosa.effects.trim(audio, top_db=40)

        # Normalize
        if normalize:
            max_val = np.abs(audio).max()
            if max_val > 0:
                # Normalize to -3 dB to avoid clipping
                target_peak = 0.707  # -3 dB
                audio = audio * (target_peak / max_val)

        return audio, sr

    def clean_file(
        self,
        input_path: Path,
        output_path: Path,
        normalize: bool = True,
        trim_silence: bool = False,
    ) -> bool:
        """Clean a single audio file.

        Args:
            input_path: Path to input audio file
            output_path: Path to save cleaned audio
            normalize: Whether to normalize amplitude
            trim_silence: Whether to trim silence

        Returns:
            True if successful, False otherwise

        Example:
            >>> cleaner = AudioCleaner()
            >>> success = cleaner.clean_file(
            ...     Path("raw/audio.wav"),
            ...     Path("processed/audio.wav")
            ... )
        """
        try:
            # Load audio
            audio, sr = librosa.load(input_path, sr=None)

            # Clean
            clean_audio, sr = self.clean_audio(
                audio, sr, normalize=normalize, trim_silence=trim_silence
            )

            # Save
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(output_path, clean_audio, sr, subtype="PCM_16")

            logger.info("file_cleaned", input=str(input_path), output=str(output_path))
            return True

        except Exception as e:
            logger.error("cleaning_failed", input=str(input_path), error=str(e))
            return False

    def clean_dataset(
        self,
        input_dir: Path,
        output_dir: Path,
        file_pattern: str = "**/*.wav",
        normalize: bool = True,
        trim_silence: bool = False,
        max_files: int | None = None,
    ) -> dict:
        """Clean all files in a dataset.

        Args:
            input_dir: Input dataset directory
            output_dir: Output directory for cleaned files
            file_pattern: Glob pattern for audio files
            normalize: Whether to normalize amplitude
            trim_silence: Whether to trim silence
            max_files: Maximum number of files to process (for testing)

        Returns:
            Dictionary with cleaning statistics

        Example:
            >>> cleaner = AudioCleaner()
            >>> results = cleaner.clean_dataset(
            ...     Path("data/raw/ljspeech"),
            ...     Path("data/processed/ljspeech")
            ... )
        """
        audio_files = list(input_dir.glob(file_pattern))
        if max_files:
            audio_files = audio_files[:max_files]

        if not audio_files:
            logger.warning("no_files_found", path=str(input_dir), pattern=file_pattern)
            return {"num_total": 0, "num_success": 0, "num_failed": 0}

        num_success = 0
        num_failed = 0

        logger.info("cleaning_dataset", num_files=len(audio_files))

        for input_path in audio_files:
            # Preserve directory structure
            relative_path = input_path.relative_to(input_dir)
            output_path = output_dir / relative_path

            success = self.clean_file(input_path, output_path, normalize, trim_silence)

            if success:
                num_success += 1
            else:
                num_failed += 1

        results = {
            "num_total": len(audio_files),
            "num_success": num_success,
            "num_failed": num_failed,
        }

        logger.info(
            "cleaning_complete",
            total=results["num_total"],
            success=results["num_success"],
            failed=results["num_failed"],
        )

        return results
