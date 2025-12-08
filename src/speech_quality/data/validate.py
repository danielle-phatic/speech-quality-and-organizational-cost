"""Audio file validation and integrity checking.

Validates audio files for:
- Sample rate correctness
- Channel count
- File corruption
- Duration constraints
- Silence detection

Example:
    >>> from speech_quality.data.validate import AudioValidator
    >>> validator = AudioValidator()
    >>> is_valid, issues = validator.validate_file("audio.wav")
    >>> if not is_valid:
    ...     print(f"Issues found: {issues}")
"""

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import structlog

from speech_quality.core.config import get_config

logger = structlog.get_logger()


class ValidationIssue:
    """Represents a validation issue found in an audio file."""

    def __init__(self, severity: str, message: str, details: dict | None = None):
        """Initialize validation issue.

        Args:
            severity: 'error', 'warning', or 'info'
            message: Description of the issue
            details: Additional context
        """
        self.severity = severity
        self.message = message
        self.details = details or {}

    def __repr__(self) -> str:
        return f"{self.severity.upper()}: {self.message}"


class AudioValidator:
    """Validates audio files for quality and correctness."""

    def __init__(self):
        """Initialize validator with configuration."""
        self.config = get_config()
        self.processing_config = self.config.datasets.processing

    def validate_file(self, file_path: Path) -> tuple[bool, list[ValidationIssue]]:
        """Validate a single audio file.

        Args:
            file_path: Path to audio file

        Returns:
            Tuple of (is_valid, list of issues)

        Example:
            >>> validator = AudioValidator()
            >>> is_valid, issues = validator.validate_file(Path("audio.wav"))
            >>> print(f"Valid: {is_valid}, Issues: {len(issues)}")
        """
        issues = []

        # Check file exists
        if not file_path.exists():
            issues.append(ValidationIssue("error", "File does not exist"))
            return False, issues

        # Try to load file
        try:
            audio, sr = sf.read(file_path)
        except Exception as e:
            issues.append(
                ValidationIssue("error", "Failed to load audio file", {"exception": str(e)})
            )
            return False, issues

        # Validate sample rate
        expected_sr = self.processing_config.target_sample_rate
        if sr != expected_sr:
            issues.append(
                ValidationIssue(
                    "warning",
                    f"Sample rate mismatch: expected {expected_sr}, got {sr}",
                    {"expected": expected_sr, "actual": sr},
                )
            )

        # Validate channels
        if len(audio.shape) == 1:
            channels = 1
        else:
            channels = audio.shape[1]

        expected_channels = self.processing_config.target_channels
        if channels != expected_channels:
            issues.append(
                ValidationIssue(
                    "warning",
                    f"Channel count mismatch: expected {expected_channels}, got {channels}",
                    {"expected": expected_channels, "actual": channels},
                )
            )

        # Validate duration
        duration_sec = len(audio) / sr
        min_duration = self.processing_config.min_duration_sec
        max_duration = self.processing_config.max_duration_sec

        if duration_sec < min_duration:
            issues.append(
                ValidationIssue(
                    "warning",
                    f"Duration too short: {duration_sec:.2f}s < {min_duration}s",
                    {"duration_sec": duration_sec, "min_duration_sec": min_duration},
                )
            )

        if duration_sec > max_duration:
            issues.append(
                ValidationIssue(
                    "warning",
                    f"Duration too long: {duration_sec:.2f}s > {max_duration}s",
                    {"duration_sec": duration_sec, "max_duration_sec": max_duration},
                )
            )

        # Check for silence
        silence_issues = self._check_silence(audio, sr)
        issues.extend(silence_issues)

        # Check for clipping
        clipping_issues = self._check_clipping(audio)
        issues.extend(clipping_issues)

        # Check for DC offset
        dc_issues = self._check_dc_offset(audio)
        issues.extend(dc_issues)

        # Determine if valid (no errors, only warnings/info allowed)
        has_errors = any(issue.severity == "error" for issue in issues)
        is_valid = not has_errors

        if is_valid:
            logger.debug("file_validated", file=str(file_path), num_issues=len(issues))
        else:
            logger.warning("file_invalid", file=str(file_path), num_errors=len(issues))

        return is_valid, issues

    def _check_silence(self, audio: np.ndarray, sr: int) -> list[ValidationIssue]:
        """Check for excessive silence.

        Args:
            audio: Audio samples
            sr: Sample rate

        Returns:
            List of validation issues
        """
        issues = []

        # Calculate RMS energy in frames
        frame_length = int(0.1 * sr)  # 100ms frames
        hop_length = frame_length // 2

        rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length)[0]

        # Detect silent frames (below -60 dB)
        # Use lower threshold to accommodate degraded audio (e.g., NISQA)
        silence_threshold = 0.001  # -60 dB
        silent_frames = rms < silence_threshold

        # Calculate consecutive silence duration
        max_silence_sec = self.processing_config.max_silence_duration_sec
        max_silence_frames = int(max_silence_sec * sr / hop_length)

        current_silence = 0
        max_consecutive_silence = 0

        for is_silent in silent_frames:
            if is_silent:
                current_silence += 1
                max_consecutive_silence = max(max_consecutive_silence, current_silence)
            else:
                current_silence = 0

        if max_consecutive_silence > max_silence_frames:
            silence_duration = max_consecutive_silence * hop_length / sr
            issues.append(
                ValidationIssue(
                    "warning",
                    f"Excessive silence detected: {silence_duration:.2f}s",
                    {"max_silence_sec": silence_duration, "threshold_sec": max_silence_sec},
                )
            )

        # Check if entire file is silent (use max amplitude, not RMS frames)
        # This avoids false positives on heavily degraded but valid audio
        max_amplitude = np.max(np.abs(audio))
        if max_amplitude < 0.0001:  # Truly silent/empty file
            issues.append(ValidationIssue("error", "Entire file is silent"))
        elif np.all(silent_frames):
            # Low energy but not empty - just a warning for degraded audio
            issues.append(
                ValidationIssue(
                    "warning",
                    f"Very low audio energy (max amplitude: {max_amplitude:.4f})",
                    {"max_amplitude": max_amplitude},
                )
            )

        return issues

    def _check_clipping(self, audio: np.ndarray) -> list[ValidationIssue]:
        """Check for signal clipping.

        Args:
            audio: Audio samples

        Returns:
            List of validation issues
        """
        issues = []

        # Count samples at maximum amplitude
        clipped_samples = np.sum(np.abs(audio) >= 0.99)
        total_samples = len(audio)
        clipping_pct = (clipped_samples / total_samples) * 100

        if clipping_pct > 1.0:
            issues.append(
                ValidationIssue(
                    "warning",
                    f"Significant clipping detected: {clipping_pct:.2f}% of samples",
                    {"clipping_pct": clipping_pct, "clipped_samples": clipped_samples},
                )
            )
        elif clipping_pct > 0.1:
            issues.append(
                ValidationIssue(
                    "info",
                    f"Minor clipping detected: {clipping_pct:.2f}% of samples",
                    {"clipping_pct": clipping_pct},
                )
            )

        return issues

    def _check_dc_offset(self, audio: np.ndarray) -> list[ValidationIssue]:
        """Check for DC offset in signal.

        Args:
            audio: Audio samples

        Returns:
            List of validation issues
        """
        issues = []

        mean_value = np.mean(audio)

        # DC offset is significant if mean is > 0.01
        if abs(mean_value) > 0.01:
            issues.append(
                ValidationIssue(
                    "info",
                    f"DC offset detected: {mean_value:.4f}",
                    {"dc_offset": mean_value},
                )
            )

        return issues

    def validate_dataset(
        self,
        dataset_path: Path,
        file_pattern: str = "**/*.wav",
        max_files: int | None = None,
    ) -> dict:
        """Validate all files in a dataset.

        Args:
            dataset_path: Path to dataset directory
            file_pattern: Glob pattern for audio files
            max_files: Maximum number of files to validate (for testing)

        Returns:
            Dictionary with validation statistics

        Example:
            >>> validator = AudioValidator()
            >>> results = validator.validate_dataset(Path("data/raw/ljspeech"))
            >>> print(f"Valid files: {results['num_valid']}/{results['num_total']}")
        """
        audio_files = list(dataset_path.glob(file_pattern))
        if max_files:
            audio_files = audio_files[:max_files]

        if not audio_files:
            logger.warning("no_files_found", path=str(dataset_path), pattern=file_pattern)
            return {"num_total": 0, "num_valid": 0, "num_errors": 0, "files": []}

        valid_files = []
        invalid_files = []
        all_issues = []

        logger.info("validating_dataset", path=str(dataset_path), num_files=len(audio_files))

        for file_path in audio_files:
            is_valid, issues = self.validate_file(file_path)

            if is_valid:
                valid_files.append(str(file_path))
            else:
                invalid_files.append({"file": str(file_path), "issues": [str(i) for i in issues]})

            all_issues.extend(issues)

        results = {
            "num_total": len(audio_files),
            "num_valid": len(valid_files),
            "num_invalid": len(invalid_files),
            "num_errors": sum(1 for i in all_issues if i.severity == "error"),
            "num_warnings": sum(1 for i in all_issues if i.severity == "warning"),
            "valid_files": valid_files,
            "invalid_files": invalid_files,
        }

        logger.info(
            "validation_complete",
            total=results["num_total"],
            valid=results["num_valid"],
            invalid=results["num_invalid"],
        )

        return results
