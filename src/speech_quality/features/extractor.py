"""Main feature extraction orchestrator.

Extracts acoustic, prosodic, and perceptual features from audio files
and stores them in DuckDB for efficient retrieval.

Example:
    >>> from speech_quality.features.extractor import FeatureExtractor
    >>> extractor = FeatureExtractor()
    >>> features = extractor.extract_from_file("audio.wav")
"""

from pathlib import Path
from typing import Any

import librosa
import numpy as np
import parselmouth
import soundfile as sf
import structlog
from tqdm import tqdm

from speech_quality.core.config import get_config
from speech_quality.core.database import DatabaseManager

logger = structlog.get_logger()


class FeatureExtractor:
    """Extract comprehensive audio features for MOS prediction."""

    def __init__(self, db_path: str = "data/features.duckdb"):
        """Initialize feature extractor.

        Args:
            db_path: Path to DuckDB database
        """
        self.config = get_config()
        self.db = DatabaseManager(db_path)
        self.feature_config = self.config.features.features

    def extract_acoustic_features(self, audio: np.ndarray, sr: int) -> dict[str, Any]:
        """Extract acoustic features using librosa.

        Args:
            audio: Audio samples
            sr: Sample rate

        Returns:
            Dictionary of acoustic features
        """
        features = {}

        # MFCCs
        mfcc_config = self.feature_config.get("acoustic", {}).get("mfcc", {})
        mfccs = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=mfcc_config.get("n_mfcc", 13),
            n_fft=mfcc_config.get("n_fft", 2048),
            hop_length=mfcc_config.get("hop_length", 512),
        )
        features["mfcc_mean"] = np.mean(mfccs, axis=1).tolist()
        features["mfcc_std"] = np.std(mfccs, axis=1).tolist()
        features["mfcc_min"] = np.min(mfccs, axis=1).tolist()
        features["mfcc_max"] = np.max(mfccs, axis=1).tolist()

        # Delta MFCCs (first derivative) - captures temporal dynamics
        delta_mfccs = librosa.feature.delta(mfccs)
        features["mfcc_delta_mean"] = np.mean(delta_mfccs, axis=1).tolist()
        features["mfcc_delta_std"] = np.std(delta_mfccs, axis=1).tolist()

        # Delta-delta MFCCs (second derivative) - captures acceleration
        delta2_mfccs = librosa.feature.delta(mfccs, order=2)
        features["mfcc_delta2_mean"] = np.mean(delta2_mfccs, axis=1).tolist()
        features["mfcc_delta2_std"] = np.std(delta2_mfccs, axis=1).tolist()

        # Spectral features
        n_fft = 2048
        hop_length = 512

        # Spectral centroid
        centroid = librosa.feature.spectral_centroid(
            y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length
        )[0]
        features["spectral_centroid_mean"] = float(np.mean(centroid))
        features["spectral_centroid_std"] = float(np.std(centroid))

        # Spectral bandwidth
        bandwidth = librosa.feature.spectral_bandwidth(
            y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length
        )[0]
        features["spectral_bandwidth_mean"] = float(np.mean(bandwidth))
        features["spectral_bandwidth_std"] = float(np.std(bandwidth))

        # Spectral rolloff
        rolloff = librosa.feature.spectral_rolloff(
            y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length
        )[0]
        features["spectral_rolloff_mean"] = float(np.mean(rolloff))
        features["spectral_rolloff_std"] = float(np.std(rolloff))

        # Spectral contrast
        contrast = librosa.feature.spectral_contrast(
            y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length
        )
        features["spectral_contrast_mean"] = np.mean(contrast, axis=1).tolist()
        features["spectral_contrast_std"] = np.std(contrast, axis=1).tolist()

        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(audio, frame_length=n_fft, hop_length=hop_length)[
            0
        ]
        features["zero_crossing_rate_mean"] = float(np.mean(zcr))
        features["zero_crossing_rate_std"] = float(np.std(zcr))

        # RMS energy
        rms = librosa.feature.rms(y=audio, frame_length=n_fft, hop_length=hop_length)[0]
        features["rms_energy_mean"] = float(np.mean(rms))
        features["rms_energy_std"] = float(np.std(rms))
        features["rms_energy_max"] = float(np.max(rms))

        return features

    def extract_prosodic_features(self, audio_path: Path) -> dict[str, Any]:
        """Extract prosodic features using Parselmouth (Praat).

        Args:
            audio_path: Path to audio file

        Returns:
            Dictionary of prosodic features
        """
        features = {}

        try:
            # Load with Parselmouth
            snd = parselmouth.Sound(str(audio_path))

            # Pitch (F0) features
            pitch = snd.to_pitch()
            pitch_values = pitch.selected_array["frequency"]
            pitch_values = pitch_values[pitch_values > 0]  # Remove unvoiced frames

            if len(pitch_values) > 0:
                features["f0_mean"] = float(np.mean(pitch_values))
                features["f0_std"] = float(np.std(pitch_values))
                features["f0_min"] = float(np.min(pitch_values))
                features["f0_max"] = float(np.max(pitch_values))
                features["f0_range"] = float(np.max(pitch_values) - np.min(pitch_values))
            else:
                features["f0_mean"] = 0.0
                features["f0_std"] = 0.0
                features["f0_min"] = 0.0
                features["f0_max"] = 0.0
                features["f0_range"] = 0.0

            # Formants
            try:
                formants = snd.to_formant_burg()
                f1_values = []
                f2_values = []
                f3_values = []

                for i in range(1, formants.get_number_of_frames() + 1):
                    f1 = formants.get_value_at_time(1, formants.get_time_from_frame_number(i))
                    f2 = formants.get_value_at_time(2, formants.get_time_from_frame_number(i))
                    f3 = formants.get_value_at_time(3, formants.get_time_from_frame_number(i))

                    if not np.isnan(f1):
                        f1_values.append(f1)
                    if not np.isnan(f2):
                        f2_values.append(f2)
                    if not np.isnan(f3):
                        f3_values.append(f3)

                features["formant_f1_mean"] = float(np.mean(f1_values)) if f1_values else 0.0
                features["formant_f1_std"] = float(np.std(f1_values)) if f1_values else 0.0
                features["formant_f2_mean"] = float(np.mean(f2_values)) if f2_values else 0.0
                features["formant_f2_std"] = float(np.std(f2_values)) if f2_values else 0.0
                features["formant_f3_mean"] = float(np.mean(f3_values)) if f3_values else 0.0
                features["formant_f3_std"] = float(np.std(f3_values)) if f3_values else 0.0
            except Exception as e:
                logger.debug("formant_extraction_failed", error=str(e), file=str(audio_path))
                features["formant_f1_mean"] = 0.0
                features["formant_f1_std"] = 0.0
                features["formant_f2_mean"] = 0.0
                features["formant_f2_std"] = 0.0
                features["formant_f3_mean"] = 0.0
                features["formant_f3_std"] = 0.0

            # Voice quality features
            try:
                point_process = parselmouth.praat.call(
                    snd, "To PointProcess (periodic, cc)", 75, 600
                )

                # Jitter
                jitter_local = parselmouth.praat.call(
                    point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3
                )
                jitter_rap = parselmouth.praat.call(
                    point_process, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3
                )
                features["jitter_local"] = (
                    float(jitter_local) if not np.isnan(jitter_local) else 0.0
                )
                features["jitter_rap"] = float(jitter_rap) if not np.isnan(jitter_rap) else 0.0

                # Shimmer
                shimmer_local = parselmouth.praat.call(
                    [snd, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6
                )
                shimmer_apq3 = parselmouth.praat.call(
                    [snd, point_process], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, 1.3, 1.6
                )
                features["shimmer_local"] = (
                    float(shimmer_local) if not np.isnan(shimmer_local) else 0.0
                )
                features["shimmer_apq3"] = (
                    float(shimmer_apq3) if not np.isnan(shimmer_apq3) else 0.0
                )
            except Exception as e:
                logger.debug("jitter_shimmer_extraction_failed", error=str(e), file=str(audio_path))
                features["jitter_local"] = 0.0
                features["jitter_rap"] = 0.0
                features["shimmer_local"] = 0.0
                features["shimmer_apq3"] = 0.0

            # Harmonics-to-Noise Ratio
            try:
                harmonicity = snd.to_harmonicity()
                hnr_values = harmonicity.values[
                    harmonicity.values != -200
                ]  # Remove undefined values
                features["hnr_mean"] = float(np.mean(hnr_values)) if len(hnr_values) > 0 else 0.0
            except Exception as e:
                logger.debug("hnr_extraction_failed", error=str(e), file=str(audio_path))
                features["hnr_mean"] = 0.0

        except Exception as e:
            logger.error("prosodic_extraction_failed", error=str(e), file=str(audio_path))
            # Return zeros for all features
            features = {
                "f0_mean": 0.0,
                "f0_std": 0.0,
                "f0_min": 0.0,
                "f0_max": 0.0,
                "f0_range": 0.0,
                "formant_f1_mean": 0.0,
                "formant_f1_std": 0.0,
                "formant_f2_mean": 0.0,
                "formant_f2_std": 0.0,
                "formant_f3_mean": 0.0,
                "formant_f3_std": 0.0,
                "jitter_local": 0.0,
                "jitter_rap": 0.0,
                "shimmer_local": 0.0,
                "shimmer_apq3": 0.0,
                "hnr_mean": 0.0,
            }

        return features

    def extract_perceptual_features(self, audio: np.ndarray, sr: int) -> dict[str, Any]:
        """Extract perceptual features.

        Args:
            audio: Audio samples
            sr: Sample rate

        Returns:
            Dictionary of perceptual features
        """
        features = {}

        # Effective bandwidth
        fft = np.fft.rfft(audio)
        power_spectrum = np.abs(fft) ** 2
        power_db = 10 * np.log10(power_spectrum + 1e-10)
        power_db = power_db - np.max(power_db)

        freqs = np.fft.rfftfreq(len(audio), 1 / sr)
        above_threshold = power_db > -40
        if np.any(above_threshold):
            features["effective_bandwidth_hz"] = float(
                freqs[above_threshold].max() - freqs[above_threshold].min()
            )
        else:
            features["effective_bandwidth_hz"] = 0.0

        # Spectral flatness
        flatness = librosa.feature.spectral_flatness(y=audio)[0]
        features["spectral_flatness_mean"] = float(np.mean(flatness))
        features["spectral_flatness_std"] = float(np.std(flatness))

        # Speech rate (simplified - based on RMS peaks)
        rms = librosa.feature.rms(y=audio)[0]
        threshold = np.mean(rms) + 0.5 * np.std(rms)
        peaks = rms > threshold
        transitions = np.diff(peaks.astype(int))
        num_syllables = np.sum(transitions == 1)
        duration_sec = len(audio) / sr
        features["speech_rate_sps"] = (
            float(num_syllables / duration_sec) if duration_sec > 0 else 0.0
        )

        # Dynamic range
        features["dynamic_range_db"] = float(
            20 * np.log10(np.max(np.abs(audio)) / (np.mean(np.abs(audio)) + 1e-10))
        )

        return features

    def extract_from_file(self, audio_path: Path) -> dict[str, Any]:
        """Extract all features from an audio file.

        Args:
            audio_path: Path to audio file

        Returns:
            Dictionary with all features

        Example:
            >>> extractor = FeatureExtractor()
            >>> features = extractor.extract_from_file(Path("audio.wav"))
            >>> print(f"Extracted {len(features)} features")
        """
        # Load audio
        audio, sr = sf.read(audio_path)

        # Mono conversion if needed
        if len(audio.shape) > 1:
            audio = librosa.to_mono(audio.T)

        # Extract all feature types
        features = {}
        features.update(self.extract_acoustic_features(audio, sr))
        features.update(self.extract_prosodic_features(audio_path))
        features.update(self.extract_perceptual_features(audio, sr))

        logger.debug("features_extracted", file=str(audio_path), num_features=len(features))

        return features

    def extract_and_store(
        self, audio_path: Path, file_id: str, dataset: str = "unknown"
    ) -> str | None:
        """Extract features and store in database.

        Args:
            audio_path: Path to audio file
            file_id: ID of the audio file in database
            dataset: Dataset name (e.g., 'ljspeech', 'nisqa')

        Returns:
            Feature ID if successful, None otherwise
        """
        try:
            # Load audio to get metadata
            audio, sr = librosa.load(audio_path, sr=None)
            duration_sec = len(audio) / sr

            # Determine if degraded from path
            is_degraded = "degraded" in str(audio_path).lower()

            # Insert audio file first (upsert to handle re-runs)
            self.db.upsert_audio_file(
                file_id=file_id,
                dataset=dataset,
                file_path=str(audio_path),
                duration_sec=duration_sec,
                sample_rate=sr,
                channels=1,
                is_degraded=is_degraded,
            )

            # Extract features (reuses already-loaded audio via extract_from_file)
            features = self.extract_from_file(audio_path)

            # Upsert features (overwrites on re-run)
            feature_id = self.db.upsert_features(file_id, features)

            logger.info("features_stored", feature_id=feature_id, file_id=file_id)
            return feature_id

        except Exception as e:
            logger.error("feature_extraction_failed", error=str(e), file=str(audio_path))
            return None

    def extract_batch(
        self,
        audio_dir: Path,
        file_pattern: str = "**/*.wav",
        max_files: int | None = None,
        dataset: str = "unknown",
    ) -> dict[str, int]:
        """Extract features from multiple files.

        Args:
            audio_dir: Directory with audio files
            file_pattern: Glob pattern
            max_files: Maximum number of files to process
            dataset: Dataset name (e.g., 'ljspeech', 'nisqa')

        Returns:
            Statistics dictionary
        """
        audio_files = list(audio_dir.glob(file_pattern))
        if max_files:
            audio_files = audio_files[:max_files]

        num_success = 0
        num_failed = 0

        logger.info("extracting_batch", num_files=len(audio_files), dataset=dataset)

        for audio_path in tqdm(audio_files, desc="Extracting features"):
            file_id = audio_path.stem
            feature_id = self.extract_and_store(audio_path, file_id, dataset=dataset)

            if feature_id:
                num_success += 1
            else:
                num_failed += 1

        results = {
            "num_total": len(audio_files),
            "num_success": num_success,
            "num_failed": num_failed,
        }

        logger.info("batch_extraction_complete", **results)

        return results
