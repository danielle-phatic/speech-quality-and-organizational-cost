"""Configuration management using Pydantic models.

This module provides type-safe configuration loading and validation for all
system components using Pydantic models.

Example:
    >>> config = Config.load()
    >>> print(config.datasets.ljspeech.sample_rate)
    22050
"""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator


class DatasetConfig(BaseModel):
    """Configuration for a single dataset."""

    name: str
    description: str
    url: str
    version: str
    license: str
    sample_rate: int
    channels: int
    local_path: str
    use_case: str
    file_format: str | None = "wav"
    total_duration_hours: float | None = None
    num_samples: int | None = None
    mos_range: list[float] | None = None
    degradation_types: list[str] | None = None
    download_note: str | None = None
    max_samples: int | None = None


class ProcessingConfig(BaseModel):
    """Audio processing settings."""

    target_sample_rate: int = 16000
    target_channels: int = 1
    audio_format: str = "wav"
    bit_depth: int = 16
    min_duration_sec: float = 1.0
    max_duration_sec: float = 30.0
    max_silence_duration_sec: float = 2.0
    batch_size: int = 100
    num_workers: int = 4
    checkpoint_every: int = 500


class DatasetsConfigRoot(BaseModel):
    """Root configuration for all datasets."""

    datasets: dict[str, DatasetConfig]
    processing: ProcessingConfig


class CodecConfig(BaseModel):
    """Codec degradation configuration."""

    type: str
    bitrate_kbps: float
    sample_rate: int
    description: str
    use_case: str


class BandwidthConfig(BaseModel):
    """Bandwidth limiting configuration."""

    name: str
    low_cutoff_hz: int
    high_cutoff_hz: int
    filter_order: int
    description: str
    reference: str

    # Standard sample rate for this project (from ProcessingConfig)
    _STANDARD_SAMPLE_RATE: int = 16000

    @model_validator(mode="after")
    def validate_nyquist(self) -> "BandwidthConfig":
        """Validate cutoff frequencies against Nyquist limit."""
        nyquist = self._STANDARD_SAMPLE_RATE / 2  # 8000 Hz

        if self.low_cutoff_hz <= 0:
            raise ValueError(
                f"Bandwidth config '{self.name}': low_cutoff_hz must be positive, "
                f"got {self.low_cutoff_hz}"
            )
        if self.high_cutoff_hz <= self.low_cutoff_hz:
            raise ValueError(
                f"Bandwidth config '{self.name}': high_cutoff_hz ({self.high_cutoff_hz}) "
                f"must be greater than low_cutoff_hz ({self.low_cutoff_hz})"
            )
        if self.high_cutoff_hz >= nyquist:
            raise ValueError(
                f"Bandwidth config '{self.name}': high_cutoff_hz ({self.high_cutoff_hz} Hz) "
                f"must be less than Nyquist frequency ({nyquist} Hz) for "
                f"{self._STANDARD_SAMPLE_RATE} Hz sample rate"
            )
        return self


class NoiseConfig(BaseModel):
    """Noise addition configuration."""

    type: str
    snr_db: float
    description: str
    num_speakers: int | None = None
    noise_profile: str | None = None


class NetworkConfig(BaseModel):
    """Network impairment configuration."""

    type: str
    description: str
    loss_rate: float | None = None
    packet_size_ms: int | None = None
    jitter_ms: int | None = None
    buffer_ms: int | None = None


class ValidationConfig(BaseModel):
    """Degradation validation settings."""

    generate_spectrograms: bool = True
    verify_bandwidth: bool = True
    bandwidth_tolerance_pct: float = 5.0
    verify_snr: bool = True
    snr_tolerance_db: float = 2.0


class OutputConfig(BaseModel):
    """Degradation output settings."""

    format: str = "wav"
    bit_depth: int = 16
    save_intermediate: bool = False
    compression_level: int = 0


class PipelineConfig(BaseModel):
    """Degradation pipeline configuration."""

    combinations: dict[str, list[list[str]]]
    validation: ValidationConfig
    output: OutputConfig


class DegradationsConfig(BaseModel):
    """Root configuration for degradations."""

    codecs: dict[str, CodecConfig]
    bandwidth: dict[str, BandwidthConfig]
    noise: dict[str, NoiseConfig]
    network: dict[str, NetworkConfig]


class DegradationConfigRoot(BaseModel):
    """Root configuration for degradation system."""

    degradations: DegradationsConfig
    pipeline: PipelineConfig


class FeatureConfig(BaseModel):
    """Configuration for a feature extraction method."""

    description: str
    aggregate: list[str] | None = None
    reference: str | None = None


class MFCCConfig(FeatureConfig):
    """MFCC-specific configuration."""

    n_mfcc: int = 13
    n_fft: int = 2048
    hop_length: int = 512
    n_mels: int = 40
    fmin: int = 0
    fmax: int = 8000


class SpectralConfig(FeatureConfig):
    """Spectral feature configuration."""

    n_fft: int = 2048
    hop_length: int = 512
    roll_percent: float | None = None
    n_bands: int | None = None
    fmin: int | None = None


class PitchConfig(FeatureConfig):
    """Pitch feature configuration."""

    f0_min_hz: int = 75
    f0_max_hz: int = 600
    time_step: float = 0.01


class FormantConfig(FeatureConfig):
    """Formant extraction configuration."""

    max_formant_hz: int = 5500
    num_formants: int = 5
    window_length: float = 0.025
    time_step: float = 0.01
    formants_to_extract: list[int] = Field(default_factory=lambda: [1, 2, 3])


class AcousticFeatures(BaseModel):
    """Acoustic feature extraction settings."""

    mfcc: MFCCConfig
    spectral_centroid: SpectralConfig
    spectral_bandwidth: SpectralConfig
    spectral_rolloff: SpectralConfig
    spectral_contrast: SpectralConfig
    spectral_flux: SpectralConfig
    zero_crossing_rate: FeatureConfig
    rms_energy: FeatureConfig


class ProsodicFeatures(BaseModel):
    """Prosodic feature extraction settings."""

    pitch: PitchConfig
    formants: FormantConfig
    jitter: FeatureConfig
    shimmer: FeatureConfig
    hnr: FeatureConfig


class ExtractionConfig(BaseModel):
    """Feature extraction processing settings."""

    sample_rate: int = 16000
    normalize_audio: bool = True
    remove_silence: bool = False
    batch_size: int = 50
    num_workers: int = 4
    checkpoint_every: int = 100
    database: str = "data/features.duckdb"
    table_name: str = "features"


class ScalingConfig(BaseModel):
    """Feature scaling configuration."""

    method: str = "standard"
    fit_on: str = "train"
    save_scaler: bool = True
    scaler_path: str = "models/feature_scaler.pkl"


class FeaturesConfigRoot(BaseModel):
    """Root configuration for features."""

    features: dict[str, Any]
    extraction: ExtractionConfig
    selection: dict[str, Any] | None = None
    engineering: dict[str, Any] | None = None


class CommunicationMetrics(BaseModel):
    """Communication effectiveness metrics configuration."""

    clarity_index: dict[str, Any]
    comprehension_rate: dict[str, Any]
    misunderstanding_probability: dict[str, Any]


class ProductivityMetrics(BaseModel):
    """Productivity impact metrics configuration."""

    meeting_effectiveness: dict[str, Any]
    rework_probability: dict[str, Any]
    clarification_time: dict[str, Any]


class CostMetrics(BaseModel):
    """Cost estimation configuration."""

    hourly_rates: dict[str, Any]
    productivity_loss: dict[str, Any]
    rework_cost: dict[str, Any]
    annual_per_employee: dict[str, Any]


class EmployeeExperienceMetrics(BaseModel):
    """Employee experience metrics configuration."""

    cognitive_load_index: dict[str, Any]
    frustration_likelihood: dict[str, Any]
    preference_score: dict[str, Any]


class BusinessMetricsRoot(BaseModel):
    """Root configuration for business metrics."""

    business_metrics: dict[str, Any]
    scenarios: dict[str, Any] | None = None
    sensitivity: dict[str, Any] | None = None
    reporting: dict[str, Any] | None = None


class Config:
    """Main configuration class that loads all YAML configs."""

    def __init__(
        self,
        datasets: DatasetsConfigRoot,
        degradation: DegradationConfigRoot,
        features: FeaturesConfigRoot,
        business_metrics: BusinessMetricsRoot,
    ):
        self.datasets = datasets
        self.degradation = degradation
        self.features = features
        self.business_metrics = business_metrics

    @classmethod
    def load(cls, config_dir: Path | None = None) -> "Config":
        """Load all configuration files.

        Args:
            config_dir: Path to configuration directory. Defaults to ./config

        Returns:
            Config object with all configurations loaded

        Example:
            >>> config = Config.load()
            >>> print(config.datasets.datasets['ljspeech'].name)
            'LJ Speech Dataset'
        """
        if config_dir is None:
            config_dir = Path(__file__).parent.parent.parent.parent / "config"

        # Load YAML files
        with open(config_dir / "datasets.yaml") as f:
            datasets_data = yaml.safe_load(f)

        with open(config_dir / "degradation.yaml") as f:
            degradation_data = yaml.safe_load(f)

        with open(config_dir / "features.yaml") as f:
            features_data = yaml.safe_load(f)

        with open(config_dir / "business_metrics.yaml") as f:
            business_data = yaml.safe_load(f)

        # Parse into Pydantic models
        datasets_config = DatasetsConfigRoot(**datasets_data)
        degradation_config = DegradationConfigRoot(**degradation_data)
        features_config = FeaturesConfigRoot(**features_data)
        business_config = BusinessMetricsRoot(**business_data)

        return cls(
            datasets=datasets_config,
            degradation=degradation_config,
            features=features_config,
            business_metrics=business_config,
        )

    def get_dataset_config(self, dataset_name: str) -> DatasetConfig:
        """Get configuration for a specific dataset.

        Args:
            dataset_name: Name of the dataset (e.g., 'ljspeech', 'nisqa')

        Returns:
            DatasetConfig for the specified dataset

        Raises:
            KeyError: If dataset not found
        """
        return self.datasets.datasets[dataset_name]

    def get_codec_config(self, codec_name: str) -> CodecConfig:
        """Get configuration for a specific codec.

        Args:
            codec_name: Name of the codec (e.g., 'mp3_64k', 'opus_32k')

        Returns:
            CodecConfig for the specified codec
        """
        return self.degradation.degradations.codecs[codec_name]

    def get_bandwidth_config(self, bandwidth_name: str) -> BandwidthConfig:
        """Get configuration for a specific bandwidth setting.

        Args:
            bandwidth_name: Name of bandwidth (e.g., 'telephone', 'voip_low')

        Returns:
            BandwidthConfig for the specified setting
        """
        return self.degradation.degradations.bandwidth[bandwidth_name]


# Singleton instance
_config_instance: Config | None = None


def get_config() -> Config:
    """Get the singleton configuration instance.

    Returns:
        Config: The global configuration instance

    Example:
        >>> config = get_config()
        >>> print(config.datasets.processing.target_sample_rate)
        16000
    """
    global _config_instance
    if _config_instance is None:
        _config_instance = Config.load()
    return _config_instance
