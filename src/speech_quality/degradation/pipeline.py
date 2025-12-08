"""Degradation pipeline orchestration.

Orchestrates multiple degradation types to create realistic
combined degradations matching real-world scenarios.

Example:
    >>> from speech_quality.degradation.pipeline import DegradationPipeline
    >>> pipeline = DegradationPipeline()
    >>> pipeline.apply_degradation_chain(
    ...     "clean.wav",
    ...     "degraded.wav",
    ...     ["codec", "bandwidth", "noise"]
    ... )
"""

from pathlib import Path

import structlog
from tqdm import tqdm

from speech_quality.core.config import get_config
from speech_quality.core.database import DatabaseManager
from speech_quality.degradation.bandwidth import BandwidthLimiter
from speech_quality.degradation.codec import CodecDegrader
from speech_quality.degradation.network import NetworkDegrader
from speech_quality.degradation.noise import NoiseAdder

logger = structlog.get_logger()


class DegradationPipeline:
    """Orchestrate multiple degradation operations."""

    def __init__(self, db_path: str = "data/features.duckdb"):
        """Initialize degradation pipeline.

        Args:
            db_path: Path to database for storing degradation metadata
        """
        self.config = get_config()
        self.db = DatabaseManager(db_path)

        # Initialize degradation modules
        self.codec_degrader = CodecDegrader()
        self.bandwidth_limiter = BandwidthLimiter()
        self.noise_adder = NoiseAdder()
        self.network_degrader = NetworkDegrader()

    def apply_degradation_chain(
        self,
        input_path: Path,
        output_path: Path,
        degradation_types: list[str],
        codec_config: str | None = None,
        bandwidth_config: str | None = None,
        noise_config: str | None = None,
        network_config: str | None = None,
    ) -> str | None:
        """Apply a chain of degradations.

        Args:
            input_path: Path to clean audio
            output_path: Path to save degraded audio
            degradation_types: List of degradation types (e.g., ['codec', 'noise'])
            codec_config: Codec configuration name
            bandwidth_config: Bandwidth configuration name
            noise_config: Noise configuration name
            network_config: Network configuration name

        Returns:
            Degradation ID if successful, None otherwise

        Example:
            >>> pipeline = DegradationPipeline()
            >>> deg_id = pipeline.apply_degradation_chain(
            ...     Path("clean.wav"),
            ...     Path("degraded.wav"),
            ...     ["codec", "bandwidth", "noise"],
            ...     codec_config="opus_32k",
            ...     bandwidth_config="voip_low",
            ...     noise_config="white_15db"
            ... )
        """
        import shutil
        import tempfile

        # Create temporary working directory
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir_path = Path(tmp_dir)

            # Start with input file
            current_file = input_path
            step_count = 0

            degradation_params = {
                "codec": None,
                "codec_bitrate_kbps": None,
                "bandwidth_hz": None,
                "low_cutoff_hz": None,
                "high_cutoff_hz": None,
                "noise_type": None,
                "snr_db": None,
                "packet_loss_pct": None,
                "jitter_ms": None,
            }

            # Apply degradations in sequence
            for deg_type in degradation_types:
                step_count += 1
                intermediate_file = tmp_dir_path / f"step_{step_count}.wav"

                if deg_type == "codec" and codec_config:
                    config = self.config.degradation.degradations.codecs.get(codec_config)
                    if config:
                        success = self.codec_degrader.apply_codec_degradation(
                            current_file, intermediate_file, codec_config, config.model_dump()
                        )
                        if success:
                            degradation_params["codec"] = config.type
                            degradation_params["codec_bitrate_kbps"] = config.bitrate_kbps
                            current_file = intermediate_file

                elif deg_type == "bandwidth" and bandwidth_config:
                    config = self.config.degradation.degradations.bandwidth.get(bandwidth_config)
                    if config:
                        success, bw = self.bandwidth_limiter.apply_bandwidth_degradation(
                            current_file,
                            intermediate_file,
                            config.low_cutoff_hz,
                            config.high_cutoff_hz,
                            config.filter_order,
                        )
                        if success:
                            degradation_params["bandwidth_hz"] = (
                                f"{config.low_cutoff_hz}-{config.high_cutoff_hz}"
                            )
                            degradation_params["low_cutoff_hz"] = config.low_cutoff_hz
                            degradation_params["high_cutoff_hz"] = config.high_cutoff_hz
                            current_file = intermediate_file

                elif deg_type == "noise" and noise_config:
                    config = self.config.degradation.degradations.noise.get(noise_config)
                    if config:
                        if config.type == "white":
                            success, snr = self.noise_adder.add_white_noise(
                                current_file, intermediate_file, config.snr_db
                            )
                        elif config.type == "babble":
                            num_speakers = config.num_speakers or 6
                            success = self.noise_adder.add_babble_noise(
                                current_file, intermediate_file, config.snr_db, num_speakers
                            )
                        elif config.type == "ambient":
                            success = self.noise_adder.add_office_ambient_noise(
                                current_file, intermediate_file, config.snr_db
                            )
                        else:
                            success = False

                        if success:
                            degradation_params["noise_type"] = config.type
                            degradation_params["snr_db"] = config.snr_db
                            current_file = intermediate_file

                elif deg_type == "network" and network_config:
                    config = self.config.degradation.degradations.network.get(network_config)
                    if config:
                        if config.type == "packet_loss" and config.loss_rate is not None:
                            success, loss_rate = self.network_degrader.apply_packet_loss(
                                current_file,
                                intermediate_file,
                                config.loss_rate,
                                config.packet_size_ms or 20,
                            )
                            if success:
                                degradation_params["packet_loss_pct"] = loss_rate * 100
                                current_file = intermediate_file

                        elif config.type == "jitter" and config.jitter_ms is not None:
                            success = self.network_degrader.apply_jitter(
                                current_file,
                                intermediate_file,
                                config.jitter_ms,
                                config.buffer_ms or 50,
                            )
                            if success:
                                degradation_params["jitter_ms"] = config.jitter_ms
                                current_file = intermediate_file

            # Copy final result to output
            output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(current_file, output_path)

            # Extract source file ID from input path
            source_file_id = input_path.stem

            # Generate deterministic degradation ID including config names (allows idempotent re-runs)
            combo_name = "_".join(sorted(degradation_types))
            config_parts = []
            if codec_config:
                config_parts.append(codec_config)
            if bandwidth_config:
                config_parts.append(bandwidth_config)
            if noise_config:
                config_parts.append(noise_config)
            if network_config:
                config_parts.append(network_config)
            config_suffix = "_".join(config_parts) if config_parts else "default"
            degradation_id = f"deg_{source_file_id}_{combo_name}_{config_suffix}"

            # Store degradation metadata in database
            try:
                self.db.upsert_degradation(
                    degradation_id=degradation_id,
                    source_file_id=source_file_id,
                    **degradation_params,
                )

                logger.info(
                    "degradation_chain_applied",
                    degradation_id=degradation_id,
                    input=str(input_path),
                    output=str(output_path),
                    degradation_types=degradation_types,
                )

                return degradation_id

            except Exception as e:
                logger.error("degradation_metadata_save_failed", error=str(e))
                return degradation_id  # Still return ID even if DB save failed

    def generate_all_degradations(
        self,
        input_dir: Path,
        output_dir: Path,
        combination_level: str = "realistic",
        max_files: int | None = None,
    ) -> dict[str, int]:
        """Generate all configured degradation combinations.

        Args:
            input_dir: Directory with clean audio files
            output_dir: Directory to save degraded audio
            combination_level: 'basic', 'realistic', 'complex', or 'complete'
            max_files: Maximum number of files to process

        Returns:
            Dictionary with generation statistics

        Example:
            >>> pipeline = DegradationPipeline()
            >>> stats = pipeline.generate_all_degradations(
            ...     Path("data/processed/ljspeech"),
            ...     Path("data/degraded"),
            ...     combination_level="realistic"
            ... )
        """
        # Get combination configurations
        combinations = self.config.degradation.pipeline.combinations.get(combination_level, [])

        # Get input files
        audio_files = list(input_dir.glob("**/*.wav"))
        if max_files:
            audio_files = audio_files[:max_files]

        if not audio_files:
            logger.warning("no_audio_files_found", input_dir=str(input_dir))
            return {"num_files": 0, "num_degradations": 0, "num_success": 0}

        # Get configurations
        codecs = list(self.config.degradation.degradations.codecs.keys())
        bandwidths = list(self.config.degradation.degradations.bandwidth.keys())
        noises = list(self.config.degradation.degradations.noise.keys())
        networks = list(self.config.degradation.degradations.network.keys())

        num_success = 0
        num_failed = 0

        logger.info(
            "generating_degradations",
            num_files=len(audio_files),
            combination_level=combination_level,
            num_combinations=len(combinations),
        )

        # Process each file with varied configurations
        file_index = 0
        for input_file in tqdm(audio_files, desc="Processing files"):
            file_id = input_file.stem

            # For each combination type
            for combo in combinations:
                # Cycle through configs to create variety (each file gets different config)
                configs = {}
                config_suffix_parts = []

                if "codec" in combo and codecs:
                    codec_cfg = codecs[file_index % len(codecs)]
                    configs["codec_config"] = codec_cfg
                    config_suffix_parts.append(codec_cfg)
                if "bandwidth" in combo and bandwidths:
                    bw_cfg = bandwidths[file_index % len(bandwidths)]
                    configs["bandwidth_config"] = bw_cfg
                    config_suffix_parts.append(bw_cfg)
                if "noise" in combo and noises:
                    noise_cfg = noises[file_index % len(noises)]
                    configs["noise_config"] = noise_cfg
                    config_suffix_parts.append(noise_cfg)
                if "network" in combo and networks:
                    net_cfg = networks[file_index % len(networks)]
                    configs["network_config"] = net_cfg
                    config_suffix_parts.append(net_cfg)

                # Generate output filename with config info
                combo_name = "_".join(combo)
                config_suffix = "_".join(config_suffix_parts) if config_suffix_parts else ""
                output_file = output_dir / f"{file_id}_{combo_name}_{config_suffix}.wav"

                # Apply degradation chain
                deg_id = self.apply_degradation_chain(input_file, output_file, combo, **configs)

                if deg_id:
                    num_success += 1
                else:
                    num_failed += 1

            file_index += 1

        results = {
            "num_files": len(audio_files),
            "num_degradations": num_success + num_failed,
            "num_success": num_success,
            "num_failed": num_failed,
        }

        logger.info("degradation_generation_complete", **results)

        return results
