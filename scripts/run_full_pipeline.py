#!/usr/bin/env python3
"""Complete end-to-end pipeline for speech quality analysis.

This script orchestrates the full workflow:
1. Download datasets
2. Validate and clean audio
3. Generate degradations
4. Extract features
5. Train MOS prediction models
6. Calculate business impact metrics

Usage:
    python scripts/run_full_pipeline.py --help
    python scripts/run_full_pipeline.py --skip-download --max-files 100

Example:
    # Run full pipeline on small sample (fresh start)
    python scripts/run_full_pipeline.py --reset --max-files 50 --combination-level basic

    # Run only feature extraction and training
    python scripts/run_full_pipeline.py --skip-download --skip-degradation

    # Reset database and re-run everything
    python scripts/run_full_pipeline.py --reset --skip-download
"""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import librosa
import structlog

from speech_quality.business.metrics import BusinessMetricsCalculator
from speech_quality.core.config import get_config
from speech_quality.core.database import DatabaseManager
from speech_quality.data.clean import AudioCleaner
from speech_quality.data.download import DatasetDownloader
from speech_quality.data.mos_loader import MOSLoader
from speech_quality.data.validate import AudioValidator
from speech_quality.degradation.pipeline import DegradationPipeline
from speech_quality.features.extractor import FeatureExtractor

logger = structlog.get_logger()


def setup_logging():
    """Configure structured logging."""
    structlog.configure(
        processors=[
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=False,
    )


def main():
    """Run the complete pipeline."""
    parser = argparse.ArgumentParser(description="Speech Quality Analysis Pipeline")

    # Pipeline control
    parser.add_argument("--skip-download", action="store_true", help="Skip dataset download")
    parser.add_argument("--skip-validation", action="store_true", help="Skip audio validation")
    parser.add_argument(
        "--validate-dataset",
        choices=["all", "ljspeech", "voicemos", "nisqa"],
        default="all",
        help="Which dataset(s) to validate (default: all)",
    )
    parser.add_argument("--skip-mos-loading", action="store_true", help="Skip MOS score loading")
    parser.add_argument("--skip-cleaning", action="store_true", help="Skip audio cleaning")
    parser.add_argument(
        "--skip-degradation", action="store_true", help="Skip degradation generation"
    )
    parser.add_argument("--skip-features", action="store_true", help="Skip feature extraction")
    parser.add_argument("--skip-training", action="store_true", help="Skip model training")
    parser.add_argument("--skip-business", action="store_true", help="Skip business metrics")

    # Database control
    parser.add_argument(
        "--reset", action="store_true", help="Delete database and start fresh"
    )

    # Configuration
    parser.add_argument(
        "--max-files", type=int, default=None, help="Maximum files to process (for testing)"
    )
    parser.add_argument(
        "--combination-level",
        choices=["basic", "realistic", "complex", "complete"],
        default="realistic",
        help="Degradation combination level",
    )
    parser.add_argument("--model-type", default="xgboost", help="Model type for training")

    args = parser.parse_args()

    # Setup
    setup_logging()

    # Reset database if requested
    if args.reset:
        db_path = Path("data/features.duckdb")
        if db_path.exists():
            db_path.unlink()
            logger.info("database_reset", path=str(db_path))

    _config = get_config()  # Initialize config for validation
    _db = DatabaseManager()  # Initialize database connection

    logger.info("pipeline_starting", args=vars(args))

    # 1. Download datasets
    if not args.skip_download:
        logger.info("step_1_downloading_datasets")
        downloader = DatasetDownloader()
        download_results = downloader.download_all()
        logger.info("download_complete", results=download_results)
    else:
        logger.info("step_1_skipped", step="download")

    # 2. Validate audio
    if not args.skip_validation:
        logger.info("step_2_validating_audio", target=args.validate_dataset)
        validator = AudioValidator()

        # Define all datasets with their possible paths
        all_datasets = {
            "ljspeech": [
                {
                    "name": "ljspeech",
                    "paths": [
                        Path("data/raw/ljspeech/wavs"),  # Standard LJSpeech structure
                        Path("data/raw/ljspeech"),
                    ],
                    "pattern": "*.wav",
                },
            ],
            "voicemos": [
                {
                    "name": "voicemos_main",
                    "paths": [Path("data/raw/voicemos/main/DATA/wav")],
                    "pattern": "*.wav",
                },
                # Note: voicemos_ood doesn't ship with wav files - requires preprocessing
            ],
            "nisqa": [
                {
                    "name": "nisqa",
                    "paths": [
                        # NISQA has NISQA_Corpus subdirectory (check both cases)
                        Path("data/raw/nisqa/NISQA_Corpus/NISQA_TRAIN_SIM/deg"),
                        Path("data/raw/nisqa/NISQA_Corpus/NISQA_TRAIN_LIVE/deg"),
                        Path("data/raw/nisqa/NISQA_Corpus/NISQA_TEST_FOR/deg"),
                        Path("data/raw/nisqa/NISQA_Corpus/NISQA_TEST_LIVETALK/deg"),
                        # Alternative casing
                        Path("data/raw/nisqa/NISQA_CORPUS/NISQA_TRAIN_SIM/deg"),
                        Path("data/raw/nisqa/NISQA_CORPUS/NISQA_TRAIN_LIVE/deg"),
                        Path("data/raw/nisqa/NISQA_CORPUS/NISQA_TEST_FOR/deg"),
                        Path("data/raw/nisqa/NISQA_CORPUS/NISQA_TEST_LIVETALK/deg"),
                    ],
                    "pattern": "*.wav",
                },
            ],
        }

        # Select datasets based on argument
        if args.validate_dataset == "all":
            datasets_to_validate = [d for dlist in all_datasets.values() for d in dlist]
        else:
            datasets_to_validate = all_datasets.get(args.validate_dataset, [])

        validated_any = False
        for dataset in datasets_to_validate:
            for data_path in dataset["paths"]:
                if data_path.exists():
                    audio_files = list(data_path.glob(dataset["pattern"]))
                    if audio_files:
                        num_to_validate = (
                            min(len(audio_files), args.max_files)
                            if args.max_files
                            else len(audio_files)
                        )
                        logger.info(
                            "validating_dataset",
                            dataset=dataset["name"],
                            path=str(data_path),
                            num_files=num_to_validate,
                            total_available=len(audio_files),
                        )
                        validation_results = validator.validate_dataset(
                            data_path,
                            file_pattern=dataset["pattern"],
                            max_files=args.max_files,
                        )
                        logger.info(
                            "validation_complete",
                            dataset=dataset["name"],
                            results=validation_results,
                        )
                        validated_any = True
                        break  # Only validate first found path for each dataset

        if not validated_any:
            logger.warning(
                "validation_skipped",
                reason=f"No audio files found for {args.validate_dataset}",
            )
    else:
        logger.info("step_2_skipped", step="validation")

    # 2b. Load ground truth MOS scores from NISQA/VoiceMOS
    if not args.skip_mos_loading:
        logger.info("step_2b_loading_mos_scores")
        db = DatabaseManager()
        mos_loader = MOSLoader(db)

        raw_path = Path("data/raw")
        results = mos_loader.load_all(raw_path)

        total_loaded = sum(results.values())
        if total_loaded > 0:
            logger.info("mos_scores_loaded", results=results, total=total_loaded)
        else:
            logger.warning(
                "no_mos_scores_found",
                reason="No NISQA or VoiceMOS datasets found in data/raw/",
            )
        db.close()
    else:
        logger.info("step_2b_skipped", step="mos_loading")

    # 3. Clean audio
    if not args.skip_cleaning:
        logger.info("step_3_cleaning_audio")
        cleaner = AudioCleaner()
        processed_path = Path("data/processed/ljspeech")

        # Check multiple possible paths for LJSpeech (same as validation)
        lj_paths = [
            Path("data/raw/ljspeech/wavs"),  # Standard LJSpeech structure
            Path("data/raw/ljspeech"),  # Alternative
        ]

        cleaned = False
        for raw_path in lj_paths:
            if raw_path.exists():
                audio_files = list(raw_path.glob("*.wav"))
                if audio_files:
                    logger.info(
                        "cleaning_path", path=str(raw_path), num_files=len(audio_files)
                    )
                    clean_results = cleaner.clean_dataset(
                        raw_path, processed_path, max_files=args.max_files
                    )
                    logger.info("cleaning_complete", results=clean_results)
                    cleaned = True
                    break

        if not cleaned:
            logger.warning(
                "cleaning_skipped", reason="No audio files found in data/raw/ljspeech/"
            )
    else:
        logger.info("step_3_skipped", step="cleaning")

    # 3b. Register cleaned audio files in database (required for degradation FK constraint)
    processed_path = Path("data/processed/ljspeech")
    if processed_path.exists():
        logger.info("step_3b_registering_audio_files")
        db = DatabaseManager()
        audio_files = list(processed_path.glob("**/*.wav"))
        if args.max_files:
            audio_files = audio_files[: args.max_files]

        registered = 0
        for audio_path in audio_files:
            try:
                audio, sr = librosa.load(audio_path, sr=None)
                duration_sec = len(audio) / sr
                db.upsert_audio_file(
                    file_id=audio_path.stem,
                    dataset="ljspeech",
                    file_path=str(audio_path),
                    duration_sec=duration_sec,
                    sample_rate=sr,
                    channels=1,
                    is_degraded=False,
                )
                registered += 1
            except Exception as e:
                logger.warning("audio_registration_failed", file=str(audio_path), error=str(e))

        logger.info("audio_files_registered", count=registered)
        db.close()

    # 4. Generate degradations
    if not args.skip_degradation:
        logger.info("step_4_generating_degradations")
        pipeline = DegradationPipeline()
        processed_path = Path("data/processed/ljspeech")
        degraded_path = Path("data/degraded")

        if processed_path.exists():
            deg_results = pipeline.generate_all_degradations(
                processed_path,
                degraded_path,
                combination_level=args.combination_level,
                max_files=args.max_files,
            )
            logger.info("degradation_complete", results=deg_results)
    else:
        logger.info("step_4_skipped", step="degradation")

    # 5. Extract features
    if not args.skip_features:
        logger.info("step_5_extracting_features")
        extractor = FeatureExtractor()

        # Extract from clean audio
        processed_path = Path("data/processed/ljspeech")
        if processed_path.exists():
            clean_results = extractor.extract_batch(
                processed_path, max_files=args.max_files, dataset="ljspeech"
            )
            logger.info("clean_features_extracted", results=clean_results)

        # Extract from degraded audio
        degraded_path = Path("data/degraded")
        if degraded_path.exists():
            degraded_results = extractor.extract_batch(
                degraded_path, max_files=args.max_files, dataset="ljspeech_degraded"
            )
            logger.info("degraded_features_extracted", results=degraded_results)

        # Extract from NISQA audio files (enables feature-MOS correlation)
        nisqa_corpus_path = Path("data/raw/nisqa/NISQA_Corpus")
        if nisqa_corpus_path.exists():
            logger.info("step_5b_extracting_nisqa_features")
            nisqa_subsets = [
                "NISQA_TRAIN_SIM",
                "NISQA_TRAIN_LIVE",
                "NISQA_TEST_FOR",
                "NISQA_TEST_LIVETALK",
            ]
            for subset in nisqa_subsets:
                subset_path = nisqa_corpus_path / subset / "deg"
                if subset_path.exists():
                    audio_files = list(subset_path.glob("*.wav"))
                    if audio_files:
                        num_to_extract = (
                            min(len(audio_files), args.max_files)
                            if args.max_files
                            else len(audio_files)
                        )
                        logger.info(
                            "extracting_nisqa_subset",
                            subset=subset,
                            num_files=num_to_extract,
                            total_available=len(audio_files),
                        )
                        nisqa_results = extractor.extract_batch(
                            subset_path, max_files=args.max_files, dataset=subset
                        )
                        logger.info(
                            "nisqa_subset_features_extracted",
                            subset=subset,
                            results=nisqa_results,
                        )
        else:
            logger.info(
                "nisqa_features_skipped",
                reason="NISQA corpus not found at data/raw/nisqa/NISQA_Corpus",
            )
    else:
        logger.info("step_5_skipped", step="features")

    # 6. Train models (simplified - would need MOS ground truth in production)
    if not args.skip_training:
        logger.info("step_6_training_models")
        logger.warning(
            "model_training_note",
            message="Training requires ground truth MOS scores from NISQA/VoiceMOS datasets",
        )
        # In production, load ground truth MOS scores and train
        # loader = AudioLoader()
        # train_df, test_df = loader.get_training_data()
        # predictor = MOSPredictor(model_type=args.model_type)
        # predictor.train(X_train, y_train, X_val, y_val)
    else:
        logger.info("step_6_skipped", step="training")

    # 7. Calculate business metrics (demo with synthetic MOS scores)
    if not args.skip_business:
        logger.info("step_7_calculating_business_metrics")
        calculator = BusinessMetricsCalculator()

        # Demo: calculate for different MOS levels
        demo_mos_scores = [1.5, 2.5, 3.5, 4.5]
        for mos in demo_mos_scores:
            metrics = calculator.calculate_all_metrics(mos_score=mos)
            logger.info("business_metrics_example", mos=mos, metrics=metrics)
    else:
        logger.info("step_7_skipped", step="business")

    logger.info(
        "pipeline_complete", message="Speech quality analysis pipeline finished successfully"
    )


if __name__ == "__main__":
    main()
