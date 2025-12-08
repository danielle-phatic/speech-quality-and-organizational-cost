"""MOS score loader for NISQA and VoiceMOS datasets.

Loads ground truth MOS scores from external datasets and inserts them
into the database for model training.

Example:
    >>> from speech_quality.data.mos_loader import MOSLoader
    >>> from speech_quality.core.database import DatabaseManager
    >>> db = DatabaseManager()
    >>> loader = MOSLoader(db)
    >>> count = loader.load_nisqa(Path("data/raw/nisqa"))
    >>> print(f"Loaded {count} MOS scores from NISQA")
"""

from pathlib import Path

import pandas as pd
import structlog

from speech_quality.core.database import DatabaseManager

logger = structlog.get_logger()


class MOSLoader:
    """Load MOS scores from NISQA and VoiceMOS datasets into the database."""

    def __init__(self, db: DatabaseManager):
        """Initialize MOS loader.

        Args:
            db: Database manager instance
        """
        self.db = db

    def load_nisqa(self, nisqa_path: Path) -> int:
        """Load MOS scores from NISQA dataset CSVs.

        NISQA structure:
            nisqa/
            ├── NISQA_TRAIN_SIM/
            │   ├── deg/                         # Degraded audio files
            │   └── NISQA_TRAIN_SIM_file.csv     # MOS scores
            ├── NISQA_TRAIN_LIVE/
            │   └── ...
            └── ...

        CSV columns: filename_deg, mos, noi, dis, col, loud (+ many others)

        Args:
            nisqa_path: Path to NISQA dataset root directory

        Returns:
            Number of MOS scores loaded
        """
        if not nisqa_path.exists():
            logger.warning("nisqa_path_not_found", path=str(nisqa_path))
            return 0

        # NISQA has a NISQA_Corpus subdirectory (check both cases)
        for corpus_name in ["NISQA_Corpus", "NISQA_CORPUS"]:
            corpus_path = nisqa_path / corpus_name
            if corpus_path.exists():
                nisqa_path = corpus_path
                break

        total_loaded = 0
        subsets = [
            "NISQA_TRAIN_SIM",
            "NISQA_TRAIN_LIVE",
            "NISQA_TEST_FOR",
            "NISQA_TEST_LIVETALK",
        ]

        for subset in subsets:
            subset_path = nisqa_path / subset
            csv_path = subset_path / f"{subset}_file.csv"

            if not csv_path.exists():
                logger.debug("nisqa_subset_csv_not_found", subset=subset, path=str(csv_path))
                continue

            try:
                df = pd.read_csv(csv_path)
                loaded = self._load_nisqa_csv(df, subset, subset_path)
                total_loaded += loaded
                logger.info(
                    "nisqa_subset_loaded",
                    subset=subset,
                    loaded=loaded,
                    total=len(df),
                )
            except Exception as e:
                logger.error("nisqa_subset_load_failed", subset=subset, error=str(e))

        logger.info("nisqa_loading_complete", total_loaded=total_loaded)
        return total_loaded

    def _load_nisqa_csv(self, df: pd.DataFrame, dataset: str, base_path: Path) -> int:
        """Load MOS scores from a single NISQA CSV.

        Args:
            df: DataFrame with NISQA CSV data
            dataset: Dataset name (e.g., 'NISQA_TRAIN_SIM')
            base_path: Base path for resolving relative audio paths

        Returns:
            Number of scores loaded
        """
        loaded = 0

        for _, row in df.iterrows():
            try:
                # Extract filename from 'filename_deg' column
                # (filepath_deg contains path relative to corpus root, which would double up)
                filename = row.get("filename_deg", "")
                if not filename:
                    continue

                # Get file stem as file_id
                file_id = Path(filename).stem

                # Get MOS score
                mos_score = row.get("mos")
                if pd.isna(mos_score):
                    continue

                # Validate MOS range
                mos_score = float(mos_score)
                if not (1.0 <= mos_score <= 5.0):
                    logger.warning(
                        "mos_out_of_range",
                        file_id=file_id,
                        mos=mos_score,
                    )
                    continue

                # Audio files are in subset/deg/ directory
                full_audio_path = base_path / "deg" / filename
                if not full_audio_path.exists():
                    # Skip if audio file doesn't exist (FK constraint would fail)
                    continue

                # Register audio file (required for FK constraint)
                if not self._register_audio_file(
                    file_id=file_id,
                    file_path=str(full_audio_path),
                    dataset=dataset,
                    is_degraded=True,
                ):
                    # Skip if registration failed
                    continue

                # Upsert MOS score (overwrites on re-run)
                self.db.upsert_mos_score(
                    file_id=file_id,
                    dataset=dataset,
                    mos_score=mos_score,
                    source="ground_truth",
                )
                loaded += 1

            except Exception as e:
                logger.debug("nisqa_row_load_failed", error=str(e))

        return loaded

    def load_voicemos(self, voicemos_path: Path) -> int:
        """Load MOS scores from VoiceMOS Challenge dataset.

        VoiceMOS structure:
            voicemos/
            ├── main/
            │   ├── DATA/
            │   │   ├── wav/                    # Audio files
            │   │   ├── sets/
            │   │   │   ├── train_mos_list.txt  # Format: utterance_id,mos_score
            │   │   │   ├── val_mos_list.txt
            │   │   │   └── test_mos_list.txt
            │   │   └── mydata_system.csv       # System-level scores
            └── ood/
                └── (similar structure)

        Args:
            voicemos_path: Path to VoiceMOS dataset root directory

        Returns:
            Number of MOS scores loaded
        """
        if not voicemos_path.exists():
            logger.warning("voicemos_path_not_found", path=str(voicemos_path))
            return 0

        total_loaded = 0

        # Process main and ood subsets
        for subset in ["main", "ood"]:
            subset_path = voicemos_path / subset
            if not subset_path.exists():
                continue

            # Try to find MOS list files and wav directory
            sets_path = subset_path / "DATA" / "sets"
            wav_path = subset_path / "DATA" / "wav"

            if not sets_path.exists():
                logger.debug("voicemos_sets_not_found", subset=subset, path=str(sets_path))
                continue

            # Skip if wav directory doesn't exist (e.g., OOD requires preprocessing)
            if not wav_path.exists() or not any(wav_path.glob("*.wav")):
                logger.info(
                    "voicemos_wav_not_found",
                    subset=subset,
                    path=str(wav_path),
                    reason="wav directory missing or empty - may require preprocessing",
                )
                continue

            # Load each MOS list file
            mos_files = [
                "train_mos_list.txt",
                "val_mos_list.txt",
                "test_mos_list.txt",
            ]

            for mos_file in mos_files:
                mos_path = sets_path / mos_file
                if not mos_path.exists():
                    continue

                try:
                    loaded = self._load_voicemos_txt(
                        mos_path,
                        dataset=f"voicemos_{subset}",
                        wav_path=wav_path,
                    )
                    total_loaded += loaded
                    logger.info(
                        "voicemos_file_loaded",
                        subset=subset,
                        file=mos_file,
                        loaded=loaded,
                    )
                except Exception as e:
                    logger.error(
                        "voicemos_file_load_failed",
                        file=mos_file,
                        error=str(e),
                    )

        logger.info("voicemos_loading_complete", total_loaded=total_loaded)
        return total_loaded

    def _load_voicemos_txt(self, mos_path: Path, dataset: str, wav_path: Path) -> int:
        """Load MOS scores from a VoiceMOS txt file.

        File format: utterance_id,mos_score (comma-separated)

        Args:
            mos_path: Path to MOS list txt file
            dataset: Dataset name
            wav_path: Path to wav directory for audio registration

        Returns:
            Number of scores loaded
        """
        loaded = 0

        with open(mos_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                try:
                    # Parse comma-separated format
                    parts = line.split(",")
                    if len(parts) < 2:
                        continue

                    utterance_id = parts[0].strip()
                    mos_score = float(parts[1].strip())

                    # Validate MOS range
                    if not (1.0 <= mos_score <= 5.0):
                        logger.warning(
                            "mos_out_of_range",
                            file_id=utterance_id,
                            mos=mos_score,
                        )
                        continue

                    # Register audio file if it exists
                    audio_path = wav_path / f"{utterance_id}.wav"
                    if not audio_path.exists():
                        # Skip if audio file doesn't exist (FK constraint would fail)
                        continue

                    # Register audio file (required for FK constraint)
                    if not self._register_audio_file(
                        file_id=utterance_id,
                        file_path=str(audio_path),
                        dataset=dataset,
                        is_degraded=True,  # VoiceMOS contains synthesized/converted speech
                    ):
                        # Skip if registration failed
                        continue

                    # Upsert MOS score (overwrites on re-run)
                    self.db.upsert_mos_score(
                        file_id=utterance_id,
                        dataset=dataset,
                        mos_score=mos_score,
                        source="ground_truth",
                    )
                    loaded += 1

                except ValueError as e:
                    logger.debug("voicemos_line_parse_failed", line=line, error=str(e))
                except Exception as e:
                    logger.debug("voicemos_line_load_failed", line=line, error=str(e))

        return loaded

    def _register_audio_file(
        self,
        file_id: str,
        file_path: str,
        dataset: str,
        is_degraded: bool,
    ) -> bool:
        """Register an audio file in the database.

        Uses upsert to handle re-runs gracefully.

        Args:
            file_id: Unique file identifier
            file_path: Path to audio file
            dataset: Dataset name
            is_degraded: Whether this is degraded audio

        Returns:
            True if registration succeeded, False otherwise
        """
        try:
            import librosa

            # Load audio to get metadata
            audio, sr = librosa.load(file_path, sr=None, duration=10)  # Limit to 10s for speed
            duration_sec = len(audio) / sr

            self.db.upsert_audio_file(
                file_id=file_id,
                dataset=dataset,
                file_path=file_path,
                duration_sec=duration_sec,
                sample_rate=sr,
                channels=1,
                is_degraded=is_degraded,
            )
            return True
        except Exception as e:
            logger.warning("audio_file_registration_failed", file_id=file_id, error=str(e))
            return False

    def load_all(self, data_path: Path) -> dict[str, int]:
        """Load MOS scores from all available datasets.

        Args:
            data_path: Base data directory (e.g., data/raw/)

        Returns:
            Dictionary mapping dataset names to loaded counts
        """
        results = {}

        # Load NISQA
        nisqa_path = data_path / "nisqa"
        if nisqa_path.exists():
            results["nisqa"] = self.load_nisqa(nisqa_path)

        # Load VoiceMOS
        voicemos_path = data_path / "voicemos"
        if voicemos_path.exists():
            results["voicemos"] = self.load_voicemos(voicemos_path)

        logger.info("all_mos_loading_complete", results=results)
        return results
