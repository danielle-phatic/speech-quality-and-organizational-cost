"""Data loaders for efficient batch processing with DuckDB.

Provides iterators and batch loaders for audio files and features stored in DuckDB.

Example:
    >>> from speech_quality.data.loaders import AudioLoader
    >>> loader = AudioLoader("data/features.duckdb")
    >>> for batch in loader.iterate_audio_files(batch_size=32):
    ...     process_batch(batch)
"""

from collections.abc import Generator

import numpy as np
import pandas as pd
import soundfile as sf
import structlog

from speech_quality.core.database import DatabaseManager

logger = structlog.get_logger()


class AudioLoader:
    """Load audio files and metadata from database."""

    def __init__(self, db_path: str = "data/features.duckdb"):
        """Initialize loader.

        Args:
            db_path: Path to DuckDB database
        """
        self.db = DatabaseManager(db_path)

    def load_audio(self, file_path: str) -> tuple[np.ndarray, int]:
        """Load audio file.

        Args:
            file_path: Path to audio file

        Returns:
            Tuple of (audio samples, sample rate)

        Example:
            >>> loader = AudioLoader()
            >>> audio, sr = loader.load_audio("data/processed/audio.wav")
        """
        audio, sr = sf.read(file_path)
        return audio, sr

    def iterate_audio_files(
        self,
        dataset: str | None = None,
        is_degraded: bool | None = None,
        batch_size: int = 32,
    ) -> Generator[pd.DataFrame, None, None]:
        """Iterate over audio files in batches.

        Args:
            dataset: Filter by dataset name
            is_degraded: Filter by degradation status
            batch_size: Number of files per batch

        Yields:
            DataFrame with audio file metadata

        Example:
            >>> loader = AudioLoader()
            >>> for batch in loader.iterate_audio_files(dataset="ljspeech", batch_size=16):
            ...     for _, row in batch.iterrows():
            ...         audio, sr = loader.load_audio(row['file_path'])
            ...         process(audio, sr)
        """
        df = self.db.get_audio_files(dataset=dataset, is_degraded=is_degraded)

        num_batches = len(df) // batch_size + (1 if len(df) % batch_size > 0 else 0)

        for i in range(num_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, len(df))
            yield df.iloc[start_idx:end_idx]

    def get_training_data(
        self, test_size: float = 0.2, random_state: int = 42
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Get train/test split of features and MOS scores.

        Args:
            test_size: Fraction of data for testing
            random_state: Random seed for reproducibility

        Returns:
            Tuple of (train_df, test_df)

        Example:
            >>> loader = AudioLoader()
            >>> train_df, test_df = loader.get_training_data()
            >>> X_train = train_df.drop(columns=['mos_score'])
            >>> y_train = train_df['mos_score']
        """
        df = self.db.get_features_with_mos(source="ground_truth")

        # Shuffle
        df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)

        # Split
        split_idx = int(len(df) * (1 - test_size))
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]

        logger.info("data_split", total=len(df), train=len(train_df), test=len(test_df))

        return train_df, test_df

    def get_features_by_ids(self, file_ids: list[str]) -> pd.DataFrame:
        """Get features for specific file IDs.

        Args:
            file_ids: List of file IDs to retrieve

        Returns:
            DataFrame with features

        Example:
            >>> loader = AudioLoader()
            >>> features = loader.get_features_by_ids(["file_001", "file_002"])
        """
        ids_str = ",".join(f"'{fid}'" for fid in file_ids)
        query = f"SELECT * FROM features WHERE file_id IN ({ids_str})"
        return self.db.query_to_dataframe(query)

    def get_degradation_analysis(self) -> pd.DataFrame:
        """Get analysis of degradation types and their MOS scores.

        Returns:
            DataFrame with degradation analysis

        Example:
            >>> loader = AudioLoader()
            >>> analysis = loader.get_degradation_analysis()
            >>> print(analysis.groupby('degradation_type')['mos_score'].mean())
        """
        query = """
            SELECT
                a.degradation_type,
                d.codec,
                d.bandwidth_hz,
                d.noise_type,
                d.snr_db,
                d.packet_loss_pct,
                m.mos_score,
                m.dataset
            FROM audio_files a
            LEFT JOIN degradations d ON a.file_id = d.source_file_id
            LEFT JOIN mos_scores m ON a.file_id = m.file_id
            WHERE a.is_degraded = TRUE
            AND m.source = 'ground_truth'
        """
        return self.db.query_to_dataframe(query)

    def close(self) -> None:
        """Close database connection."""
        self.db.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


class FeatureBatchLoader:
    """Efficient batch loading of features for model training."""

    def __init__(self, db_path: str = "data/features.duckdb"):
        """Initialize batch loader.

        Args:
            db_path: Path to DuckDB database
        """
        self.db = DatabaseManager(db_path)

    def iterate_batches(
        self, batch_size: int = 256, shuffle: bool = True
    ) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:
        """Iterate over feature batches for training.

        Args:
            batch_size: Number of samples per batch
            shuffle: Whether to shuffle data

        Yields:
            Tuple of (X, y) numpy arrays

        Example:
            >>> loader = FeatureBatchLoader()
            >>> for X_batch, y_batch in loader.iterate_batches(batch_size=128):
            ...     model.train_on_batch(X_batch, y_batch)
        """
        df = self.db.get_features_with_mos(source="ground_truth")

        if shuffle:
            df = df.sample(frac=1).reset_index(drop=True)

        # Identify feature columns (exclude metadata)
        exclude_cols = [
            "feature_id",
            "file_id",
            "extracted_at",
            "mos_score",
            "mos_dataset",
            "audio_dataset",
            "is_degraded",
            "degradation_type",
        ]
        feature_cols = [col for col in df.columns if col not in exclude_cols]

        num_batches = len(df) // batch_size + (1 if len(df) % batch_size > 0 else 0)

        for i in range(num_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, len(df))

            batch_df = df.iloc[start_idx:end_idx]

            X = batch_df[feature_cols].values
            y = batch_df["mos_score"].values

            yield X, y

    def close(self) -> None:
        """Close database connection."""
        self.db.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
