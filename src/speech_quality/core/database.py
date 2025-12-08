"""DuckDB database management for speech quality analysis.

This module provides database connection management, schema creation, and
efficient data operations for storing audio metadata, features, and results.

Example:
    >>> from speech_quality.core.database import DatabaseManager
    >>> db = DatabaseManager("data/features.duckdb")
    >>> db.initialize_schema()
    >>> db.insert_audio_file(file_id="test_001", dataset="ljspeech", ...)
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import structlog

logger = structlog.get_logger()


class DatabaseManager:
    """Manages DuckDB connection and schema for speech quality data."""

    def __init__(self, db_path: str = "data/features.duckdb", auto_initialize: bool = True):
        """Initialize database manager.

        Args:
            db_path: Path to DuckDB database file
            auto_initialize: If True, automatically create schema on first connection
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn: duckdb.DuckDBPyConnection | None = None
        self._schema_initialized = False
        self._auto_initialize = auto_initialize
        logger.info("database_manager_initialized", db_path=str(self.db_path))

    def connect(self) -> duckdb.DuckDBPyConnection:
        """Establish database connection.

        Returns:
            DuckDB connection object

        Example:
            >>> db = DatabaseManager()
            >>> conn = db.connect()
        """
        if self.conn is None:
            self.conn = duckdb.connect(str(self.db_path))
            logger.info("database_connected", db_path=str(self.db_path))

            # Auto-initialize schema on first connection (set flag first to avoid recursion)
            if self._auto_initialize and not self._schema_initialized:
                self._schema_initialized = True  # Set before to prevent recursion
                self.initialize_schema()

        return self.conn

    def close(self) -> None:
        """Close database connection."""
        if self.conn is not None:
            self.conn.close()
            self.conn = None
            logger.info("database_closed")

    def initialize_schema(self) -> None:
        """Create all database tables if they don't exist.

        Creates tables for:
        - audio_files: Metadata for all audio files
        - degradations: Parameters for degraded audio
        - features: Extracted acoustic/prosodic features
        - mos_scores: Mean Opinion Scores
        - business_impact: Business metrics and costs
        """
        conn = self.connect()

        # Audio files table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS audio_files (
                file_id VARCHAR PRIMARY KEY,
                dataset VARCHAR NOT NULL,
                file_path VARCHAR NOT NULL,
                duration_sec FLOAT NOT NULL,
                sample_rate INTEGER NOT NULL,
                channels INTEGER NOT NULL,
                is_degraded BOOLEAN NOT NULL,
                degradation_type VARCHAR,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                metadata JSON
            )
        """)

        # Degradation parameters table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS degradations (
                degradation_id VARCHAR PRIMARY KEY,
                source_file_id VARCHAR NOT NULL,
                codec VARCHAR,
                codec_bitrate_kbps FLOAT,
                bandwidth_hz VARCHAR,
                low_cutoff_hz INTEGER,
                high_cutoff_hz INTEGER,
                noise_type VARCHAR,
                snr_db FLOAT,
                packet_loss_pct FLOAT,
                jitter_ms FLOAT,
                validated BOOLEAN DEFAULT FALSE,
                spectral_bandwidth_actual FLOAT,
                validation_notes VARCHAR,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Features table with all acoustic and prosodic features
        conn.execute("""
            CREATE TABLE IF NOT EXISTS features (
                feature_id VARCHAR PRIMARY KEY,
                file_id VARCHAR NOT NULL,

                -- Acoustic features (librosa)
                mfcc_mean FLOAT[13],
                mfcc_std FLOAT[13],
                mfcc_min FLOAT[13],
                mfcc_max FLOAT[13],
                mfcc_delta_mean FLOAT[13],
                mfcc_delta_std FLOAT[13],
                mfcc_delta2_mean FLOAT[13],
                mfcc_delta2_std FLOAT[13],

                spectral_centroid_mean FLOAT,
                spectral_centroid_std FLOAT,
                spectral_bandwidth_mean FLOAT,
                spectral_bandwidth_std FLOAT,
                spectral_rolloff_mean FLOAT,
                spectral_rolloff_std FLOAT,
                spectral_contrast_mean FLOAT[7],
                spectral_contrast_std FLOAT[7],

                zero_crossing_rate_mean FLOAT,
                zero_crossing_rate_std FLOAT,
                rms_energy_mean FLOAT,
                rms_energy_std FLOAT,
                rms_energy_max FLOAT,

                -- Prosodic features (Parselmouth)
                f0_mean FLOAT,
                f0_std FLOAT,
                f0_min FLOAT,
                f0_max FLOAT,
                f0_range FLOAT,

                formant_f1_mean FLOAT,
                formant_f1_std FLOAT,
                formant_f2_mean FLOAT,
                formant_f2_std FLOAT,
                formant_f3_mean FLOAT,
                formant_f3_std FLOAT,

                jitter_local FLOAT,
                jitter_rap FLOAT,
                shimmer_local FLOAT,
                shimmer_apq3 FLOAT,
                hnr_mean FLOAT,

                -- Perceptual features
                effective_bandwidth_hz FLOAT,
                spectral_flatness_mean FLOAT,
                spectral_flatness_std FLOAT,
                speech_rate_sps FLOAT,
                dynamic_range_db FLOAT,

                extracted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # MOS scores table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS mos_scores (
                score_id VARCHAR PRIMARY KEY,
                file_id VARCHAR NOT NULL,
                dataset VARCHAR NOT NULL,
                mos_score FLOAT NOT NULL CHECK (mos_score BETWEEN 1.0 AND 5.0),
                mos_std FLOAT,
                num_raters INTEGER,
                source VARCHAR NOT NULL CHECK (source IN ('ground_truth', 'predicted')),
                model_name VARCHAR,
                predicted_at TIMESTAMP
            )
        """)

        # Business impact metrics table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS business_impact (
                metric_id VARCHAR PRIMARY KEY,
                file_id VARCHAR NOT NULL,
                mos_score FLOAT NOT NULL,

                -- Communication effectiveness
                communication_clarity_index FLOAT CHECK (communication_clarity_index BETWEEN 0 AND 100),
                estimated_comprehension_rate FLOAT CHECK (estimated_comprehension_rate BETWEEN 0 AND 1),
                misunderstanding_probability FLOAT CHECK (misunderstanding_probability BETWEEN 0 AND 1),

                -- Productivity impact
                effective_meeting_time_pct FLOAT CHECK (effective_meeting_time_pct BETWEEN 0 AND 100),
                rework_probability FLOAT CHECK (rework_probability BETWEEN 0 AND 1),
                clarification_time_sec FLOAT,

                -- Cost estimates
                productivity_cost_per_hour FLOAT,
                annual_cost_per_employee FLOAT,

                -- Employee experience
                cognitive_load_index FLOAT CHECK (cognitive_load_index BETWEEN 0 AND 100),
                frustration_likelihood FLOAT CHECK (frustration_likelihood BETWEEN 0 AND 1),

                calculated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Create indexes for common queries
        conn.execute("CREATE INDEX IF NOT EXISTS idx_audio_dataset ON audio_files(dataset)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_audio_degraded ON audio_files(is_degraded)")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_degradation_source ON degradations(source_file_id)"
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_features_file ON features(file_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_mos_file ON mos_scores(file_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_mos_source ON mos_scores(source)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_business_file ON business_impact(file_id)")

        logger.info("database_schema_initialized", tables_created=5, indexes_created=7)

    def insert_audio_file(
        self,
        file_id: str,
        dataset: str,
        file_path: str,
        duration_sec: float,
        sample_rate: int,
        channels: int,
        is_degraded: bool,
        degradation_type: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Insert audio file metadata.

        Args:
            file_id: Unique identifier for the file
            dataset: Dataset name (e.g., 'ljspeech', 'nisqa')
            file_path: Path to the audio file
            duration_sec: Duration in seconds
            sample_rate: Sample rate in Hz
            channels: Number of audio channels
            is_degraded: Whether this is degraded audio
            degradation_type: Type of degradation applied
            metadata: Additional metadata as JSON

        Example:
            >>> db.insert_audio_file(
            ...     file_id="lj_001",
            ...     dataset="ljspeech",
            ...     file_path="data/processed/lj_001.wav",
            ...     duration_sec=5.2,
            ...     sample_rate=16000,
            ...     channels=1,
            ...     is_degraded=False
            ... )
        """
        conn = self.connect()
        conn.execute(
            """
            INSERT INTO audio_files (
                file_id, dataset, file_path, duration_sec, sample_rate,
                channels, is_degraded, degradation_type, metadata
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            [
                file_id,
                dataset,
                file_path,
                duration_sec,
                sample_rate,
                channels,
                is_degraded,
                degradation_type,
                json.dumps(metadata) if metadata else None,
            ],
        )

    def upsert_audio_file(
        self,
        file_id: str,
        dataset: str,
        file_path: str,
        duration_sec: float,
        sample_rate: int,
        channels: int,
        is_degraded: bool,
        degradation_type: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Insert or update audio file metadata.

        If a record with the given file_id exists, it will be updated.
        Otherwise, a new record will be inserted.

        Args:
            file_id: Unique identifier for the file
            dataset: Dataset name (e.g., 'ljspeech', 'nisqa')
            file_path: Path to the audio file
            duration_sec: Duration in seconds
            sample_rate: Sample rate in Hz
            channels: Number of audio channels
            is_degraded: Whether this is degraded audio
            degradation_type: Type of degradation applied
            metadata: Additional metadata as JSON

        Example:
            >>> db.upsert_audio_file(
            ...     file_id="lj_001",
            ...     dataset="ljspeech",
            ...     file_path="data/processed/lj_001.wav",
            ...     duration_sec=5.2,
            ...     sample_rate=16000,
            ...     channels=1,
            ...     is_degraded=False
            ... )
        """
        conn = self.connect()
        # Check if record exists
        exists = conn.execute(
            "SELECT 1 FROM audio_files WHERE file_id = ?", [file_id]
        ).fetchone()

        if exists:
            # Update existing record (preserves dependent records like degradations)
            conn.execute(
                """
                UPDATE audio_files SET
                    dataset = ?,
                    file_path = ?,
                    duration_sec = ?,
                    sample_rate = ?,
                    channels = ?,
                    is_degraded = ?,
                    degradation_type = ?,
                    metadata = ?
                WHERE file_id = ?
            """,
                [
                    dataset,
                    file_path,
                    duration_sec,
                    sample_rate,
                    channels,
                    is_degraded,
                    degradation_type,
                    json.dumps(metadata) if metadata else None,
                    file_id,
                ],
            )
        else:
            # Insert new record
            conn.execute(
                """
                INSERT INTO audio_files (
                    file_id, dataset, file_path, duration_sec, sample_rate,
                    channels, is_degraded, degradation_type, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                [
                    file_id,
                    dataset,
                    file_path,
                    duration_sec,
                    sample_rate,
                    channels,
                    is_degraded,
                    degradation_type,
                    json.dumps(metadata) if metadata else None,
                ],
            )

    def insert_degradation(
        self,
        degradation_id: str,
        source_file_id: str,
        codec: str | None = None,
        codec_bitrate_kbps: float | None = None,
        bandwidth_hz: str | None = None,
        low_cutoff_hz: int | None = None,
        high_cutoff_hz: int | None = None,
        noise_type: str | None = None,
        snr_db: float | None = None,
        packet_loss_pct: float | None = None,
        jitter_ms: float | None = None,
    ) -> None:
        """Insert degradation parameters.

        Args:
            degradation_id: Unique identifier for this degradation
            source_file_id: ID of the source (clean) audio file
            codec: Codec used (e.g., 'mp3', 'opus')
            codec_bitrate_kbps: Codec bitrate
            bandwidth_hz: Bandwidth description
            low_cutoff_hz: Low frequency cutoff
            high_cutoff_hz: High frequency cutoff
            noise_type: Type of noise added
            snr_db: Signal-to-noise ratio
            packet_loss_pct: Packet loss percentage
            jitter_ms: Network jitter in milliseconds
        """
        conn = self.connect()
        conn.execute(
            """
            INSERT INTO degradations (
                degradation_id, source_file_id, codec, codec_bitrate_kbps,
                bandwidth_hz, low_cutoff_hz, high_cutoff_hz, noise_type,
                snr_db, packet_loss_pct, jitter_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            [
                degradation_id,
                source_file_id,
                codec,
                codec_bitrate_kbps,
                bandwidth_hz,
                low_cutoff_hz,
                high_cutoff_hz,
                noise_type,
                snr_db,
                packet_loss_pct,
                jitter_ms,
            ],
        )

    def upsert_degradation(
        self,
        degradation_id: str,
        source_file_id: str,
        codec: str | None = None,
        codec_bitrate_kbps: float | None = None,
        bandwidth_hz: str | None = None,
        low_cutoff_hz: int | None = None,
        high_cutoff_hz: int | None = None,
        noise_type: str | None = None,
        snr_db: float | None = None,
        packet_loss_pct: float | None = None,
        jitter_ms: float | None = None,
    ) -> None:
        """Insert or update degradation parameters.

        Uses DELETE + INSERT pattern for DuckDB compatibility.

        Args:
            degradation_id: Unique identifier for this degradation
            source_file_id: ID of the source (clean) audio file
            codec: Codec used (e.g., 'mp3', 'opus')
            codec_bitrate_kbps: Codec bitrate
            bandwidth_hz: Bandwidth description
            low_cutoff_hz: Low frequency cutoff
            high_cutoff_hz: High frequency cutoff
            noise_type: Type of noise added
            snr_db: Signal-to-noise ratio
            packet_loss_pct: Packet loss percentage
            jitter_ms: Network jitter in milliseconds
        """
        conn = self.connect()
        # Delete existing record first
        conn.execute("DELETE FROM degradations WHERE degradation_id = ?", [degradation_id])
        # Then insert new record
        conn.execute(
            """
            INSERT INTO degradations (
                degradation_id, source_file_id, codec, codec_bitrate_kbps,
                bandwidth_hz, low_cutoff_hz, high_cutoff_hz, noise_type,
                snr_db, packet_loss_pct, jitter_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            [
                degradation_id,
                source_file_id,
                codec,
                codec_bitrate_kbps,
                bandwidth_hz,
                low_cutoff_hz,
                high_cutoff_hz,
                noise_type,
                snr_db,
                packet_loss_pct,
                jitter_ms,
            ],
        )

    def insert_features(self, feature_id: str, file_id: str, features: dict[str, Any]) -> None:
        """Insert extracted features.

        Args:
            feature_id: Unique identifier for this feature set
            file_id: ID of the audio file
            features: Dictionary of feature names to values

        Example:
            >>> features = {
            ...     'mfcc_mean': [1.2, 0.5, ...],  # 13 values
            ...     'spectral_centroid_mean': 2500.0,
            ...     'f0_mean': 180.5,
            ...     ...
            ... }
            >>> db.insert_features("feat_001", "lj_001", features)
        """
        conn = self.connect()

        # Build column names and values dynamically
        columns = ["feature_id", "file_id"] + list(features.keys())
        placeholders = ", ".join(["?"] * len(columns))
        column_str = ", ".join(columns)

        values = [feature_id, file_id] + list(features.values())

        conn.execute(
            f"INSERT INTO features ({column_str}) VALUES ({placeholders})",
            values,
        )

    def upsert_features(self, file_id: str, features: dict[str, Any]) -> str:
        """Insert or update features for a file.

        Upserts based on file_id - replaces existing features if present.

        Args:
            file_id: ID of the audio file
            features: Dictionary of feature names to values

        Returns:
            The feature_id used for this record

        Example:
            >>> features = {'mfcc_mean': [1.2, 0.5, ...], 'f0_mean': 180.5}
            >>> feature_id = db.upsert_features("lj_001", features)
        """
        import uuid

        conn = self.connect()
        # Delete existing features for this file_id
        conn.execute("DELETE FROM features WHERE file_id = ?", [file_id])

        # Insert new features
        feature_id = f"feat_{uuid.uuid4().hex[:12]}"
        columns = ["feature_id", "file_id"] + list(features.keys())
        placeholders = ", ".join(["?"] * len(columns))
        column_str = ", ".join(columns)
        values = [feature_id, file_id] + list(features.values())

        conn.execute(
            f"INSERT INTO features ({column_str}) VALUES ({placeholders})",
            values,
        )
        return feature_id

    def insert_mos_score(
        self,
        score_id: str,
        file_id: str,
        dataset: str,
        mos_score: float,
        source: str,
        mos_std: float | None = None,
        num_raters: int | None = None,
        model_name: str | None = None,
    ) -> None:
        """Insert MOS score.

        Args:
            score_id: Unique identifier for this score
            file_id: ID of the audio file
            dataset: Dataset providing the score
            mos_score: MOS value (1.0 to 5.0)
            source: 'ground_truth' or 'predicted'
            mos_std: Standard deviation of ratings
            num_raters: Number of human raters
            model_name: Name of prediction model (if predicted)
        """
        conn = self.connect()
        conn.execute(
            """
            INSERT INTO mos_scores (
                score_id, file_id, dataset, mos_score, mos_std,
                num_raters, source, model_name, predicted_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            [
                score_id,
                file_id,
                dataset,
                mos_score,
                mos_std,
                num_raters,
                source,
                model_name,
                datetime.now() if source == "predicted" else None,
            ],
        )

    def upsert_mos_score(
        self,
        file_id: str,
        dataset: str,
        mos_score: float,
        source: str,
        mos_std: float | None = None,
        num_raters: int | None = None,
        model_name: str | None = None,
    ) -> None:
        """Insert or update MOS score.

        Upserts based on (file_id, dataset, source) - replaces existing record if present.

        Args:
            file_id: ID of the audio file
            dataset: Dataset providing the score
            mos_score: MOS value (1.0 to 5.0)
            source: 'ground_truth' or 'predicted'
            mos_std: Standard deviation of ratings
            num_raters: Number of human raters
            model_name: Name of prediction model (if predicted)
        """
        import uuid

        conn = self.connect()
        # Delete existing record with same file_id, dataset, source
        conn.execute(
            "DELETE FROM mos_scores WHERE file_id = ? AND dataset = ? AND source = ?",
            [file_id, dataset, source],
        )
        # Insert new record
        score_id = f"mos_{uuid.uuid4().hex[:12]}"
        conn.execute(
            """
            INSERT INTO mos_scores (
                score_id, file_id, dataset, mos_score, mos_std,
                num_raters, source, model_name, predicted_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
            [
                score_id,
                file_id,
                dataset,
                mos_score,
                mos_std,
                num_raters,
                source,
                model_name,
                datetime.now() if source == "predicted" else None,
            ],
        )

    def insert_business_impact(
        self, metric_id: str, file_id: str, mos_score: float, metrics: dict[str, float]
    ) -> None:
        """Insert business impact metrics.

        Args:
            metric_id: Unique identifier for these metrics
            file_id: ID of the audio file
            mos_score: Associated MOS score
            metrics: Dictionary of metric names to values
        """
        conn = self.connect()

        columns = ["metric_id", "file_id", "mos_score"] + list(metrics.keys())
        placeholders = ", ".join(["?"] * len(columns))
        column_str = ", ".join(columns)

        values = [metric_id, file_id, mos_score] + list(metrics.values())

        conn.execute(
            f"INSERT INTO business_impact ({column_str}) VALUES ({placeholders})",
            values,
        )

    def query_to_dataframe(self, query: str) -> pd.DataFrame:
        """Execute a SQL query and return results as DataFrame.

        Args:
            query: SQL query string

        Returns:
            Pandas DataFrame with query results

        Example:
            >>> df = db.query_to_dataframe("SELECT * FROM audio_files LIMIT 10")
            >>> print(df.head())
        """
        conn = self.connect()
        return conn.execute(query).df()

    def get_audio_files(
        self, dataset: str | None = None, is_degraded: bool | None = None
    ) -> pd.DataFrame:
        """Get audio files with optional filtering.

        Args:
            dataset: Filter by dataset name
            is_degraded: Filter by degradation status

        Returns:
            DataFrame of audio files
        """
        conn = self.connect()
        query = "SELECT * FROM audio_files WHERE 1=1"
        params: list[Any] = []
        if dataset:
            query += " AND dataset = ?"
            params.append(dataset)
        if is_degraded is not None:
            query += " AND is_degraded = ?"
            params.append(is_degraded)

        return conn.execute(query, params).df()

    def get_features_with_mos(self, source: str = "ground_truth") -> pd.DataFrame:
        """Get features joined with MOS scores for modeling.

        Args:
            source: 'ground_truth' or 'predicted'

        Returns:
            DataFrame with features and MOS scores

        Example:
            >>> train_data = db.get_features_with_mos("ground_truth")
            >>> X = train_data.drop(columns=['mos_score'])
            >>> y = train_data['mos_score']
        """
        conn = self.connect()
        query = """
            SELECT
                f.*,
                m.mos_score,
                m.dataset as mos_dataset,
                a.dataset as audio_dataset,
                a.is_degraded,
                a.degradation_type
            FROM features f
            JOIN audio_files a ON f.file_id = a.file_id
            JOIN mos_scores m ON f.file_id = m.file_id
            WHERE m.source = ?
        """
        return conn.execute(query, [source]).df()

    def get_business_metrics_summary(self) -> pd.DataFrame:
        """Get summary statistics of business impact metrics.

        Returns:
            DataFrame with aggregated business metrics by MOS bucket
        """
        query = """
            SELECT
                CASE
                    WHEN mos_score >= 4.5 THEN 'Excellent (4.5-5.0)'
                    WHEN mos_score >= 4.0 THEN 'Good (4.0-4.5)'
                    WHEN mos_score >= 3.0 THEN 'Fair (3.0-4.0)'
                    WHEN mos_score >= 2.0 THEN 'Poor (2.0-3.0)'
                    ELSE 'Bad (1.0-2.0)'
                END as mos_bucket,
                COUNT(*) as num_samples,
                AVG(communication_clarity_index) as avg_clarity_index,
                AVG(effective_meeting_time_pct) as avg_meeting_effectiveness,
                AVG(annual_cost_per_employee) as avg_annual_cost,
                AVG(cognitive_load_index) as avg_cognitive_load,
                AVG(frustration_likelihood) as avg_frustration
            FROM business_impact
            GROUP BY mos_bucket
            ORDER BY MIN(mos_score) DESC
        """
        return self.query_to_dataframe(query)

    def get_all_features(self) -> pd.DataFrame:
        """Get all features from database.

        Returns:
            DataFrame with all feature records

        Example:
            >>> df = db.get_all_features()
            >>> print(f"Total features: {len(df)}")
        """
        return self.query_to_dataframe("SELECT * FROM features")

    def file_exists(self, table: str, file_id: str) -> bool:
        """Check if a file_id exists in a table.

        Args:
            table: Table name to check (audio_files, features, etc.)
            file_id: The file_id to look for

        Returns:
            True if the file_id exists in the table

        Example:
            >>> if not db.file_exists("audio_files", "lj_001"):
            ...     db.insert_audio_file(file_id="lj_001", ...)
        """
        # Validate table name to prevent SQL injection
        valid_tables = {"audio_files", "features", "degradations", "mos_scores", "business_impact"}
        if table not in valid_tables:
            raise ValueError(f"Invalid table name: {table}. Must be one of {valid_tables}")

        conn = self.connect()
        result = conn.execute(
            f"SELECT COUNT(*) FROM {table} WHERE file_id = ?", [file_id]
        ).fetchone()
        return result[0] > 0 if result else False

    def count_rows(self, table: str) -> int:
        """Count rows in a table.

        Args:
            table: Table name to count

        Returns:
            Number of rows in the table

        Example:
            >>> total = db.count_rows("features")
            >>> print(f"Total feature records: {total}")
        """
        # Validate table name to prevent SQL injection
        valid_tables = {"audio_files", "features", "degradations", "mos_scores", "business_impact"}
        if table not in valid_tables:
            raise ValueError(f"Invalid table name: {table}. Must be one of {valid_tables}")

        conn = self.connect()
        result = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        return result[0] if result else 0

    def delete_by_file_id(self, table: str, file_id: str) -> int:
        """Delete rows by file_id.

        Args:
            table: Table name to delete from
            file_id: The file_id to delete

        Returns:
            Number of rows deleted

        Example:
            >>> deleted = db.delete_by_file_id("features", "lj_001")
            >>> print(f"Deleted {deleted} feature records")
        """
        # Validate table name to prevent SQL injection
        valid_tables = {"audio_files", "features", "degradations", "mos_scores", "business_impact"}
        if table not in valid_tables:
            raise ValueError(f"Invalid table name: {table}. Must be one of {valid_tables}")

        conn = self.connect()
        # Count rows before delete (DuckDB doesn't support rowcount)
        result = conn.execute(
            f"SELECT COUNT(*) FROM {table} WHERE file_id = ?", [file_id]
        ).fetchone()
        count_before = result[0] if result else 0
        conn.execute(f"DELETE FROM {table} WHERE file_id = ?", [file_id])
        return count_before

    def __enter__(self):
        """Context manager entry."""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
