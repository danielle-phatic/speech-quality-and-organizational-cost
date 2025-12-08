"""Dataset downloading and organization.

This module handles downloading publicly available speech datasets including
LJSpeech, Common Voice, NISQA, and VoiceMOS.

Example:
    >>> from speech_quality.data.download import DatasetDownloader
    >>> downloader = DatasetDownloader()
    >>> downloader.download_ljspeech()
"""

import tarfile
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import structlog
from tqdm import tqdm

from speech_quality.core.config import Config, get_config

logger = structlog.get_logger()


class DownloadProgressBar(tqdm):
    """Progress bar for downloads."""

    def update_to(self, b=1, bsize=1, tsize=None):
        """Update progress bar.

        Args:
            b: Number of blocks transferred
            bsize: Size of each block
            tsize: Total size
        """
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


class DatasetDownloader:
    """Download and extract speech quality datasets."""

    def __init__(self, config: Config | None = None):
        """Initialize downloader.

        Args:
            config: Configuration object. Loads default if not provided.
        """
        self.config = config or get_config()
        self.data_dir = Path("data/raw")
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def download_file(self, url: str, dest_path: Path, desc: str = "Downloading") -> Path:
        """Download a file with progress bar.

        Args:
            url: URL to download from
            dest_path: Destination file path
            desc: Description for progress bar

        Returns:
            Path to downloaded file
        """
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info("downloading_file", url=url, dest=str(dest_path))

        with DownloadProgressBar(unit="B", unit_scale=True, miniters=1, desc=desc) as progress_bar:
            urlretrieve(url, dest_path, reporthook=progress_bar.update_to)

        logger.info("download_complete", size_mb=dest_path.stat().st_size / 1024 / 1024)
        return dest_path

    def extract_tar(self, tar_path: Path, extract_to: Path) -> None:
        """Extract tar.bz2 archive.

        Args:
            tar_path: Path to tar archive
            extract_to: Directory to extract to
        """
        logger.info("extracting_archive", archive=str(tar_path))
        extract_to.mkdir(parents=True, exist_ok=True)

        with tarfile.open(tar_path, "r:bz2") as tar:
            tar.extractall(extract_to)

        logger.info("extraction_complete", dest=str(extract_to))

    def extract_zip(self, zip_path: Path, extract_to: Path) -> None:
        """Extract zip archive.

        Args:
            zip_path: Path to zip archive
            extract_to: Directory to extract to
        """
        logger.info("extracting_archive", archive=str(zip_path))
        extract_to.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(extract_to)

        logger.info("extraction_complete", dest=str(extract_to))

    def download_ljspeech(self) -> Path:
        """Download LJ Speech dataset.

        Returns:
            Path to extracted dataset

        Example:
            >>> downloader = DatasetDownloader()
            >>> lj_path = downloader.download_ljspeech()
            >>> print(f"Dataset extracted to: {lj_path}")
        """
        dataset_config = self.config.get_dataset_config("ljspeech")
        dest_dir = self.data_dir / "ljspeech"

        if dest_dir.exists() and any(dest_dir.iterdir()):
            logger.info("dataset_already_exists", dataset="ljspeech", path=str(dest_dir))
            return dest_dir

        # Download tar.bz2
        tar_path = self.data_dir / "ljspeech.tar.bz2"
        if not tar_path.exists():
            self.download_file(dataset_config.url, tar_path, desc="Downloading LJ Speech (2.6 GB)")

        # Extract
        self.extract_tar(tar_path, self.data_dir)

        # Rename to standard directory name
        extracted_dir = self.data_dir / "LJSpeech-1.1"
        if extracted_dir.exists():
            extracted_dir.rename(dest_dir)

        # Clean up archive
        tar_path.unlink()

        logger.info(
            "dataset_ready",
            dataset="ljspeech",
            path=str(dest_dir),
            num_files=len(list(dest_dir.glob("**/*.wav"))),
        )

        return dest_dir

    def download_nisqa(self) -> Path:
        """Download NISQA corpus.

        Note:
            NISQA dataset requires downloading from GitHub releases.
            This function provides instructions if manual download is needed.

        Returns:
            Path to NISQA directory
        """
        _ = self.config.get_dataset_config("nisqa")  # Validate config exists
        dest_dir = self.data_dir / "nisqa"

        if dest_dir.exists() and any(dest_dir.iterdir()):
            logger.info("dataset_already_exists", dataset="nisqa", path=str(dest_dir))
            return dest_dir

        dest_dir.mkdir(parents=True, exist_ok=True)

        # Create instructions file
        instructions = """
# NISQA Dataset Download Instructions

The NISQA dataset is available from GitHub:
https://github.com/gabrielmittag/NISQA

## Download Steps:

1. Visit the releases page:
   https://github.com/gabrielmittag/NISQA/releases

2. Download the NISQA Corpus datasets:
   - NISQA_TRAIN_SIM (simulated degradations)
   - NISQA_TRAIN_LIVE (live degradations)
   - NISQA_TEST_FOR (live degradations)
   - NISQA_TEST_LIVETALK (VoIP quality)

3. Extract all datasets to this directory: {dest_dir}

4. The structure should look like:
   nisqa/
   ├── NISQA_TRAIN_SIM/
   ├── NISQA_TRAIN_LIVE/
   ├── NISQA_TEST_FOR/
   └── NISQA_TEST_LIVETALK/

Each subdirectory should contain:
- wav files (audio files)
- csv files (MOS ratings and metadata)

5. After downloading, run the validation script:
   python scripts/02_validate_audio.py --dataset nisqa
"""
        (dest_dir / "DOWNLOAD_INSTRUCTIONS.txt").write_text(instructions.format(dest_dir=dest_dir))

        logger.warning(
            "manual_download_required",
            dataset="nisqa",
            instructions_file=str(dest_dir / "DOWNLOAD_INSTRUCTIONS.txt"),
        )

        return dest_dir

    def download_voicemos(self) -> Path:
        """Download VoiceMOS Challenge dataset.

        Note:
            VoiceMOS dataset requires downloading from GitHub.
            This function provides instructions.

        Returns:
            Path to VoiceMOS directory
        """
        dest_dir = self.data_dir / "voicemos"

        if dest_dir.exists() and any(dest_dir.iterdir()):
            logger.info("dataset_already_exists", dataset="voicemos", path=str(dest_dir))
            return dest_dir

        dest_dir.mkdir(parents=True, exist_ok=True)

        instructions = """
# VoiceMOS Challenge Dataset Download Instructions

The VoiceMOS Challenge 2022 dataset is available from Zenodo:
https://zenodo.org/records/6572573

## Download Steps:

1. Download the main and OOD datasets from Zenodo

2. Extract both archives to: {dest_dir}

3. Expected structure after extraction:
   voicemos/
   ├── main/
   │   ├── DATA/
   │   │   ├── wav/                    # Audio files (.wav)
   │   │   ├── sets/
   │   │   │   ├── TRAINSET/
   │   │   │   ├── DEVSET/
   │   │   │   ├── TESTSET/
   │   │   │   ├── train_mos_list.txt  # MOS scores (utterance_id,score)
   │   │   │   ├── val_mos_list.txt
   │   │   │   └── test_mos_list.txt
   │   │   └── mydata_system.csv       # System-level scores
   │   └── README.txt
   └── ood/
       └── DATA/
           └── (similar structure with UNLABELEDSET)

4. MOS file format (train_mos_list.txt):
   sys1234-utt001,3.45
   sys1234-utt002,4.12
   ...

5. After downloading, run validation:
   python scripts/02_validate_audio.py --dataset voicemos
"""
        (dest_dir / "DOWNLOAD_INSTRUCTIONS.txt").write_text(instructions.format(dest_dir=dest_dir))

        logger.warning(
            "manual_download_required",
            dataset="voicemos",
            instructions_file=str(dest_dir / "DOWNLOAD_INSTRUCTIONS.txt"),
        )

        return dest_dir

    def download_all(self) -> dict[str, Path]:
        """Download all available datasets.

        Returns:
            Dictionary mapping dataset names to their paths

        Example:
            >>> downloader = DatasetDownloader()
            >>> paths = downloader.download_all()
            >>> print(f"LJSpeech: {paths['ljspeech']}")
        """
        results = {}

        logger.info("starting_all_downloads")

        # LJSpeech can be auto-downloaded
        try:
            results["ljspeech"] = self.download_ljspeech()
        except Exception as e:
            logger.error("download_failed", dataset="ljspeech", error=str(e))

        # NISQA and VoiceMOS require manual download
        results["nisqa"] = self.download_nisqa()
        results["voicemos"] = self.download_voicemos()

        logger.info("downloads_complete", datasets=list(results.keys()))

        return results


def main():
    """Command-line interface for dataset downloading."""
    import argparse

    parser = argparse.ArgumentParser(description="Download speech quality datasets")
    parser.add_argument(
        "--dataset",
        choices=["ljspeech", "nisqa", "voicemos", "all"],
        default="all",
        help="Dataset to download",
    )

    args = parser.parse_args()

    downloader = DatasetDownloader()

    if args.dataset == "all":
        downloader.download_all()
    elif args.dataset == "ljspeech":
        downloader.download_ljspeech()
    elif args.dataset == "nisqa":
        downloader.download_nisqa()
    elif args.dataset == "voicemos":
        downloader.download_voicemos()


if __name__ == "__main__":
    main()
