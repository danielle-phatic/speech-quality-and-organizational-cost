"""Features module for audio feature extraction and selection.

Provides comprehensive feature extraction from audio files
and feature selection utilities.

Example:
    >>> from speech_quality.features import FeatureExtractor, FeatureSelector
    >>> extractor = FeatureExtractor()
    >>> features = extractor.extract_from_file("audio.wav")
"""

from speech_quality.features.extractor import FeatureExtractor
from speech_quality.features.selection import (
    FeatureSelector,
    quick_select,
)

__all__ = [
    "FeatureExtractor",
    "FeatureSelector",
    "quick_select",
]
