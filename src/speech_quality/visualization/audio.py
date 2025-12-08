"""Audio visualization functions.

Provides visualizations for audio waveforms, spectrograms,
and comparative audio analysis.

Example:
    >>> from speech_quality.visualization.audio import plot_spectrogram_comparison
    >>> fig = plot_spectrogram_comparison(clean_audio, degraded_audio, sr=16000)
"""

from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

# Set default style
plt.style.use("seaborn-v0_8-whitegrid")


def plot_waveform(
    audio: np.ndarray,
    sr: int,
    title: str = "Waveform",
    figsize: tuple[int, int] = (12, 4),
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot audio waveform.

    Args:
        audio: Audio samples
        sr: Sample rate
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure

    Returns:
        Matplotlib figure

    Example:
        >>> audio, sr = librosa.load("audio.wav")
        >>> fig = plot_waveform(audio, sr)
    """
    fig, ax = plt.subplots(figsize=figsize)

    times = np.arange(len(audio)) / sr
    ax.plot(times, audio, color="steelblue", linewidth=0.5)
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Amplitude", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlim(0, times[-1])

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_spectrogram(
    audio: np.ndarray,
    sr: int,
    title: str = "Spectrogram",
    n_fft: int = 2048,
    hop_length: int = 512,
    figsize: tuple[int, int] = (12, 6),
    cmap: str = "viridis",
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot spectrogram of audio.

    Args:
        audio: Audio samples
        sr: Sample rate
        title: Plot title
        n_fft: FFT window size
        hop_length: Hop length
        figsize: Figure size
        cmap: Colormap
        save_path: Path to save figure

    Returns:
        Matplotlib figure

    Example:
        >>> fig = plot_spectrogram(audio, sr=16000)
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Compute spectrogram
    D = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)
    D_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)

    # Plot
    img = librosa.display.specshow(
        D_db, sr=sr, hop_length=hop_length, x_axis="time", y_axis="hz", ax=ax, cmap=cmap
    )
    fig.colorbar(img, ax=ax, format="%+2.0f dB", label="Magnitude (dB)")
    ax.set_title(title, fontsize=14, fontweight="bold")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_mel_spectrogram(
    audio: np.ndarray,
    sr: int,
    title: str = "Mel Spectrogram",
    n_mels: int = 128,
    n_fft: int = 2048,
    hop_length: int = 512,
    figsize: tuple[int, int] = (12, 6),
    cmap: str = "viridis",
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot mel spectrogram of audio.

    Args:
        audio: Audio samples
        sr: Sample rate
        title: Plot title
        n_mels: Number of mel bands
        n_fft: FFT window size
        hop_length: Hop length
        figsize: Figure size
        cmap: Colormap
        save_path: Path to save figure

    Returns:
        Matplotlib figure

    Example:
        >>> fig = plot_mel_spectrogram(audio, sr=16000)
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Compute mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)

    # Plot
    img = librosa.display.specshow(
        mel_db, sr=sr, hop_length=hop_length, x_axis="time", y_axis="mel", ax=ax, cmap=cmap
    )
    fig.colorbar(img, ax=ax, format="%+2.0f dB", label="Magnitude (dB)")
    ax.set_title(title, fontsize=14, fontweight="bold")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_spectrogram_comparison(
    audio_clean: np.ndarray,
    audio_degraded: np.ndarray,
    sr: int,
    title_clean: str = "Clean Audio",
    title_degraded: str = "Degraded Audio",
    n_fft: int = 2048,
    hop_length: int = 512,
    figsize: tuple[int, int] = (14, 8),
    cmap: str = "viridis",
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot side-by-side comparison of clean and degraded audio spectrograms.

    Args:
        audio_clean: Clean audio samples
        audio_degraded: Degraded audio samples
        sr: Sample rate
        title_clean: Title for clean audio
        title_degraded: Title for degraded audio
        n_fft: FFT window size
        hop_length: Hop length
        figsize: Figure size
        cmap: Colormap
        save_path: Path to save figure

    Returns:
        Matplotlib figure

    Example:
        >>> fig = plot_spectrogram_comparison(clean, degraded, sr=16000)
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # Clean audio
    axes[0, 0].plot(np.arange(len(audio_clean)) / sr, audio_clean, color="steelblue", linewidth=0.5)
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Amplitude")
    axes[0, 0].set_title(f"{title_clean} - Waveform", fontsize=12, fontweight="bold")

    D_clean = librosa.stft(audio_clean, n_fft=n_fft, hop_length=hop_length)
    D_clean_db = librosa.amplitude_to_db(np.abs(D_clean), ref=np.max)
    img1 = librosa.display.specshow(
        D_clean_db,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="hz",
        ax=axes[1, 0],
        cmap=cmap,
    )
    fig.colorbar(img1, ax=axes[1, 0], format="%+2.0f dB")
    axes[1, 0].set_title(f"{title_clean} - Spectrogram", fontsize=12, fontweight="bold")

    # Degraded audio
    axes[0, 1].plot(
        np.arange(len(audio_degraded)) / sr, audio_degraded, color="coral", linewidth=0.5
    )
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Amplitude")
    axes[0, 1].set_title(f"{title_degraded} - Waveform", fontsize=12, fontweight="bold")

    D_degraded = librosa.stft(audio_degraded, n_fft=n_fft, hop_length=hop_length)
    D_degraded_db = librosa.amplitude_to_db(np.abs(D_degraded), ref=np.max)
    img2 = librosa.display.specshow(
        D_degraded_db,
        sr=sr,
        hop_length=hop_length,
        x_axis="time",
        y_axis="hz",
        ax=axes[1, 1],
        cmap=cmap,
    )
    fig.colorbar(img2, ax=axes[1, 1], format="%+2.0f dB")
    axes[1, 1].set_title(f"{title_degraded} - Spectrogram", fontsize=12, fontweight="bold")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_frequency_response(
    audio: np.ndarray,
    sr: int,
    title: str = "Frequency Response",
    figsize: tuple[int, int] = (12, 5),
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot frequency response (power spectrum) of audio.

    Args:
        audio: Audio samples
        sr: Sample rate
        title: Plot title
        figsize: Figure size
        save_path: Path to save figure

    Returns:
        Matplotlib figure

    Example:
        >>> fig = plot_frequency_response(audio, sr=16000)
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Compute FFT
    n = len(audio)
    fft = np.fft.rfft(audio)
    freqs = np.fft.rfftfreq(n, 1 / sr)
    power_db = 20 * np.log10(np.abs(fft) + 1e-10)

    ax.plot(freqs, power_db, color="steelblue", linewidth=0.5)
    ax.set_xlabel("Frequency (Hz)", fontsize=12)
    ax.set_ylabel("Power (dB)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlim(0, sr / 2)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_degradation_grid(
    audio_files: list[tuple[np.ndarray, str]],
    sr: int,
    suptitle: str = "Degradation Comparison",
    n_fft: int = 2048,
    hop_length: int = 512,
    ncols: int = 3,
    figsize: tuple[int, int] | None = None,
    cmap: str = "viridis",
    save_path: Path | None = None,
) -> plt.Figure:
    """Plot grid of spectrograms for multiple degradation types.

    Args:
        audio_files: List of (audio_array, label) tuples
        sr: Sample rate
        suptitle: Super title for the figure
        n_fft: FFT window size
        hop_length: Hop length
        ncols: Number of columns
        figsize: Figure size
        cmap: Colormap
        save_path: Path to save figure

    Returns:
        Matplotlib figure

    Example:
        >>> audio_files = [(clean, "Clean"), (noisy, "Noisy 15dB"), (codec, "Opus 32k")]
        >>> fig = plot_degradation_grid(audio_files, sr=16000)
    """
    nrows = (len(audio_files) + ncols - 1) // ncols
    if figsize is None:
        figsize = (5 * ncols, 4 * nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.array(axes).flatten() if nrows > 1 or ncols > 1 else [axes]

    for i, (audio, label) in enumerate(audio_files):
        ax = axes[i]
        D = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)
        D_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)

        librosa.display.specshow(
            D_db, sr=sr, hop_length=hop_length, x_axis="time", y_axis="hz", ax=ax, cmap=cmap
        )
        ax.set_title(label, fontsize=11, fontweight="bold")

    # Hide empty subplots
    for j in range(len(audio_files), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def load_audio_for_visualization(
    audio_path: str | Path,
    sr: int | None = None,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    """Load audio file for visualization.

    Args:
        audio_path: Path to audio file
        sr: Target sample rate (None for native)
        mono: Convert to mono

    Returns:
        Tuple of (audio samples, sample rate)

    Example:
        >>> audio, sr = load_audio_for_visualization("audio.wav", sr=16000)
    """
    audio, native_sr = sf.read(audio_path)

    if mono and len(audio.shape) > 1:
        audio = librosa.to_mono(audio.T)

    if sr is not None and sr != native_sr:
        audio = librosa.resample(audio, orig_sr=native_sr, target_sr=sr)
        return audio, sr

    return audio, native_sr
