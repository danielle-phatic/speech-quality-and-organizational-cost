"""Codec compression degradations (MP3, Opus, AMR).

Simulates various codec compressions at different bitrates to model
real-world audio quality degradation in virtual communication systems.

Example:
    >>> from speech_quality.degradation.codec import CodecDegrader
    >>> degrader = CodecDegrader()
    >>> degrader.apply_mp3_compression("input.wav", "output.wav", bitrate_kbps=64)
"""

import subprocess
import tempfile
from pathlib import Path

import soundfile as sf
import structlog
from pydub import AudioSegment

logger = structlog.get_logger()


class CodecDegrader:
    """Apply codec compression degradations."""

    def __init__(self):
        """Initialize codec degrader."""
        pass

    def apply_mp3_compression(
        self, input_path: Path, output_path: Path, bitrate_kbps: int = 64
    ) -> bool:
        """Apply MP3 compression.

        Args:
            input_path: Path to input WAV file
            output_path: Path to save degraded audio
            bitrate_kbps: MP3 bitrate (e.g., 64, 128, 192)

        Returns:
            True if successful

        Example:
            >>> degrader = CodecDegrader()
            >>> degrader.apply_mp3_compression("clean.wav", "degraded.wav", 64)
        """
        try:
            # Load audio
            audio = AudioSegment.from_wav(input_path)

            # Create temporary MP3
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp_mp3:
                tmp_mp3_path = tmp_mp3.name

            # Export as MP3 with specified bitrate
            audio.export(tmp_mp3_path, format="mp3", bitrate=f"{bitrate_kbps}k")

            # Re-import from MP3 (lossy compression)
            degraded_audio = AudioSegment.from_mp3(tmp_mp3_path)

            # Export back to WAV
            output_path.parent.mkdir(parents=True, exist_ok=True)
            degraded_audio.export(output_path, format="wav")

            # Clean up
            Path(tmp_mp3_path).unlink()

            logger.info(
                "mp3_compression_applied",
                input=str(input_path),
                output=str(output_path),
                bitrate_kbps=bitrate_kbps,
            )
            return True

        except Exception as e:
            logger.error("mp3_compression_failed", error=str(e), input=str(input_path))
            return False

    def apply_opus_compression(
        self, input_path: Path, output_path: Path, bitrate_kbps: int = 32
    ) -> bool:
        """Apply Opus compression.

        Note:
            Requires ffmpeg with Opus support installed.

        Args:
            input_path: Path to input WAV file
            output_path: Path to save degraded audio
            bitrate_kbps: Opus bitrate (e.g., 16, 32, 64)

        Returns:
            True if successful
        """
        try:
            # Create temporary Opus file
            with tempfile.NamedTemporaryFile(suffix=".opus", delete=False) as tmp_opus:
                tmp_opus_path = tmp_opus.name

            # Encode to Opus using ffmpeg
            encode_cmd = [
                "ffmpeg",
                "-y",  # Overwrite output
                "-i",
                str(input_path),
                "-c:a",
                "libopus",
                "-b:a",
                f"{bitrate_kbps}k",
                tmp_opus_path,
            ]

            subprocess.run(encode_cmd, check=True, capture_output=True)

            # Decode back to WAV
            output_path.parent.mkdir(parents=True, exist_ok=True)
            decode_cmd = [
                "ffmpeg",
                "-y",
                "-i",
                tmp_opus_path,
                "-acodec",
                "pcm_s16le",
                str(output_path),
            ]

            subprocess.run(decode_cmd, check=True, capture_output=True)

            # Clean up
            Path(tmp_opus_path).unlink()

            logger.info(
                "opus_compression_applied",
                input=str(input_path),
                output=str(output_path),
                bitrate_kbps=bitrate_kbps,
            )
            return True

        except subprocess.CalledProcessError as e:
            logger.error(
                "opus_compression_failed",
                error=str(e.stderr),
                note="Ensure ffmpeg with libopus is installed",
            )
            return False
        except Exception as e:
            logger.error("opus_compression_failed", error=str(e))
            return False

    def apply_amr_compression(
        self, input_path: Path, output_path: Path, mode: str = "AMR-NB"
    ) -> bool:
        """Apply AMR compression (narrowband).

        Args:
            input_path: Path to input WAV file
            output_path: Path to save degraded audio
            mode: 'AMR-NB' (narrowband, 8kHz) or 'AMR-WB' (wideband, 16kHz)

        Returns:
            True if successful
        """
        try:
            # Load and resample for AMR
            audio, sr = sf.read(input_path)

            # AMR-NB requires 8kHz, AMR-WB requires 16kHz
            import librosa

            target_sr = 8000 if mode == "AMR-NB" else 16000
            audio_resampled = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)

            # Create temporary AMR file
            with tempfile.NamedTemporaryFile(suffix=".amr", delete=False) as tmp_amr:
                tmp_amr_path = tmp_amr.name

            # Save resampled audio
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
                tmp_wav_path = tmp_wav.name
                sf.write(tmp_wav_path, audio_resampled, target_sr)

            # Encode to AMR using ffmpeg
            codec = "libopencore_amrnb" if mode == "AMR-NB" else "libopencore_amrwb"
            encode_cmd = ["ffmpeg", "-y", "-i", tmp_wav_path, "-c:a", codec, tmp_amr_path]

            subprocess.run(encode_cmd, check=True, capture_output=True)

            # Decode back to WAV (still at AMR sample rate)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_decoded:
                tmp_decoded_path = tmp_decoded.name

            decode_cmd = [
                "ffmpeg",
                "-y",
                "-i",
                tmp_amr_path,
                "-acodec",
                "pcm_s16le",
                tmp_decoded_path,
            ]

            subprocess.run(decode_cmd, check=True, capture_output=True)

            # Resample back to original sample rate for pipeline consistency
            # (AMR quality loss is already captured, this just maintains 16kHz output)
            decoded_audio, decoded_sr = sf.read(tmp_decoded_path)
            if decoded_sr != sr:
                decoded_audio = librosa.resample(
                    decoded_audio, orig_sr=decoded_sr, target_sr=sr
                )

            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(output_path, decoded_audio, sr)

            # Clean up
            Path(tmp_amr_path).unlink()
            Path(tmp_wav_path).unlink()
            Path(tmp_decoded_path).unlink()

            logger.info(
                "amr_compression_applied",
                input=str(input_path),
                output=str(output_path),
                mode=mode,
            )
            return True

        except Exception as e:
            logger.error("amr_compression_failed", error=str(e))
            return False

    def apply_codec_degradation(
        self, input_path: Path, output_path: Path, codec_name: str, config: dict
    ) -> bool:
        """Apply codec degradation based on configuration.

        Args:
            input_path: Path to input file
            output_path: Path to save output
            codec_name: Name of codec configuration
            config: Codec configuration dict

        Returns:
            True if successful
        """
        codec_type = config.get("type", "").lower()

        if codec_type == "mp3":
            return self.apply_mp3_compression(
                input_path, output_path, bitrate_kbps=config["bitrate_kbps"]
            )
        elif codec_type == "opus":
            return self.apply_opus_compression(
                input_path, output_path, bitrate_kbps=config["bitrate_kbps"]
            )
        elif codec_type in ["amr-nb", "amr-wb"]:
            mode = "AMR-NB" if codec_type == "amr-nb" else "AMR-WB"
            return self.apply_amr_compression(input_path, output_path, mode=mode)
        else:
            logger.error("unknown_codec_type", codec_type=codec_type)
            return False
