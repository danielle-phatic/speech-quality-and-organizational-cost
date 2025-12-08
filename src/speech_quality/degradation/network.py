"""Network impairment degradations.

Simulates packet loss, jitter, and other network-related degradations
common in VoIP and video conferencing.

Example:
    >>> from speech_quality.degradation.network import NetworkDegrader
    >>> degrader = NetworkDegrader()
    >>> degrader.apply_packet_loss("input.wav", "output.wav", loss_rate=0.05)
"""

from pathlib import Path

import numpy as np
import soundfile as sf
import structlog

logger = structlog.get_logger()


class NetworkDegrader:
    """Apply network-related degradations to audio."""

    def __init__(self):
        """Initialize network degrader."""
        pass

    def apply_packet_loss(
        self,
        input_path: Path,
        output_path: Path,
        loss_rate: float,
        packet_size_ms: int = 20,
    ) -> tuple[bool, float]:
        """Simulate packet loss in VoIP communication.

        Args:
            input_path: Path to input audio
            output_path: Path to save degraded audio
            loss_rate: Packet loss rate (0.0 to 1.0)
            packet_size_ms: Size of each packet in milliseconds

        Returns:
            Tuple of (success, actual_loss_rate)

        Example:
            >>> degrader = NetworkDegrader()
            >>> success, loss = degrader.apply_packet_loss(
            ...     Path("clean.wav"),
            ...     Path("lossy.wav"),
            ...     loss_rate=0.05  # 5% packet loss
            ... )
        """
        try:
            # Load audio
            audio, sr = sf.read(input_path)

            # Calculate packet size in samples
            packet_size_samples = int((packet_size_ms / 1000.0) * sr)

            # Create copy of audio
            degraded_audio = audio.copy()

            # Calculate number of packets
            num_packets = len(audio) // packet_size_samples

            # Randomly drop packets
            packets_lost = 0
            for i in range(num_packets):
                if np.random.random() < loss_rate:
                    # Zero out this packet (simulate lost packet)
                    start_idx = i * packet_size_samples
                    end_idx = min((i + 1) * packet_size_samples, len(audio))

                    # Apply packet loss concealment (simple interpolation)
                    # In practice, codecs use more sophisticated PLC
                    if i > 0 and i < num_packets - 1:
                        # Interpolate from previous and next packets
                        prev_sample = degraded_audio[start_idx - 1]
                        next_idx = min(end_idx, len(degraded_audio) - 1)
                        next_sample = audio[next_idx]

                        # Linear interpolation
                        degraded_audio[start_idx:end_idx] = np.linspace(
                            prev_sample, next_sample, end_idx - start_idx
                        )
                    else:
                        # At boundaries, just zero out
                        degraded_audio[start_idx:end_idx] = 0

                    packets_lost += 1

            # Calculate actual loss rate
            actual_loss_rate = packets_lost / num_packets if num_packets > 0 else 0

            # Save degraded audio
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(output_path, degraded_audio, sr)

            logger.info(
                "packet_loss_applied",
                input=str(input_path),
                output=str(output_path),
                target_loss_rate=loss_rate,
                actual_loss_rate=actual_loss_rate,
                packets_lost=packets_lost,
                total_packets=num_packets,
            )

            return True, actual_loss_rate

        except Exception as e:
            logger.error("packet_loss_failed", error=str(e), input=str(input_path))
            return False, 0.0

    def apply_jitter(
        self,
        input_path: Path,
        output_path: Path,
        jitter_ms: int = 10,
        buffer_ms: int = 50,
    ) -> bool:
        """Simulate network jitter.

        Args:
            input_path: Path to input audio
            output_path: Path to save degraded audio
            jitter_ms: Maximum jitter in milliseconds
            buffer_ms: Jitter buffer size in milliseconds

        Returns:
            True if successful

        Note:
            This is a simplified simulation. Real jitter involves
            variable packet arrival times and buffering.
        """
        try:
            # Load audio
            audio, sr = sf.read(input_path)

            # Calculate jitter in samples
            jitter_samples = int((jitter_ms / 1000.0) * sr)

            # Create jittered audio by adding small random delays
            degraded_audio = audio.copy()

            # Apply random time shifts in small chunks
            chunk_size = int(0.020 * sr)  # 20ms chunks
            num_chunks = len(audio) // chunk_size

            output_audio = []

            for i in range(num_chunks):
                start_idx = i * chunk_size
                end_idx = min((i + 1) * chunk_size, len(audio))
                chunk = audio[start_idx:end_idx]

                # Random delay (positive or negative)
                delay_samples = np.random.randint(-jitter_samples // 2, jitter_samples // 2)

                # Apply delay (simplified)
                if delay_samples > 0:
                    # Add silence at beginning
                    delayed_chunk = np.concatenate([np.zeros(delay_samples), chunk])
                elif delay_samples < 0:
                    # Remove samples from beginning
                    delayed_chunk = chunk[-delay_samples:]
                else:
                    delayed_chunk = chunk

                output_audio.append(delayed_chunk)

            # Concatenate chunks
            degraded_audio = np.concatenate(output_audio)

            # Trim or pad to original length
            if len(degraded_audio) > len(audio):
                degraded_audio = degraded_audio[: len(audio)]
            elif len(degraded_audio) < len(audio):
                degraded_audio = np.pad(
                    degraded_audio, (0, len(audio) - len(degraded_audio)), mode="constant"
                )

            # Save
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(output_path, degraded_audio, sr)

            logger.info(
                "jitter_applied",
                input=str(input_path),
                output=str(output_path),
                jitter_ms=jitter_ms,
                buffer_ms=buffer_ms,
            )

            return True

        except Exception as e:
            logger.error("jitter_failed", error=str(e), input=str(input_path))
            return False
