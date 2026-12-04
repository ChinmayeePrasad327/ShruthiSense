
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf
import imageio_ffmpeg

from app.core.audio_transform import validate_audio


class AudioExportService:

    SUPPORTED_FORMATS = {
        "wav",
        "wav_float",
        "mp3",
        "flac"
    }

    def __init__(self):

        self.ffmpeg = (
            imageio_ffmpeg.get_ffmpeg_exe()
        )

    def export(
        self,
        waveform,
        sample_rate,
        output_path,
        audio_format="wav"
    ):

        audio = validate_audio(
            waveform,
            sample_rate
        )

        audio_format = audio_format.lower()

        if audio_format not in self.SUPPORTED_FORMATS:
            raise ValueError(
                "Unsupported export format."
            )

        output_path = Path(output_path)

        extension = (
            ".wav"
            if audio_format == "wav_float"
            else f".{audio_format}"
        )

        output_path = output_path.with_suffix(
            extension
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        peak = float(
            np.max(np.abs(audio))
        )

        safety_gain = min(
            1.0,
            0.99 / max(peak, 1e-12)
        )

        audio = (
            audio * safety_gain
        ).astype(np.float32)

        if audio_format == "wav":

            sf.write(
                output_path,
                audio,
                sample_rate,
                subtype="PCM_16"
            )

        elif audio_format == "wav_float":

            sf.write(
                output_path,
                audio,
                sample_rate,
                subtype="FLOAT"
            )

        elif audio_format == "flac":

            sf.write(
                output_path,
                audio,
                sample_rate,
                subtype="PCM_24"
            )

        elif audio_format == "mp3":

            self._export_mp3(
                audio,
                sample_rate,
                output_path
            )

        if not output_path.is_file():
            raise RuntimeError(
                "Export file was not generated."
            )

        file_size = (
            output_path.stat().st_size
        )

        if file_size == 0:
            raise RuntimeError(
                "Generated file is empty."
            )

        return {
            "path": str(output_path.resolve()),

            "format": audio_format,

            "sample_rate": sample_rate,

            "duration": len(audio) / sample_rate,

            "channels": (
                1 if audio.ndim == 1
                else audio.shape[1]
            ),

            "size_bytes": file_size,

            "size_mb": (
                file_size / (1024 ** 2)
            ),

            "applied_gain": safety_gain,

            "output_peak": float(
                np.max(np.abs(audio))
            )
        }

    def _export_mp3(
        self,
        audio,
        sample_rate,
        output_path
    ):

        with tempfile.TemporaryDirectory() as temp_dir:

            temporary_wav = (
                Path(temp_dir) / "input.wav"
            )

            sf.write(
                temporary_wav,
                audio,
                sample_rate,
                subtype="FLOAT"
            )

            command = [
                self.ffmpeg,
                "-y",
                "-v", "error",
                "-i", str(temporary_wav),
                "-codec:a", "libmp3lame",
                "-b:a", "192k",
                str(output_path)
            ]

            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=120
            )

            if result.returncode != 0:

                raise RuntimeError(
                    "MP3 export failed: "
                    + result.stderr
                )
