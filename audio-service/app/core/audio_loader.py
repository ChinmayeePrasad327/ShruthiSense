import numpy as np
import subprocess
import imageio_ffmpeg
from pathlib import Path

def load_audio(file_path: str, target_sr: int = 22050):
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {file_path} ")
    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg_path,
        "-v", "error",
        "-i", str(path),
        "-map", "0:a:0",
        "-vn",
        "-ac", "1",
        "-ar", str(target_sr),
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "pipe:1"
    ]
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )

    if result.returncode != 0:
        raise RuntimeError(
            result.stderr.decode("utf-8", errors="replace")
        )

    waveform = np.frombuffer(
        result.stdout,
        dtype="<f4"
    ).copy()

    if len(waveform) == 0:
        raise ValueError("No audio samples found")

    return {
        "waveform": waveform,
        "sample_rate": target_sr,
        "duration": len(waveform) / target_sr,
        "total_samples": len(waveform)
    }


"""
waveform is a 1D numpy array representing the audio signal
sample_rate is the number of samples per second
duration is the length of the audio in seconds
total_samples is the total number of samples in the waveform.

"""