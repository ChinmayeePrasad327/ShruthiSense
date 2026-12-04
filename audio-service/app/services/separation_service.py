
import subprocess
import uuid

from pathlib import Path
from time import perf_counter

import imageio_ffmpeg
import soundfile as sf


AUDIO_SERVICE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = AUDIO_SERVICE_ROOT.parent

SEPARATION_PYTHON = (
    AUDIO_SERVICE_ROOT
    / ".venv-separation"
    / "Scripts"
    / "python.exe"
)

OUTPUT_ROOT = PROJECT_ROOT / "storage" / "separations"


class SeparationService:

    def __init__(
        self,
        model_name="htdemucs",
        device="cpu",
        timeout=1800
    ):

        self.model_name = model_name
        self.device = device
        self.timeout = timeout

        self.ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

        if not SEPARATION_PYTHON.exists():
            raise FileNotFoundError(
                "Separation environment not found."
            )

    def prepare_audio(self, input_path, output_path):

        command = [
            self.ffmpeg,
            "-v", "error",
            "-y",
            "-i", str(input_path),
            "-map", "0:a:0",
            "-vn",
            "-ac", "2",
            "-ar", "44100",
            "-c:a", "pcm_f32le",
            str(output_path)
        ]

        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=self.timeout
        )

    def separate(self, file_path):

        source = Path(file_path).resolve()

        if not source.is_file():
            raise FileNotFoundError(
                f"Audio file not found: {source}"
            )

        total_start = perf_counter()

        job_id = uuid.uuid4().hex
        job_dir = OUTPUT_ROOT / job_id

        job_dir.mkdir(
            parents=True,
            exist_ok=False
        )

        prepared_audio = job_dir / "input.wav"

        # Stage 1: Prepare audio

        print("Preparing audio...")

        start = perf_counter()

        self.prepare_audio(
            source,
            prepared_audio
        )

        preparation_time = perf_counter() - start

        # Stage 2: Execute Demucs

        print("Running HTDemucs source separation...")
        print("Device:", self.device)

        command = [
            str(SEPARATION_PYTHON),
            "-m", "demucs",
            "-n", self.model_name,
            "--device", self.device,
            "--two-stems", "vocals",
            "--float32",
            "--clip-mode", "rescale",
            "--shifts", "0",
            "-o", str(job_dir),
            str(prepared_audio)
        ]

        start = perf_counter()

        process = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=self.timeout
        )

        separation_time = perf_counter() - start

        # Preserve execution logs

        (job_dir / "demucs.log").write_text(
            process.stdout + "\n" + process.stderr,
            encoding="utf-8"
        )

        if process.returncode != 0:
            raise RuntimeError(
                "Demucs separation failed:\n"
                + process.stderr[-3000:]
            )

        # Stage 3: Validate stems

        print("Validating generated stems...")

        stem_dir = (
            job_dir
            / self.model_name
            / prepared_audio.stem
        )

        vocals_path = stem_dir / "vocals.wav"
        accompaniment_path = stem_dir / "no_vocals.wav"

        stems = {}

        for name, path in [
            ("vocals", vocals_path),
            ("accompaniment", accompaniment_path)
        ]:

            if not path.is_file():
                raise RuntimeError(
                    f"Missing output stem: {path}"
                )

            info = sf.info(str(path))

            if info.frames <= 0:
                raise RuntimeError(
                    f"Empty output stem: {path}"
                )

            stems[name] = {
                "path": str(path),
                "sample_rate": info.samplerate,
                "channels": info.channels,
                "duration": info.duration,
                "frames": info.frames,
                "size_mb": (
                    path.stat().st_size / (1024 ** 2)
                )
            }

        return {
            "status": "success",
            "job_id": job_id,
            "model": self.model_name,
            "device": self.device,
            "original_path": str(source),
            "prepared_audio": str(prepared_audio),
            "output_directory": str(job_dir),
            "stems": stems,
            "timings": {
                "preparation_seconds": round(
                    preparation_time, 4
                ),
                "separation_seconds": round(
                    separation_time, 4
                ),
                "total_seconds": round(
                    perf_counter() - total_start, 4
                )
            }
        }
