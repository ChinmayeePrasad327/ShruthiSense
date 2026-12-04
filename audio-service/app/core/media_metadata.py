
import json
import math
import shutil
import subprocess

from pathlib import Path


def optional_float(value):

    try:

        number = float(value)

        if math.isfinite(number) and number > 0:
            return number

    except (TypeError, ValueError):
        pass

    return None


def optional_int(value):

    try:

        number = int(value)

        if number > 0:
            return number

    except (TypeError, ValueError):
        pass

    return None


def extract_media_metadata(
    file_path: str,
    timeout: int = 30
):

    path = Path(file_path).resolve()

    if not path.is_file():

        raise FileNotFoundError(
            "Media file not found."
        )

    ffprobe_path = shutil.which("ffprobe")

    if ffprobe_path is None:

        raise RuntimeError(
            "FFprobe is not installed or "
            "available in PATH."
        )

    command = [
        ffprobe_path,

        "-v", "error",

        "-select_streams", "a:0",

        "-show_streams",

        "-show_format",

        "-of", "json",

        str(path)
    ]

    try:

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False
        )

    except subprocess.TimeoutExpired as exc:

        raise ValueError(
            "Media metadata extraction timed out."
        ) from exc

    if result.returncode != 0:

        raise ValueError(
            "Unable to inspect media file."
        )

    try:

        metadata = json.loads(
            result.stdout
        )

    except json.JSONDecodeError as exc:

        raise RuntimeError(
            "Invalid metadata response from FFprobe."
        ) from exc

    streams = metadata.get(
        "streams",
        []
    )

    if not streams:

        raise ValueError(
            "No audio stream found."
        )

    audio_stream = streams[0]

    format_info = metadata.get(
        "format",
        {}
    )

    stream_duration = optional_float(
        audio_stream.get("duration")
    )

    container_duration = optional_float(
        format_info.get("duration")
    )

    duration = (
        stream_duration
        if stream_duration is not None
        else container_duration
    )

    sample_rate = optional_int(
        audio_stream.get("sample_rate")
    )

    channels = optional_int(
        audio_stream.get("channels")
    )

    if sample_rate is None or channels is None:

        raise ValueError(
            "Invalid audio stream properties."
        )

    return {
        "sample_rate": sample_rate,

        "channels": channels,

        "channel_layout": audio_stream.get(
            "channel_layout"
        ),

        "codec": audio_stream.get(
            "codec_name"
        ),

        "codec_description": audio_stream.get(
            "codec_long_name"
        ),

        "sample_format": audio_stream.get(
            "sample_fmt"
        ),

        "duration": duration,

        "stream_duration": stream_duration,

        "container_duration": container_duration,

        "audio_bitrate": optional_int(
            audio_stream.get("bit_rate")
        ),

        "container_bitrate": optional_int(
            format_info.get("bit_rate")
        ),

        "format": format_info.get(
            "format_name"
        ),

        "format_description": format_info.get(
            "format_long_name"
        ),

        "size_bytes": path.stat().st_size
    }
