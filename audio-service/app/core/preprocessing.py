import numpy as np
import librosa


def preprocess_audio(waveform: np.ndarray, sample_rate: int, top_db: float = 30):
    # Validate input
    if waveform.ndim != 1:
        raise ValueError("Excpected a mono audio signal")
    if waveform.size == 0:
        raise ValueError("Empty audio waveform")
    if not np.all(np.isfinite(waveform)):
        raise ValueError("Invalid audio samples")
    if sample_rate <= 0:
        raise ValueError("Invalid sample rate")
    original_duration = len(waveform) / sample_rate

    # Remove DC offset
    waveform = waveform - np.mean(waveform)
    if np.max(np.abs(waveform))<1e-8:
        raise ValueError("Audio contains no usable signal")
    
    #Trim leading and trailing silence
    waveform, indices = librosa.effects.trim(waveform, top_db = top_db)
    if waveform.size == 0:
        raise ValueError("No audio remaining after trimming")

    # Normalize amplitude
    waveform = librosa.util.normalize(waveform)
    processed_duration = len(waveform)/sample_rate
    return {
        "waveform": waveform,
        "sample_rate": sample_rate,
        "original_duration": original_duration,
        "processed_duration": processed_duration,
        "removed_duration": (original_duration - processed_duration),
        "start_sample": int(indices[0]),
        "end_sample": int(indices[1]),
        "start_time": indices[0]/sample_rate,
        "end_time": indices[1]/sample_rate
    }