# src/audio.py
import subprocess
import tempfile
from pathlib import Path

import librosa

ALLOWED_TYPES = {".wav", ".mp3", ".m4a", ".ogg"}
MAX_MB = 25
MAX_SECONDS = 600
TARGET_SR = 16000


def validate_audio(file) -> None:
    # st.audio_input returns a name like "audio.wav"; check it exists
    name = getattr(file, "name", "recording.wav")
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED_TYPES:
        raise ValueError(f"Unsupported format: {ext}")
    if file.size > MAX_MB * 1024 * 1024:
        raise ValueError(f"File is larger than {MAX_MB} MB")


def to_wav(file) -> str:
    """Save the in-memory file to disk, convert to 16 kHz mono WAV, return the path."""
    name = getattr(file, "name", "recording.wav")
    suffix = Path(name).suffix.lower() or ".wav"

    # 1. write the raw upload to a temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as raw:
        raw.write(file.getvalue())
        raw_path = raw.name

    # 2. convert with ffmpeg to a clean wav
    wav_path = tempfile.NamedTemporaryFile(delete=False, suffix=".wav").name
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", raw_path,
             "-ar", str(TARGET_SR), "-ac", "1", wav_path],
            check=True, capture_output=True,
        )
    except subprocess.CalledProcessError:
        Path(wav_path).unlink(missing_ok=True)
        raise ValueError("Could not read this audio file. Try another format.")
    finally:
        Path(raw_path).unlink(missing_ok=True)   # raw copy no longer needed

    # 3. check duration
    duration = librosa.get_duration(path=wav_path)
    if duration < 1:
        Path(wav_path).unlink(missing_ok=True)
        raise ValueError("Audio is too short or empty.")
    if duration > MAX_SECONDS:
        Path(wav_path).unlink(missing_ok=True)
        raise ValueError(f"Audio is longer than {MAX_SECONDS // 60} minutes.")

    return wav_path


def cleanup(path: str) -> None:
    Path(path).unlink(missing_ok=True)

