"""
Speech to text for Athena's chat, on this computer.

The page records the microphone itself and sends plain 16 kHz mono
audio (16-bit samples) to /transcribe; this turns it into text with
faster-whisper. Nothing leaves the laptop: the browser's own speech
recognition was not used because Chrome sends the audio to Google.

Whisper runs on the CPU (int8) so the GPU stays free for the model
answering; a few seconds of speech takes one to three seconds. The
model is loaded on the first use, not at start, and kept afterwards.

Python 3.15 note: faster-whisper's optional voice-activity filter needs
onnxruntime, which has no 3.15 build yet. Athena never uses that filter
(the user decides when to stop recording), so faster-whisper is
installed without it - see requirements-voice.txt.
"""

import importlib
import threading

import numpy as np

from config import WHISPER_DEVICE, WHISPER_MODEL

SAMPLE_RATE = 16000
# Longer than anyone speaks one question; a cap on what is accepted.
MAX_SECONDS = 120

_model = None
_lock = threading.Lock()


def available() -> bool:
    try:
        importlib.import_module("faster_whisper")
        return True
    except Exception:
        return False


def _load():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        print(f"[VOICE] loading Whisper {WHISPER_MODEL} on {WHISPER_DEVICE}")
        _model = WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE,
                              compute_type="int8" if WHISPER_DEVICE == "cpu" else "float16")
    return _model


def pcm16_to_float(raw: bytes) -> np.ndarray:
    """16-bit little-endian samples to floats between -1 and 1."""

    if len(raw) % 2:
        raw = raw[:-1]
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def transcribe(audio: np.ndarray) -> dict:
    """{"text", "language", "seconds"} for 16 kHz mono float audio."""

    seconds = len(audio) / SAMPLE_RATE
    if seconds < 0.3:
        return {"text": "", "language": None, "seconds": seconds}
    if seconds > MAX_SECONDS:
        raise ValueError(f"Recordings can be at most {MAX_SECONDS} seconds.")

    with _lock:
        segments, info = _load().transcribe(audio, beam_size=1, vad_filter=False,
                                            condition_on_previous_text=False)
        text = " ".join(segment.text.strip() for segment in segments).strip()

    return {"text": text, "language": info.language, "seconds": round(seconds, 1)}
