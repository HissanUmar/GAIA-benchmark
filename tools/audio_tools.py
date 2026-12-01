import os
from faster_whisper import WhisperModel

# Lazy-loaded model — first call downloads ~145MB, subsequent calls reuse it
_model = None

def _get_model():
    global _model
    if _model is None:
        _model = WhisperModel("base", device="cpu", compute_type="int8")
    return _model


def transcribe_audio(audio_path: str) -> str:
    """Transcribe speech from an audio file to text.

    Args:
        audio_path: Path to the audio file (mp3, wav, m4a, ogg, flac, etc.).
    """
    if not os.path.exists(audio_path):
        return f"File not found: {audio_path}"

    try:
        model = _get_model()
        segments, info = model.transcribe(audio_path, beam_size=1, language="en")
        text = " ".join(seg.text.strip() for seg in segments)
        if not text:
            return "Transcription returned empty text (no speech detected)."
        return text
    except Exception as e:
        return f"Transcription failed: {type(e).__name__}: {e}"