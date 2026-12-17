"""Speech-to-text (faster-whisper) and text-to-speech (Piper, or Windows voice as fallback)."""
import os
import re
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

WHISPER_SIZE = os.getenv("WHISPER_MODEL", "small")      # use "base" if it is too slow
WHISPER_LANG = os.getenv("WHISPER_LANG", "en")
PIPER_MODEL = os.getenv("PIPER_MODEL", "")               # path to a .onnx voice; optional
OUT_DIR = Path(tempfile.gettempdir()) / "voice_sales_agent"
OUT_DIR.mkdir(exist_ok=True)

_whisper = None


def transcribe(audio_path: str) -> str:
    """Speech file -> text. The model downloads once on first use."""
    global _whisper
    if _whisper is None:
        from faster_whisper import WhisperModel
        _whisper = WhisperModel(WHISPER_SIZE, device="cpu", compute_type="int8")
    segments, _ = _whisper.transcribe(audio_path, language=WHISPER_LANG, beam_size=1, vad_filter=True)
    return " ".join(s.text.strip() for s in segments).strip()


def spoken_part(reply: str) -> str:
    """Speak only what comes before the email body, if any."""
    head = reply.split("EMAIL:")[0].strip()
    return head or "Here is the draft on screen."


def clean_for_speech(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[*#_`>|~]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:700]


_SAPI_SCRIPT = """
import sys, pyttsx3
e = pyttsx3.init()
e.setProperty('rate', 175)
e.save_to_file(sys.argv[1], sys.argv[2])
e.runAndWait()
"""


def _piper(text: str, out: Path) -> bool:
    if not PIPER_MODEL or not Path(PIPER_MODEL).exists():
        return False
    try:
        subprocess.run([sys.executable, "-m", "piper", "--model", PIPER_MODEL, "--output_file", str(out)],
                       input=text.encode("utf-8"), check=True, capture_output=True, timeout=60)
        return out.exists() and out.stat().st_size > 0
    except Exception as e:  # noqa: BLE001
        print("Piper failed, falling back to Windows voice:", e)
        return False


def _windows_voice(text: str, out: Path) -> bool:
    # Run in a subprocess: the Windows speech engine misbehaves inside Gradio's worker threads.
    try:
        subprocess.run([sys.executable, "-c", _SAPI_SCRIPT, text, str(out)], check=True, timeout=60)
        return out.exists() and out.stat().st_size > 0
    except Exception as e:  # noqa: BLE001
        print("Text-to-speech failed:", e)
        return False


def speak(text: str) -> str | None:
    """Text -> path of a .wav file (or None if speech failed; the app still shows text)."""
    text = clean_for_speech(text)
    if not text:
        return None
    out = OUT_DIR / f"reply_{uuid.uuid4().hex[:8]}.wav"
    if _piper(text, out) or _windows_voice(text, out):
        return str(out)
    return None
