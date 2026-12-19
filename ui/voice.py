"""Voice input/output helpers for the personal assistant (modern 2026 stack).

STT backends (auto priority):
  1. `mlx-whisper` (Apple Silicon macOS, requires `sounddevice` + `ffmpeg`)
  2. `faster-whisper` (cross-platform, bundled PyAV/FFmpeg + built-in Silero VAD)
  3. `speechrecognition` (legacy fallback)

TTS backends (auto priority):
  1. `kokoro-onnx` (local neural TTS, high quality)
  2. `piper-tts` (local neural TTS, embeds espeak-ng)
  3. `pyttsx3` (cross-platform system voices)
  4. `say` (built-in macOS command, zero dependencies)

All voice dependencies are optional; the assistant runs cleanly without them.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import tempfile
import wave
from typing import Optional


class VoiceError(RuntimeError):
    """Raised when voice capabilities are unavailable or fail."""


# --------------------------------------------------------------------- #
# Engine discovery
# --------------------------------------------------------------------- #
def list_tts_engines() -> list[str]:
    engines: list[str] = []
    try:
        import kokoro_onnx  # noqa: F401  # type: ignore[import-not-found]

        engines.append("kokoro")
    except ImportError:
        pass
    try:
        import piper  # noqa: F401  # type: ignore[import-not-found]

        engines.append("piper")
    except ImportError:
        pass
    try:
        import pyttsx3  # noqa: F401

        engines.append("pyttsx3")
    except ImportError:
        pass
    if platform.system() == "Darwin" and shutil.which("say"):
        engines.append("say")
    return engines


def list_stt_engines() -> list[str]:
    engines: list[str] = []
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        try:
            import mlx_whisper  # noqa: F401  # type: ignore[import-not-found]
            import sounddevice  # noqa: F401  # type: ignore[import-not-found]

            engines.append("mlx-whisper")
        except ImportError:
            pass
    try:
        import faster_whisper  # noqa: F401  # type: ignore[import-not-found]
        import sounddevice  # noqa: F401  # type: ignore[import-not-found]

        engines.append("faster-whisper")
    except ImportError:
        pass
    try:
        import speech_recognition  # noqa: F401

        engines.append("speechrecognition")
    except ImportError:
        pass
    return engines


# --------------------------------------------------------------------- #
# Text-to-speech
# --------------------------------------------------------------------- #
def speak(text: str, engine: Optional[str] = None) -> bool:
    """Speak the given text aloud. Returns True if it was spoken aloud."""
    if not text or not text.strip():
        return False

    engine = engine or "auto"
    if engine == "auto":
        engines = list_tts_engines()
        if not engines:
            print(f"[voice] TTS unavailable. Reply: {text}")
            return False
        engine = engines[0]

    if engine == "kokoro":
        try:
            import sounddevice as sd  # type: ignore[import-not-found]
            from kokoro_onnx import Kokoro  # type: ignore[import-not-found]

            kokoro = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
            samples, sample_rate = kokoro.create(text, voice="af_sarah", speed=1.0)
            sd.play(samples, sample_rate)
            sd.wait()
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"[voice] kokoro failed: {exc}")
            return False

    if engine == "piper":
        if not shutil.which("piper"):
            print("[voice] 'piper' CLI not found on PATH.")
            return False
        try:
            subprocess.run(
                ["piper", "--output_raw"],
                input=text.encode("utf-8"),
                check=False,
                timeout=120,
            )
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"[voice] piper failed: {exc}")
            return False

    if engine == "pyttsx3":
        try:
            import pyttsx3

            tts = pyttsx3.init()
            tts.say(text)
            tts.runAndWait()
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"[voice] pyttsx3 failed: {exc}")
            return False

    if engine == "say":
        if platform.system() != "Darwin" or not shutil.which("say"):
            print("[voice] 'say' command is only available on macOS.")
            return False
        try:
            subprocess.run(["say", text], check=False, timeout=120)
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"[voice] 'say' failed: {exc}")
            return False

    raise VoiceError(f"Unknown TTS engine: {engine}")


# --------------------------------------------------------------------- #
# Speech-to-text
# --------------------------------------------------------------------- #
def stt_available() -> bool:
    return bool(list_stt_engines())


def _record_wav_sounddevice(duration: float = 5.0, sample_rate: int = 16000) -> str:
    """Record mono 16 kHz PCM audio via sounddevice into a temporary WAV file."""
    try:
        import numpy as np  # type: ignore[import-not-found]
        import sounddevice as sd  # type: ignore[import-not-found]
    except ImportError as exc:
        raise VoiceError(
            "sounddevice and numpy are required for local Whisper STT. "
            "Install with: pip install sounddevice numpy"
        ) from exc

    print(f"[voice] Recording for up to {duration:.0f}s... (speak now)")
    frames = int(duration * sample_rate)
    audio = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="int16")
    sd.wait()

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    with wave.open(tmp.name, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(np.asarray(audio, dtype=np.int16).tobytes())
    return tmp.name


def listen(
    timeout: float = 5.0,
    phrase_time_limit: float = 15.0,
    engine: Optional[str] = None,
) -> str:
    """Listen to the microphone and return the recognized text."""
    selected = engine or "auto"
    if selected == "auto":
        engines = list_stt_engines()
        if not engines:
            raise VoiceError(
                "No STT engine is installed. Install faster-whisper + sounddevice "
                "(or SpeechRecognition + pyaudio)."
            )
        selected = engines[0]

    if selected == "mlx-whisper":
        try:
            import mlx_whisper  # type: ignore[import-not-found]
        except ImportError as exc:
            raise VoiceError("mlx-whisper is not installed.") from exc
        wav_path = _record_wav_sounddevice(duration=min(timeout, phrase_time_limit))
        res = mlx_whisper.transcribe(wav_path)
        return str(res.get("text", "")).strip()

    if selected == "faster-whisper":
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]
        except ImportError as exc:
            raise VoiceError("faster-whisper is not installed.") from exc
        wav_path = _record_wav_sounddevice(duration=min(timeout, phrase_time_limit))
        model = WhisperModel("small", device="cpu", compute_type="int8")
        segments, _ = model.transcribe(wav_path, vad_filter=True)
        return " ".join(seg.text.strip() for seg in segments).strip()

    if selected == "speechrecognition":
        try:
            import speech_recognition as sr
        except ImportError as exc:
            raise VoiceError(
                "Speech recognition is not installed. "
                "Install it with: pip install SpeechRecognition pyaudio"
            ) from exc

        recognizer = sr.Recognizer()
        try:
            with sr.Microphone() as source:
                print("[voice] Listening... (speak now)")
                recognizer.adjust_for_ambient_noise(source, duration=0.4)
                audio = recognizer.listen(
                    source, timeout=timeout, phrase_time_limit=phrase_time_limit
                )
        except OSError as exc:
            raise VoiceError(f"Microphone unavailable: {exc}") from exc

        try:
            return recognizer.recognize_google(audio)
        except Exception as exc:  # noqa: BLE001
            raise VoiceError(f"Could not understand audio: {exc}") from exc

    raise VoiceError(f"Unknown STT engine: {selected}")
