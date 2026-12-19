"""Always-on voice pipeline: VAD -> wake word -> STT -> respond -> TTS, with a
hot window (follow-ups without the wake word) and barge-in.

Design
- Every engine sits behind a small interface (`VAD`, `WakeWord`, `STT`, `TTS`).
  Real engines are optional imports that raise a clear ImportError when their
  package is missing; `Fake*` engines drive all the tests.
- `VoicePipeline.feed(frame, now)` is a pure, frame-driven state machine. `now` is
  passed in, so the hot window and barge-in timing are tested with a fake clock.
- Local STT/TTS hosts must be loopback unless the caller explicitly allows remote
  (`require_loopback`). Audio never leaves the machine by default.
- Off by default (`voice.pipeline.enabled: false`). No microphone is opened here:
  capture is the caller's job (see "needs human" in the docs).
"""

from __future__ import annotations

import ipaddress
import re
import struct
import subprocess
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterable, Protocol
from urllib.parse import urlparse

# ----------------------------------------------------------------------------
# Loopback enforcement
# ----------------------------------------------------------------------------
_LOOPBACK_NAMES = {"localhost"}


class EngineHostError(ValueError):
    """A local engine was pointed at a non-loopback host without permission."""


def is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return False
    if host in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def require_loopback(url: str, *, allow_remote: bool = False) -> None:
    if url and not allow_remote and not is_loopback_url(url):
        raise EngineHostError(f"engine host {urlparse(url).hostname!r} is not loopback")


# ----------------------------------------------------------------------------
# Engine interfaces
# ----------------------------------------------------------------------------
class VAD(Protocol):
    def is_speech(self, frame: bytes) -> bool: ...


class WakeWord(Protocol):
    def detect(self, frame: bytes) -> bool: ...


class STT(Protocol):
    def transcribe(self, audio: bytes) -> str: ...


class TTS(Protocol):
    def speak(self, sentence: str) -> None: ...

    def stop(self) -> None: ...


class EnergyVAD:
    """Pure-python VAD over 16-bit little-endian mono PCM frames."""

    def __init__(self, threshold_rms: float = 500.0) -> None:
        self.threshold = threshold_rms

    def is_speech(self, frame: bytes) -> bool:
        n = len(frame) // 2
        if n == 0:
            return False
        samples = struct.unpack(f"<{n}h", frame[: n * 2])
        rms = (sum(s * s for s in samples) / n) ** 0.5
        return rms >= self.threshold


class FakeVAD:
    """Frames are labels: b'S' = speech, anything else = silence."""

    def is_speech(self, frame: bytes) -> bool:
        return frame == b"S"


class FakeWakeWord:
    def __init__(self, trigger: bytes = b"W") -> None:
        self.trigger = trigger

    def detect(self, frame: bytes) -> bool:
        return frame == self.trigger


class FakeSTT:
    def __init__(self, transcripts: Iterable[str] = ()) -> None:
        self._queue = list(transcripts)
        self.calls: list[bytes] = []

    def transcribe(self, audio: bytes) -> str:
        self.calls.append(audio)
        return self._queue.pop(0) if self._queue else ""


class FakeTTS:
    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.stops = 0

    def speak(self, sentence: str) -> None:
        self.spoken.append(sentence)

    def stop(self) -> None:
        self.stops += 1


class OpenWakeWordEngine:
    """Optional openWakeWord detector. Untested here: needs the package and a model file."""

    def __init__(self, model_path: str, threshold: float = 0.5) -> None:
        try:
            from openwakeword.model import Model  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("Install 'openwakeword' to use the openWakeWord engine") from exc
        self._model = Model(wakeword_models=[model_path])
        self.threshold = threshold

    def detect(self, frame: bytes) -> bool:  # pragma: no cover - needs real audio + model
        import numpy as np  # type: ignore[import-not-found]

        audio = np.frombuffer(frame, dtype=np.int16)
        scores = self._model.predict(audio)
        return any(v >= self.threshold for v in scores.values())


class SayTTS:
    """macOS `say` (local, no network). Untested in CI: needs a speaker."""

    def __init__(self, voice: str | None = None) -> None:
        self.voice = voice
        self._proc: subprocess.Popen | None = None

    def speak(self, sentence: str) -> None:  # pragma: no cover - needs audio output
        argv = ["say"] + (["-v", self.voice] if self.voice else []) + [sentence]
        self._proc = subprocess.Popen(argv)
        self._proc.wait()

    def stop(self) -> None:  # pragma: no cover
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()


# ----------------------------------------------------------------------------
# Pure helpers
# ----------------------------------------------------------------------------
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    """Sentence chunks for streamed TTS, so speech can start before the reply is complete."""
    return [s.strip() for s in _SENTENCE_SPLIT.split(text.strip()) if s.strip()]


class HotWindow:
    """After a reply, follow-ups need no wake word for `seconds`."""

    def __init__(self, seconds: float = 8.0) -> None:
        self.seconds = seconds
        self._until: float | None = None

    def open(self, now: float) -> None:
        self._until = now + self.seconds

    def is_open(self, now: float) -> bool:
        return self._until is not None and now < self._until


class State(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    SPEAKING = "speaking"


@dataclass
class PipelineEvent:
    kind: str  # wake | hot_window | utterance | reply | speak | barge_in | done
    text: str = ""
    at: float = 0.0


@dataclass
class VoicePipeline:
    vad: VAD
    wake: WakeWord
    stt: STT
    tts: TTS
    respond: Callable[[str], str]
    hot_window: HotWindow = field(default_factory=HotWindow)
    end_silence_frames: int = 5
    barge_in_frames: int = 3
    max_utterance_frames: int = 200
    frames_per_sentence: int = 50  # ~1 s of playback at 20 ms frames; a sentence takes time to say
    latency: Any | None = None  # LatencyRecorder-compatible: .record(name, seconds)

    def __post_init__(self) -> None:
        self.state = State.IDLE
        self._utt: list[bytes] = []
        self._silence = 0
        self._queue: list[str] = []
        self._barge = 0
        self._turn_start: float | None = None
        self._first_audio_pending = False
        self._sentence_left = 0
        self.events: list[PipelineEvent] = []

    # -- transitions -------------------------------------------------------
    def _start_listening(self, now: float, kind: str, first_frame: bytes | None) -> None:
        self.state = State.LISTENING
        self._utt = [first_frame] if first_frame is not None else []
        self._silence = 0
        self._turn_start = now
        self._emit(kind, now=now)

    def _finish_utterance(self, now: float) -> None:
        audio = b"".join(self._utt)
        self._utt = []
        text = self.stt.transcribe(audio).strip()
        self._emit("utterance", text, now)
        if not text:
            self.state = State.IDLE
            return
        reply = self.respond(text)
        self._emit("reply", reply, now)
        self._queue = split_sentences(reply)
        self._first_audio_pending = True
        self._sentence_left = 0
        self.state = State.SPEAKING
        if not self._queue:
            self._end_reply(now)

    def _end_reply(self, now: float) -> None:
        self.state = State.IDLE
        self.hot_window.open(now)
        self._emit("done", now=now)

    def _emit(self, kind: str, text: str = "", now: float = 0.0) -> None:
        self.events.append(PipelineEvent(kind=kind, text=text, at=now))

    # -- main entry --------------------------------------------------------
    def feed(self, frame: bytes, now: float) -> list[PipelineEvent]:
        """Advance the machine by one audio frame at time `now` (seconds)."""
        start = len(self.events)
        speech = self.vad.is_speech(frame)

        if self.state is State.IDLE:
            if self.wake.detect(frame):
                self._start_listening(now, "wake", None)
            elif speech and self.hot_window.is_open(now):
                self._start_listening(now, "hot_window", frame)

        elif self.state is State.LISTENING:
            self._utt.append(frame)
            self._silence = 0 if speech else self._silence + 1
            if self._silence >= self.end_silence_frames or len(self._utt) >= self.max_utterance_frames:
                self._finish_utterance(now)

        elif self.state is State.SPEAKING:
            self._barge = self._barge + 1 if speech else 0
            if self._barge >= self.barge_in_frames:
                # The user talks over the reply: stop playback and listen to them.
                self.tts.stop()
                self._queue.clear()
                self._barge = 0
                self._emit("barge_in", now=now)
                self._start_listening(now, "utterance_start", frame)
            else:
                # Playback: each sentence occupies frames_per_sentence frames. Barge-in is
                # checked on every frame, so it can interrupt mid-sentence.
                if self._sentence_left == 0:
                    if not self._queue:
                        self._end_reply(now)
                        return self.events[start:]
                    sentence = self._queue.pop(0)
                    self.tts.speak(sentence)
                    self._emit("speak", sentence, now)
                    self._sentence_left = self.frames_per_sentence
                    if self._first_audio_pending:
                        self._first_audio_pending = False
                        if self.latency is not None and self._turn_start is not None:
                            self.latency.record("turn_to_first_audio", now - self._turn_start)
                self._sentence_left -= 1

        return self.events[start:]


# ----------------------------------------------------------------------------
# Factory (engine names from config; no real hardware touched here)
# ----------------------------------------------------------------------------
def build_stt(name: str, *, url: str = "", allow_remote: bool = False) -> STT:
    require_loopback(url, allow_remote=allow_remote)
    if name == "fake":
        return FakeSTT()
    raise ValueError(f"unknown or unavailable STT engine: {name}")


def build_tts(name: str, *, url: str = "", allow_remote: bool = False) -> TTS:
    require_loopback(url, allow_remote=allow_remote)
    if name == "fake":
        return FakeTTS()
    if name == "say":
        return SayTTS()
    raise ValueError(f"unknown TTS engine: {name}")
