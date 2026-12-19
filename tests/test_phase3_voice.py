"""Phase 3: voice pipeline state machine, hot window, barge-in, loopback rule. Fake clock, fake engines only."""

from __future__ import annotations

import pytest

from assistant.clocks import LatencyRecorder
from assistant.voice_pipeline import (
    EnergyVAD,
    EngineHostError,
    FakeSTT,
    FakeTTS,
    FakeVAD,
    FakeWakeWord,
    HotWindow,
    OpenWakeWordEngine,
    VoicePipeline,
    build_stt,
    build_tts,
    is_loopback_url,
    require_loopback,
    split_sentences,
)
from config.settings import _dict_to_settings

WAKE, SPEECH, SILENCE = b"W", b"S", b"."


def _pipe(replies=None, transcripts=(), fps=3, **kw):
    replies = list(replies or [])
    seen = []

    def respond(text):
        seen.append(text)
        return replies.pop(0) if replies else "ok."

    tts = FakeTTS()
    pipe = VoicePipeline(
        vad=FakeVAD(), wake=FakeWakeWord(), stt=FakeSTT(transcripts), tts=tts,
        respond=respond, hot_window=HotWindow(8.0), end_silence_frames=2, barge_in_frames=3,
        frames_per_sentence=fps, **kw,
    )
    return pipe, tts, seen


def _drain(pipe, t0, n=12):
    out, t = _say(pipe, [SILENCE] * n, t0)
    return out, t


def _say(pipe, frames, t0):
    t = t0
    out = []
    for f in frames:
        out += pipe.feed(f, t)
        t += 0.02
    return out, t


# ---------------- basic flow ----------------
def test_idle_ignores_speech_without_wake_word_or_hot_window():
    pipe, _, seen = _pipe()
    _say(pipe, [SPEECH, SPEECH, SILENCE, SILENCE], 0.0)
    assert pipe.state.value == "idle" and seen == []


def test_wake_word_then_utterance_then_reply_then_done():
    pipe, tts, seen = _pipe(replies=["It is noon. Enjoy the day!"], transcripts=["what time is it"])
    events, t = _say(pipe, [WAKE, SPEECH, SPEECH, SILENCE, SILENCE], 0.0)
    more, _ = _drain(pipe, t)
    events = events + more
    kinds = [e.kind for e in events]
    assert kinds[0] == "wake" and "utterance" in kinds and "reply" in kinds
    assert seen == ["what time is it"]
    assert tts.spoken == ["It is noon.", "Enjoy the day!"]  # streamed sentence by sentence
    assert kinds[-1] == "done"
    assert pipe.state.value == "idle"


def test_empty_transcript_returns_to_idle_without_reply():
    pipe, tts, seen = _pipe(transcripts=[""])
    _say(pipe, [WAKE, SPEECH, SILENCE, SILENCE], 0.0)
    assert seen == [] and tts.spoken == [] and pipe.state.value == "idle"


# ---------------- hot window (fake clock) ----------------
def test_hot_window_allows_follow_up_without_wake_word_then_expires():
    pipe, _, seen = _pipe(replies=["Sure."], transcripts=["first question", "follow up"])
    events, t = _say(pipe, [WAKE, SPEECH, SILENCE, SILENCE], 0.0)
    events += _drain(pipe, t)[0]
    done = [e for e in events if e.kind == "done"][0]
    assert pipe.hot_window.is_open(done.at + 7.0) and not pipe.hot_window.is_open(done.at + 8.0)
    # Inside the window: speech alone starts a turn, no wake word
    _say(pipe, [SPEECH, SILENCE, SILENCE], done.at + 1.0)
    assert seen == ["first question", "follow up"]
    # Long after the window: speech alone is ignored
    _say(pipe, [SPEECH, SPEECH, SILENCE], done.at + 60.0)
    assert seen == ["first question", "follow up"]


def test_hot_window_boundary_is_exclusive():
    hw = HotWindow(seconds=5)
    hw.open(10.0)
    assert hw.is_open(14.999) and not hw.is_open(15.0)


# ---------------- barge-in ----------------
def test_barge_in_stops_playback_and_listens_to_user():
    pipe, tts, seen = _pipe(replies=["One. Two. Three."], transcripts=["long story", "wait stop"], fps=10)
    _, t = _say(pipe, [WAKE, SPEECH, SILENCE, SILENCE], 0.0)  # reply queued: 3 sentences
    assert pipe.state.value == "speaking"
    events, t = _say(pipe, [SPEECH, SPEECH, SPEECH, SPEECH, SILENCE, SILENCE], t)
    kinds = [e.kind for e in events]
    assert "barge_in" in kinds
    assert tts.stops == 1
    assert tts.spoken == ["One."]  # playback cut mid-reply
    assert seen[-1] == "wait stop"


def test_short_blip_does_not_barge_in():
    pipe, tts, _ = _pipe(replies=["One. Two."], transcripts=["q"], fps=3)
    _, t = _say(pipe, [WAKE, SPEECH, SILENCE, SILENCE], 0.0)
    _say(pipe, [SPEECH, SILENCE, SPEECH, SILENCE, SILENCE, SILENCE, SILENCE, SILENCE, SILENCE, SILENCE], t)
    assert tts.stops == 0 and tts.spoken == ["One.", "Two."]


# ---------------- latency ----------------
def test_turn_to_first_audio_latency_with_fake_clock():
    rec = LatencyRecorder(timer=lambda: 0.0)
    pipe, _, _ = _pipe(replies=["Hi there."], transcripts=["hello"], latency=rec)
    pipe.feed(WAKE, 1.0)                     # turn starts at t=1.0
    pipe.feed(SPEECH, 1.02)
    pipe.feed(SILENCE, 1.04)
    pipe.feed(SILENCE, 1.06)                 # utterance ends, reply queued
    pipe.feed(SILENCE, 1.50)                 # first sentence starts at t=1.5
    assert rec.percentile("turn_to_first_audio", 50) == pytest.approx(0.5)


# ---------------- helpers ----------------
def test_split_sentences_for_streaming():
    assert split_sentences("Hello there. How are you? Fine!") == ["Hello there.", "How are you?", "Fine!"]
    assert split_sentences("   ") == []


def test_energy_vad_on_silence_and_loud_pcm():
    import struct

    quiet = struct.pack("<4h", 0, 0, 1, -1)
    loud = struct.pack("<4h", 8000, -8000, 8000, -8000)
    vad = EnergyVAD(threshold_rms=500)
    assert vad.is_speech(loud) and not vad.is_speech(quiet) and not vad.is_speech(b"")


# ---------------- loopback enforcement ----------------
@pytest.mark.parametrize("url", ["http://localhost:9000", "http://127.0.0.1:8000", "http://127.0.0.2", "http://[::1]:8000"])
def test_loopback_urls_accepted(url):
    assert is_loopback_url(url)
    require_loopback(url)


@pytest.mark.parametrize("url", ["http://192.168.1.20:9000", "https://example.com", "http://10.0.0.5", "http://localhost.evil.com"])
def test_non_loopback_urls_refused_by_default(url):
    assert not is_loopback_url(url)
    with pytest.raises(EngineHostError):
        require_loopback(url)


def test_remote_allowed_only_with_explicit_flag():
    require_loopback("http://192.168.1.20:9000", allow_remote=True)


def test_factory_enforces_loopback_and_rejects_unknown_engines():
    with pytest.raises(EngineHostError):
        build_stt("fake", url="http://example.com:9000")
    assert isinstance(build_stt("fake", url="http://localhost:9000"), FakeSTT)
    with pytest.raises(ValueError):
        build_stt("whisper")
    with pytest.raises(ValueError):
        build_tts("cloud-tts")


def test_optional_wake_word_engine_fails_clearly_without_package():
    try:
        import openwakeword  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="openwakeword"):
            OpenWakeWordEngine("model.onnx")
    else:  # pragma: no cover - only when the optional package is installed
        pytest.skip("openwakeword installed")


# ---------------- defaults ----------------
def test_voice_pipeline_off_by_default():
    s = _dict_to_settings({})
    assert s.voice.pipeline_enabled is False
    assert s.voice.hot_window_seconds == 8.0 and s.voice.allow_remote_engines is False
    s2 = _dict_to_settings({"voice": {"pipeline": {"enabled": True, "hot_window_seconds": 5}}})
    assert s2.voice.pipeline_enabled and s2.voice.hot_window_seconds == 5.0
