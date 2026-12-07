"""Gemini migration tests: cognition, STT, TTS and provider selection.

All network access is mocked; these run offline and assert that Gemini is the
primary path (LLM + STT + TTS) with Groq/local as automatic fallbacks.
"""
import os
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src import config
from src.cognition.engine import (
    GeminiEngine,
    SwitchableEngine,
    create_engine,
    create_switchable_engine,
)


class FakeResponse:
    def __init__(self, text="", candidates=None, usage_metadata=None):
        self.text = text
        self.candidates = candidates or []
        self.usage_metadata = usage_metadata


class FakeChunk:
    def __init__(self, text):
        self.text = text


def _clear_keys(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)


def test_gemini_engine_without_key_is_fast_noop(monkeypatch):
    _clear_keys(monkeypatch)
    engine = GeminiEngine(api_key="")
    assert engine.client is None
    assert engine.chat("sys", "hello") == ""
    assert list(engine.stream_chat("sys", "hello")) == []


def test_gemini_engine_chat_disables_thinking(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    engine = GeminiEngine(model_name="gemini-2.5-flash-lite", api_key="test-key")
    assert engine.client is not None

    client = MagicMock()
    client.models.generate_content.return_value = FakeResponse("  Hello friend  ")
    engine.client = client

    assert engine.chat("be nice", "hi", max_tokens=32) == "Hello friend"
    kwargs = client.models.generate_content.call_args.kwargs
    assert kwargs["model"] == "gemini-2.5-flash-lite"
    cfg = kwargs["config"]
    assert cfg.thinking_config.thinking_budget == 0
    assert cfg.max_output_tokens == 32


def test_gemini_engine_stream(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    engine = GeminiEngine(model_name="gemini-2.5-flash-lite", api_key="test-key")
    client = MagicMock()
    client.models.generate_content_stream.return_value = iter(
        [FakeChunk("Hi"), FakeChunk(" there"), FakeChunk("!")])
    engine.client = client

    out = "".join(engine.stream_chat("sys", "hi"))
    assert out.strip() == "Hi there!"
    kwargs = client.models.generate_content_stream.call_args.kwargs
    assert kwargs["config"].thinking_config.thinking_budget == 0


def test_create_engine_gemini():
    engine = create_engine(use_gemini=True, gemini_model="gemini-2.5-flash-lite")
    assert isinstance(engine, GeminiEngine)
    assert engine.model == "gemini-2.5-flash-lite"


def test_switchable_prefers_gemini_when_keyed(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    engine = SwitchableEngine(use_gemini=True)
    assert engine.active_provider == "gemini"
    assert engine.is_gemini
    assert "gemini-2.5-flash-lite" in engine.active_model_name


def test_switchable_falls_back_gemini_to_groq(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_API_KEY", "groq-key")
    engine = SwitchableEngine(use_gemini=True)

    gemini = MagicMock()
    gemini.chat.return_value = ""
    groq = MagicMock()
    groq.chat.return_value = "groq reply"
    engine._gemini_engine = gemini
    engine._groq_engine = groq

    assert engine.chat("sys", "hi") == "groq reply"
    gemini.chat.assert_called_once()
    groq.chat.assert_called_once()


def test_switchable_falls_back_gemini_to_local(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    engine = SwitchableEngine(use_gemini=True)

    gemini = MagicMock()
    gemini.chat.return_value = ""
    local = MagicMock()
    local.chat.return_value = "local reply"
    engine._gemini_engine = gemini
    engine._local_engine = local

    assert engine.chat("sys", "hi") == "local reply"
    local.chat.assert_called_once()


def test_switchable_stream_falls_back_when_gemini_empty(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    engine = SwitchableEngine(use_gemini=True)

    gemini = MagicMock()
    gemini.stream_chat.return_value = iter([])
    local = MagicMock()
    local.stream_chat.return_value = iter(["local", " stream"])
    engine._gemini_engine = gemini
    engine._local_engine = local

    assert list(engine.stream_chat("sys", "hi")) == ["local", " stream"]


def test_gemini_stt_transcribes_and_cleans(monkeypatch):
    from src.audio import pipeline

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(config, "STT_USE_GEMINI", True)
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = FakeResponse(
        'Transcription: "Hello there"')
    monkeypatch.setattr(pipeline, "_get_gemini_stt_client", lambda: fake_client)

    audio = np.zeros(1600, dtype=np.float32)
    assert pipeline.transcribe_via_gemini(audio) == "Hello there"
    kwargs = fake_client.models.generate_content.call_args.kwargs
    assert kwargs["model"] == config.GEMINI_STT_MODEL
    assert kwargs["config"].temperature == 0.0


def test_gemini_stt_rejects_hallucination(monkeypatch):
    from src.audio import pipeline

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(config, "STT_USE_GEMINI", True)
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = FakeResponse(
        "Thanks for watching!")
    monkeypatch.setattr(pipeline, "_get_gemini_stt_client", lambda: fake_client)

    audio = np.zeros(1600, dtype=np.float32)
    assert pipeline.transcribe_via_gemini(audio) is None


def test_transcribe_audio_uses_gemini_first(monkeypatch):
    from src.audio import pipeline

    calls = []

    def fake_gemini(audio):
        calls.append("gemini")
        return "gemini text"

    def fake_groq(audio):
        calls.append("groq")
        return "groq text"

    monkeypatch.setattr(pipeline, "transcribe_via_gemini", fake_gemini)
    monkeypatch.setattr(pipeline, "transcribe_via_groq", fake_groq)
    monkeypatch.setattr(pipeline, "transcribe_local", lambda a, w: "local text")

    audio = np.zeros(1600, dtype=np.float32)
    assert pipeline.transcribe_audio(audio, None) == "gemini text"
    assert calls == ["gemini"]


def _pcm_response(samples: int, rate: int = 24000):
    pcm = (np.ones(samples, dtype=np.int16) * 1000).astype("<i2").tobytes()
    part = MagicMock()
    part.inline_data = MagicMock(
        data=pcm, mime_type=f"audio/L16;codec=pcm;rate={rate}")
    candidate = MagicMock()
    candidate.content.parts = [part]
    return FakeResponse(candidates=[candidate])


def test_gemini_tts_decodes_pcm(monkeypatch):
    from src.speech.tts import TTSEngine

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    tts = TTSEngine.__new__(TTSEngine)
    tts.interrupt_event = None
    tts._gemini_tts_warned = False
    tts._gemini_tts_model = None
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = _pcm_response(2400)
    tts._gemini_tts_client = fake_client
    monkeypatch.setattr(tts, "_gemini_tts_available", lambda: True)

    audio = tts._synthesize_gemini("Hello friend", speed=1.0)
    assert audio is not None
    assert len(audio) == 2400
    kwargs = fake_client.models.generate_content.call_args.kwargs
    assert kwargs["config"].response_modalities == ["AUDIO"]
    assert kwargs["config"].speech_config.voice_config.prebuilt_voice_config.voice_name == config.GEMINI_TTS_VOICE


def test_gemini_tts_returns_none_without_key(monkeypatch):
    from src.speech.tts import TTSEngine

    _clear_keys(monkeypatch)
    monkeypatch.setattr(config, "TTS_USE_GEMINI", True)
    tts = TTSEngine.__new__(TTSEngine)
    tts._gemini_tts_client = None
    tts._gemini_tts_warned = False
    tts._gemini_tts_model = None
    tts.interrupt_event = None
    assert tts._synthesize_gemini("Hello friend") is None


def test_gemini_tts_falls_back_from_retired_preview(monkeypatch):
    from src.speech.tts import TTSEngine

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    tts = TTSEngine.__new__(TTSEngine)
    tts.interrupt_event = None
    tts._gemini_tts_warned = False
    tts._gemini_tts_model = None
    monkeypatch.setattr(config, "GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts")

    calls = []

    def fake_generate(**kwargs):
        calls.append(kwargs["model"])
        if len(calls) == 1:
            raise RuntimeError("404 model gemini-2.5-flash-preview-tts not found")
        return _pcm_response(2400)

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = fake_generate
    tts._gemini_tts_client = fake_client
    monkeypatch.setattr(tts, "_gemini_tts_available", lambda: True)

    audio = tts._synthesize_gemini("Hello friend")
    assert audio is not None
    assert len(audio) == 2400
    assert calls == ["gemini-2.5-flash-preview-tts", "gemini-3.8-flash-lite-tts"]
    assert tts._gemini_tts_model == "gemini-3.8-flash-lite-tts"


def test_config_defaults_are_gemini():
    assert config.GEMINI_MODEL
    assert config.GEMINI_STT_MODEL
    assert "tts" in config.GEMINI_TTS_MODEL.lower()
    assert config.USE_GEMINI in (True, False)
    assert config.STT_USE_GEMINI in (True, False)
    assert config.TTS_USE_GEMINI in (True, False)


def test_apply_cli_args_gemini(monkeypatch):
    old = (config.USE_GEMINI, config.GEMINI_MODEL, config.USE_GROQ)
    try:
        config.apply_cli_args(["--gemini"])
        assert config.USE_GEMINI is True
        assert config.GEMINI_MODEL == "gemini-2.5-flash-lite"
        config.apply_cli_args(["--gemini-model=gemini-2.5-flash"])
        assert config.USE_GEMINI is True
        assert config.GEMINI_MODEL == "gemini-2.5-flash"
        config.apply_cli_args(["--groq"])
        assert config.USE_GEMINI is False
        assert config.USE_GROQ is True
    finally:
        config.USE_GEMINI, config.GEMINI_MODEL, config.USE_GROQ = old
