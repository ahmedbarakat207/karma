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
    assert "gemini-3.1-flash-lite" in engine.active_model_name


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
    old = (config.USE_GEMINI, config.GEMINI_MODEL, config.USE_GROQ, config.USE_ELECTRON)
    try:
        config.apply_cli_args(["--gemini"])
        assert config.USE_GEMINI is True
        assert config.GEMINI_MODEL == "gemini-3.1-flash-lite"
        config.apply_cli_args(["--gemini-model=gemini-3.5-flash"])
        assert config.USE_GEMINI is True
        assert config.GEMINI_MODEL == "gemini-3.5-flash"
        config.apply_cli_args(["--groq"])
        assert config.USE_GEMINI is False
        assert config.USE_GROQ is True
        config.apply_cli_args(["--no-electron"])
        assert config.USE_ELECTRON is False
        config.apply_cli_args(["--electron"])
        assert config.USE_ELECTRON is True
    finally:
        config.USE_GEMINI, config.GEMINI_MODEL, config.USE_GROQ, config.USE_ELECTRON = old


def test_gemini_3x_uses_minimal_thinking_level(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    engine = GeminiEngine(model_name="gemini-3.5-flash-lite", api_key="test-key")
    client = MagicMock()
    client.models.generate_content.return_value = FakeResponse("All good!")
    engine.client = client

    assert engine.chat("be chill", "yo", max_tokens=64) == "All good!"
    cfg = client.models.generate_content.call_args.kwargs["config"]
    assert cfg.thinking_config is not None
    assert getattr(cfg.thinking_config, "thinking_budget", None) is None
    assert str(cfg.thinking_config.thinking_level).upper().endswith("MINIMAL")


def test_gemini_stream_falls_back_from_retired_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    engine = GeminiEngine(model_name="gemini-2.5-flash-lite", api_key="test-key")
    calls = []

    def fake_stream(**kwargs):
        calls.append(kwargs["model"])
        if len(calls) == 1:
            raise RuntimeError("404 NOT_FOUND: models/gemini-2.5-flash-lite is no longer available")
        return iter([FakeChunk("Hey"), FakeChunk(" friend!")])

    client = MagicMock()
    client.models.generate_content_stream.side_effect = fake_stream
    engine.client = client

    out = "".join(engine.stream_chat("sys", "hi"))
    assert out == "Hey friend!"
    assert calls == ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
    assert engine.model == "gemini-3.1-flash-lite"


def test_gemini_engine_rebuilds_client_when_env_key_appears(monkeypatch):
    _clear_keys(monkeypatch)
    engine = GeminiEngine(model_name="gemini-3.5-flash-lite")
    assert engine.client is None

    monkeypatch.setenv("GEMINI_API_KEY", "fresh-key-123")
    assert engine._has_key() is True
    assert engine.client is not None
    assert engine.api_key == "fresh-key-123"


def test_gemini_stt_uses_v1beta_and_minimal_thinking_and_fallback(monkeypatch):
    from src.audio import pipeline

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(config, "STT_USE_GEMINI", True)
    monkeypatch.setattr(config, "GEMINI_STT_MODEL", "gemini-2.5-flash-lite")

    calls = []

    def fake_gen(**kwargs):
        calls.append((kwargs["model"], kwargs["config"]))
        if len(calls) == 1:
            raise RuntimeError("404 NOT_FOUND: model no longer available")
        return FakeResponse("hello world")

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = fake_gen
    monkeypatch.setattr(pipeline, "_get_gemini_stt_client", lambda: fake_client)

    audio = np.zeros(1600, dtype=np.float32)
    assert pipeline.transcribe_via_gemini(audio) == "hello world"
    assert [m for m, _ in calls] == ["gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
    # 3.5 Flash-Lite must NOT receive thinking_budget=0 (400 INVALID_ARGUMENT).
    cfg_35 = calls[1][1]
    assert getattr(cfg_35.thinking_config, "thinking_budget", None) is None


def test_gemini_tts_client_uses_v1beta_and_decodes_wav(monkeypatch):
    import io
    import wave
    from src.speech.tts import TTSEngine

    monkeypatch.setenv("GEMINI_API_KEY", "test-key-v1beta")
    tts = TTSEngine.__new__(TTSEngine)
    tts._gemini_tts_client = None
    tts._gemini_tts_client_key = ""

    captured = {}

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    with patch("google.genai.Client", side_effect=FakeClient):
        tts._get_gemini_tts_client()

    assert captured["api_key"] == "test-key-v1beta"
    assert captured["http_options"].api_version == config.GEMINI_API_VERSION

    # Verify RIFF WAV bytes (returned by gemini-3.8-flash-lite-tts) decode cleanly.
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes((np.ones(2400, dtype=np.int16) * 2000).tobytes())
    arr = TTSEngine._gemini_pcm_to_float(buf.getvalue(), "audio/wav")
    assert arr is not None and len(arr) == 2400


def test_interaction_speaks_when_stream_empty_and_chat_fallback_succeeds(monkeypatch):
    from src.cognition import interaction
    from src.memory.working import WorkingMemory

    class EmptyStreamEngine:
        def stream_chat(self, *a, **k):
            return iter([])

        def chat(self, *a, **k):
            return "Fallback chat worked!"

    spoken_calls = []
    monkeypatch.setattr(interaction, "speak_and_animate",
                        lambda text, tts=None: spoken_calls.append(text))

    mem = WorkingMemory()
    dummy_tts = MagicMock()
    reply = interaction.run_interaction_response(
        mem, EmptyStreamEngine(), tts=dummy_tts, direct_text="hello there")
    assert reply == "Fallback chat worked!"
    assert spoken_calls == ["Fallback chat worked!"]


def test_gemini_llm_transient_504_falls_back_without_mutating_model(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    engine = GeminiEngine(model_name="gemini-3.5-flash", api_key="test-key")
    calls = []

    def fake_gen(**kwargs):
        calls.append(kwargs["model"])
        if len(calls) == 1:
            raise RuntimeError("504 DEADLINE_EXCEEDED")
        return FakeResponse("Recovered reply!")

    client = MagicMock()
    client.models.generate_content.side_effect = fake_gen
    engine.client = client

    assert engine.chat("sys", "hi") == "Recovered reply!"
    assert calls == ["gemini-3.5-flash", "gemini-3.1-flash-lite"]
    # Transient error must NOT permanently overwrite the configured model.
    assert engine.model == "gemini-3.5-flash"


def test_gemini_tts_429_falls_back_to_next_model_and_cools_down(monkeypatch):
    from src.speech.tts import TTSEngine

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(config, "GEMINI_TTS_MODEL", "gemini-3.8-flash-lite-tts")
    tts = TTSEngine.__new__(TTSEngine)
    tts.interrupt_event = None
    tts._gemini_tts_warned = False
    tts._gemini_tts_model = None
    tts._gemini_tts_cooldowns = {}
    tts._gemini_tts_client_key = ""

    calls = []

    def fake_generate(**kwargs):
        calls.append(kwargs["model"])
        if kwargs["model"] == "gemini-3.8-flash-lite-tts":
            raise RuntimeError("429 RESOURCE_EXHAUSTED: retryDelay: 58s")
        return _pcm_response(2400)

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = fake_generate
    tts._gemini_tts_client = fake_client
    monkeypatch.setattr(tts, "_gemini_tts_available", lambda: True)

    audio = tts._synthesize_gemini("Hello friend")
    assert audio is not None and len(audio) == 2400
    assert calls == ["gemini-3.8-flash-lite-tts", "gemini-3.8-flash-tts"]
    assert "gemini-3.8-flash-lite-tts" in tts._gemini_tts_cooldowns
    # Subsequent call skips the cooled-down model immediately.
    calls.clear()
    audio2 = tts._synthesize_gemini("Second line")
    assert audio2 is not None
    assert calls == ["gemini-3.8-flash-tts"]


def test_arabic_comma_does_not_split_short_sentence():
    from src.speech.prosody import _flush_at_boundary
    buf = "بقولك، إيه الأخبار"
    chunks, tail = _flush_at_boundary(buf)
    assert chunks == []
    assert tail == buf


def test_strip_roleplay_and_markdown_preserves_code_blocks():
    from src.cognition.engine import _strip_roleplay_and_markdown, clean_companion_reply

    raw_en = "*Rolls closer to the desk, grinning.* Hey! **Really** good to see you."
    assert _strip_roleplay_and_markdown(raw_en) == "Hey! Really good to see you."

    raw_ar = "*بتدحرج ناحية الترابيزة وبضحك.* أهلا يا صاحبي، عامل إيه؟"
    assert clean_companion_reply(raw_ar, user_input="أهلا") == "أهلا يا صاحبي، عامل إيه؟"

    raw_code = "*Nods warmly.* Sure, here's a quick snippet:\n```python\nx = 2 * 3 * 4\n```"
    cleaned = _strip_roleplay_and_markdown(raw_code)
    assert "x = 2 * 3 * 4" in cleaned
    assert "*Nods warmly.*" not in cleaned


def test_prosody_stream_coalesces_cloud_tts_and_streams_local_tts(monkeypatch):
    import threading
    import numpy as np
    from src.speech.prosody import prosody_stream

    class DummyTTS:
        def __init__(self, cloud: bool):
            self._cloud = cloud
            self.interrupt_event = threading.Event()
            self.speaking_event = threading.Event()
            self.synth_calls = []

        def _gemini_tts_available(self):
            return self._cloud

        def _groq_tts_available(self):
            return False

        def _synthesize(self, text, speed=1.0):
            self.synth_calls.append(text)
            return np.zeros(120, dtype=np.float32)

        def _play_audio(self, audio):
            pass

    tokens = ["Hey ", "there! ", "How's ", "your ", "day ", "going?"]

    cloud_tts = DummyTTS(cloud=True)
    prosody_stream(iter(tokens), cloud_tts, verbose=False)
    assert len(cloud_tts.synth_calls) == 1
    assert "Hey there!" in cloud_tts.synth_calls[0]
    assert "How's your day going?" in cloud_tts.synth_calls[0]

    local_tts = DummyTTS(cloud=False)
    prosody_stream(iter(tokens), local_tts, verbose=False)
    assert len(local_tts.synth_calls) == 2

    # Pure stage-direction chunk should not invoke TTS at all.
    action_tts = DummyTTS(cloud=True)
    prosody_stream(iter(["*spins happily in a circle.*"]), action_tts, verbose=False)
    assert action_tts.synth_calls == []


def test_gemini_tts_retries_on_tried_to_generate_text(monkeypatch):
    from src.speech.tts import TTSEngine

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(config, "GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts")
    tts = TTSEngine.__new__(TTSEngine)
    tts.interrupt_event = None
    tts._gemini_tts_warned = False
    tts._gemini_tts_model = None
    tts._gemini_tts_cooldowns = {}
    tts._gemini_tts_client_key = ""

    prompts = []

    def fake_generate(**kwargs):
        prompts.append(kwargs["contents"])
        if len(prompts) == 1:
            raise RuntimeError("400 INVALID_ARGUMENT: Model tried to generate text, but should only be used for TTS")
        return _pcm_response(2400)

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = fake_generate
    tts._gemini_tts_client = fake_client
    monkeypatch.setattr(tts, "_gemini_tts_available", lambda: True)

    audio = tts._synthesize_gemini("Why hello there?")
    assert audio is not None and len(audio) == 2400
    assert len(prompts) == 2
    assert prompts[1].startswith("Read aloud verbatim:")


def test_resolve_embedder_and_listening_state():
    from src.main import _resolve_embedder
    from src.state import internal_state
    from src.ui.server import _get_current_state_payload

    box = [None]
    assert _resolve_embedder(box) is None
    sentinel = object()
    box[0] = sentinel
    assert _resolve_embedder(box) is sentinel
    assert _resolve_embedder(sentinel) is sentinel

    internal_state.set_user_speaking(True)
    try:
        assert _get_current_state_payload()["listening"] is True
    finally:
        internal_state.set_user_speaking(False)
    assert _get_current_state_payload()["listening"] is False


def test_arabic_tashkeel_preserved_end_to_end():
    from src.cognition.engine import clean_companion_reply
    from src.speech.tts import clean_for_speech

    sample = "أَهْلًا يَا صَاحْبِي، إِزَّيَّك عَامِل إِيهِ النَّهَارْدَة؟"
    cleaned_reply = clean_companion_reply(sample, user_input="ازيك")
    spoken = clean_for_speech(cleaned_reply)
    # Count Arabic diacritics (U+064B..U+065F, U+0670).
    diacritics = [c for c in spoken if ("\u064B" <= c <= "\u065F" or c == "\u0670")]
    assert len(diacritics) >= 15
    assert "أَهْلًا" in spoken and "إِزَّيَّك" in spoken


def test_gemini_live_availability_and_lip_sync(monkeypatch):
    import numpy as np
    from src.audio.gemini_live import (
        gemini_live_available,
        _build_live_system_instruction,
        _LiveAudioPlayer,
    )
    from src.memory.working import WorkingMemory
    from src.state import internal_state

    _clear_keys(monkeypatch)
    assert gemini_live_available() is False

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(config, "GEMINI_LIVE_ENABLED", True)
    monkeypatch.setattr(config, "USE_GEMINI", True)
    assert gemini_live_available() is True

    monkeypatch.setattr(config, "GEMINI_LIVE_ENABLED", False)
    assert gemini_live_available() is False

    mem = WorkingMemory()
    mem.add_conversation("أهلا", "أهلا بيك يا صاحبي!")
    inst = _build_live_system_instruction(mem)
    assert "Egyptian Arabic" in inst
    assert "أهلا بيك يا صاحبي!" in inst

    # Test real-time RMS mouth lip-sync calculation without opening audio hardware.
    player = _LiveAudioPlayer.__new__(_LiveAudioPlayer)
    player._peak_rms = 0.12
    loud_pcm = (np.ones(960, dtype=np.int16) * 16000).tobytes()
    player._update_lip_sync(loud_pcm)
    assert internal_state.mouth_open > 0.5
    silent_pcm = np.zeros(960, dtype=np.int16).tobytes()
    player._update_lip_sync(silent_pcm)
    assert internal_state.mouth_open == 0.0


def test_gemini_live_pi4b_resample_and_dead_backend_failover():
    import numpy as np
    from unittest.mock import MagicMock
    from src.audio.gemini_live import _resample_int16_mono, _LiveAudioPlayer

    # 48 kHz Pi USB mic frame (1536 samples = 32 ms) -> 16 kHz (512 samples)
    pcm48 = (np.sin(np.linspace(0, 6.28, 1536)) * 12000).astype(np.int16).tobytes()
    pcm16 = _resample_int16_mono(pcm48, 48000, 16000)
    assert len(pcm16) == 512 * 2

    # 24 kHz Live audio -> 48 kHz Pi DAC (2x length)
    pcm24 = (np.ones(960, dtype=np.int16) * 5000).tobytes()
    pcm48_out = _resample_int16_mono(pcm24, 24000, 48000)
    assert len(pcm48_out) == 1920 * 2

    # Immediately-exiting paplay/aplay must be marked bad so playback fails over.
    player = _LiveAudioPlayer.__new__(_LiveAudioPlayer)
    player._bad_backends = set()
    dead_proc = MagicMock()
    dead_proc.poll.return_value = 1
    dead_proc.stderr.read.return_value = b"Connection refused"
    assert player._verify_proc_alive(dead_proc, "paplay:usb") is False
    assert "paplay:usb" in player._bad_backends
