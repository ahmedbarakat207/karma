import asyncio
import json
import os
import pytest
import aiohttp
from unittest.mock import MagicMock, patch

from src import config
from src.cognition.engine import (
    SwitchableEngine,
    create_switchable_engine,
    create_engine,
    LocalEngine,
    GroqEngine,
)
from src.ui import server as dash


def make_session():
    return aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True))


@pytest.fixture
def anyio_backend():
    return 'asyncio'


@pytest.fixture(autouse=True)
def _isolate_runtime_files(tmp_path, monkeypatch):
    # Never let dashboard tests write the robot's real runtime overrides.
    monkeypatch.setattr(dash, "CONFIG_OVERRIDES_FILE",
                        str(tmp_path / "config_overrides.json"))
    yield


@pytest.fixture
async def dash_server():
    port = 8899
    started = dash.start_dashboard_server(host="127.0.0.1", port=port, password="test-pass-123")
    assert started is True
    await asyncio.sleep(0.4)
    yield f"http://127.0.0.1:{port}"
    dash.stop_dashboard_server()
    await asyncio.sleep(0.2)


@pytest.fixture
async def authed(dash_server):
    async with make_session() as session:
        async with session.post(dash_server + "/api/login",
                                json={"password": "test-pass-123"}) as r:
            assert r.status == 200
        yield session, dash_server


def test_switchable_engine_init_and_switch(monkeypatch):
    with patch("src.cognition.engine.LocalEngine", return_value=MagicMock()):
        engine = create_switchable_engine(use_groq=False)
        assert engine.active_provider == "local"
        assert not engine.is_groq

        # Switch to groq
        engine.switch("groq", groq_model="openai/gpt-oss-20b")
        assert engine.active_provider == "groq"
        assert engine.is_groq
        assert "gpt-oss-20b" in engine.active_model_name

        # Switch to groq with preset shorthand
        engine.switch("groq", groq_model="gpt-oss-120b")
        assert config.GROQ_MODEL == "openai/gpt-oss-120b"

        # Switch back to local
        engine.switch("local")
        assert engine.active_provider == "local"
        assert not engine.is_groq

        # Invalid provider
        with pytest.raises(ValueError):
            engine.switch("unsupported_backend")


def test_switchable_engine_sync_with_config(monkeypatch):
    monkeypatch.setattr(config, "USE_GEMINI", False)
    with patch("src.cognition.engine.LocalEngine", return_value=MagicMock()):
        engine = create_switchable_engine(use_groq=False)
        assert engine.active_provider == "local"

        config.USE_GROQ = True
        config.GROQ_MODEL = "llama-3.3-70b-versatile"
        engine.sync_with_config()
        assert engine.active_provider == "groq"
        assert engine.is_groq

        config.USE_GROQ = False
        engine.sync_with_config()
        assert engine.active_provider == "local"


def test_switchable_engine_delegation():
    engine = SwitchableEngine(use_groq=True, groq_model="openai/gpt-oss-20b")

    mock_groq = MagicMock()
    mock_groq.chat.return_value = "hello from mock groq"
    mock_groq.stream_chat.return_value = iter(["hello", " from", " stream"])
    mock_groq.model = "openai/gpt-oss-20b"

    mock_local = MagicMock()
    mock_local.chat.return_value = "hello from mock local"
    mock_local.stream_chat.return_value = iter(["local", " stream"])

    engine._groq_engine = mock_groq
    engine._local_engine = mock_local

    # While in groq mode
    assert engine.chat("sys", "user") == "hello from mock groq"
    assert list(engine.stream_chat("sys", "user")) == ["hello", " from", " stream"]

    # Switch to local mode
    engine.switch("local")
    assert engine.chat("sys", "user") == "hello from mock local"
    assert list(engine.stream_chat("sys", "user")) == ["local", " stream"]


def test_create_engine_backward_compatibility():
    # Calling with switchable=True returns SwitchableEngine
    sw = create_engine(switchable=True)
    assert isinstance(sw, SwitchableEngine)

    # Calling with use_groq=True returns GroqEngine directly
    groq = create_engine(use_groq=True, model_name="gpt-oss-20b")
    assert isinstance(groq, GroqEngine)
    assert groq.model == "openai/gpt-oss-20b"


@pytest.mark.anyio
async def test_api_model_auth_and_get(dash_server, authed):
    # Unauthenticated request
    async with make_session() as session:
        async with session.get(dash_server + "/api/model") as r:
            assert r.status == 401

    session, base = authed
    async with session.get(base + "/api/model") as r:
        assert r.status == 200
        data = await r.json()
        assert "provider" in data
        assert "use_groq" in data
        assert "groq_model" in data
        assert "available_groq_models" in data
        assert "has_groq_key" in data
        assert "openai/gpt-oss-20b" in data["available_groq_models"]


@pytest.mark.anyio
async def test_api_model_post_switching(authed):
    session, base = authed

    # Create and set a mock switchable engine in server runtime
    mock_engine = MagicMock(spec=SwitchableEngine)
    mock_engine.active_provider = "local"
    mock_engine.is_groq = False
    dash.set_runtime(engine=mock_engine)

    # Switch to groq via POST /api/model
    async with session.post(base + "/api/model", json={
        "provider": "groq",
        "groq_model": "llama-3.3-70b-versatile",
        "api_key": "gsk_test_12345"
    }) as r:
        assert r.status == 200
        data = await r.json()
        assert data["ok"] is True
        assert data["provider"] == "groq"
        assert data["use_groq"] is True
        assert data["groq_model"] == "llama-3.3-70b-versatile"
        assert config.USE_GROQ is True
        assert config.GROQ_MODEL == "llama-3.3-70b-versatile"
        assert os.environ.get("GROQ_API_KEY") == "gsk_test_12345"
        mock_engine.switch.assert_called_with("groq", groq_model="llama-3.3-70b-versatile")

    # State update should reflect groq
    async with session.get(base + "/api/state") as r:
        assert r.status == 200
        state = await r.json()
        assert "model" in state
        assert state["model"]["provider"] == "groq"
        assert state["model"]["use_groq"] is True

    # Switch back to local
    async with session.post(base + "/api/model", json={"provider": "local"}) as r:
        assert r.status == 200
        data = await r.json()
        assert data["ok"] is True
        assert data["provider"] == "local"
        assert data["use_groq"] is False
        assert config.USE_GROQ is False
        mock_engine.switch.assert_called_with("local", groq_model=config.GROQ_MODEL)

    # Test bad input
    async with session.post(base + "/api/model", json={"provider": "invalid"}) as r:
        assert r.status == 400


@pytest.mark.anyio
async def test_api_config_with_groq_settings(authed):
    session, base = authed
    async with session.get(base + "/api/config") as r:
        assert r.status == 200
        cfg = await r.json()
        assert "USE_GROQ" in cfg
        assert "GROQ_MODEL" in cfg

    async with session.put(base + "/api/config", json={"USE_GROQ": True, "GROQ_MODEL": "openai/gpt-oss-120b"}) as r:
        assert r.status == 200
        res = await r.json()
        assert res["ok"] is True
        assert res["updated"]["USE_GROQ"] is True
        assert res["updated"]["GROQ_MODEL"] == "openai/gpt-oss-120b"
        assert config.USE_GROQ is True
        assert config.GROQ_MODEL == "openai/gpt-oss-120b"


def test_switchable_engine_groq_fallback(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    engine = create_switchable_engine(use_groq=True)

    # Mock GroqEngine that raises or returns empty
    mock_groq = MagicMock()
    mock_groq.chat.side_effect = RuntimeError("Connection timeout to api.groq.com")
    mock_groq.stream_chat.side_effect = RuntimeError("Groq stream error")

    # Mock LocalEngine that succeeds
    mock_local = MagicMock()
    mock_local.chat.return_value = "Local fallback response"
    mock_local.stream_chat.return_value = iter(["Local", " stream"])

    engine._groq_engine = mock_groq
    engine._local_engine = mock_local

    # Chat should fall back to local engine
    res = engine.chat("sys", "user")
    assert res == "Local fallback response"
    mock_local.chat.assert_called_once()

    # Stream should also fall back to local engine
    tokens = list(engine.stream_chat("sys", "user"))
    assert tokens == ["Local", " stream"]
    mock_local.stream_chat.assert_called_once()


def test_switchable_engine_local_fallback(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_valid_key")
    engine = create_switchable_engine(use_groq=False)
    assert engine.active_provider == "local"

    # Mock LocalEngine that fails (e.g. missing GGUF model on Pi)
    mock_local = MagicMock()
    mock_local.chat.side_effect = FileNotFoundError("model.gguf not found")
    mock_local.stream_chat.side_effect = FileNotFoundError("model.gguf not found")

    # Mock GroqEngine that succeeds
    mock_groq = MagicMock()
    mock_groq.chat.return_value = "Groq fallback response"
    mock_groq.stream_chat.return_value = iter(["Groq", " stream"])

    engine._local_engine = mock_local
    engine._groq_engine = mock_groq

    # Chat should fall back to Groq
    res = engine.chat("sys", "user")
    assert res == "Groq fallback response"
    mock_groq.chat.assert_called_once()

    # Stream should fall back to Groq
    tokens = list(engine.stream_chat("sys", "user"))
    assert tokens == ["Groq", " stream"]
    mock_groq.stream_chat.assert_called_once()


@pytest.mark.anyio
async def test_api_model_post_failure_does_not_persist(authed):
    session, base = authed
    config.USE_GROQ = True

    mock_engine = MagicMock(spec=SwitchableEngine)
    mock_engine.active_provider = "groq"
    mock_engine.is_groq = True
    mock_engine.switch.side_effect = RuntimeError("model.gguf not found")
    dash.set_runtime(engine=mock_engine)

    # Attempting to switch to local when local fails must return 400
    async with session.post(base + "/api/model", json={"provider": "local"}) as r:
        assert r.status == 400
        data = await r.json()
        assert data["ok"] is False
        assert "Failed to switch" in data["error"]

    # Crucial: config.USE_GROQ must NOT have been corrupted to False
    assert config.USE_GROQ is True




@pytest.mark.anyio
async def test_api_model_gemini_get_and_switch(authed, monkeypatch):
    session, base = authed
    monkeypatch.setenv("GEMINI_API_KEY", "AIza_test_gemini_key")
    monkeypatch.setattr(config, "USE_GEMINI", True)

    async with session.get(base + "/api/model") as r:
        assert r.status == 200
        data = await r.json()
        assert "gemini_model" in data
        assert "available_gemini_models" in data
        assert "has_gemini_key" in data
        assert data["has_gemini_key"] is True
        assert "gemini-3.5-flash-lite" in data["available_gemini_models"]
        assert data["provider"] == "gemini"

    mock_engine = MagicMock(spec=SwitchableEngine)
    mock_engine.active_provider = "gemini"
    dash.set_runtime(engine=mock_engine)

    async with session.post(base + "/api/model", json={
        "provider": "gemini",
        "gemini_model": "gemini-3.5-flash-lite",
        "api_key": "AIza_test_gemini_key",
    }) as r:
        assert r.status == 200
        data = await r.json()
        assert data["ok"] is True
        assert data["provider"] == "gemini"
        assert data["use_gemini"] is True
        assert data["gemini_model"] == "gemini-3.5-flash-lite"
        assert config.USE_GEMINI is True
        assert config.GEMINI_MODEL == "gemini-3.5-flash-lite"
        mock_engine.switch.assert_called_with(
            "gemini", gemini_model="gemini-3.5-flash-lite")

    async with session.get(base + "/api/state") as r:
        assert r.status == 200
        state = await r.json()
        assert state["model"]["provider"] == "gemini"
        assert state["model"]["use_gemini"] is True
        assert state["model"]["gemini_model"] == "gemini-3.5-flash-lite"


@pytest.mark.anyio
async def test_api_model_accepts_use_gemini_flag(authed, monkeypatch):
    session, base = authed
    monkeypatch.setenv("GEMINI_API_KEY", "AIza_test_gemini_key")
    mock_engine = MagicMock(spec=SwitchableEngine)
    mock_engine.active_provider = "local"
    dash.set_runtime(engine=mock_engine)

    async with session.post(base + "/api/model", json={"use_gemini": True}) as r:
        assert r.status == 200
        data = await r.json()
        assert data["provider"] == "gemini"
        mock_engine.switch.assert_called_with(
            "gemini", gemini_model=config.GEMINI_MODEL)
