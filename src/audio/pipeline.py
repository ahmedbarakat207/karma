
import io
import os
import queue
import re
import time
import warnings
import wave
from typing import Optional, Set
import numpy as np
import sounddevice as sd

warnings.filterwarnings("ignore")

from src import config

SAMPLE_RATE = 16000
BLOCK_SIZE = getattr(config, "BLOCK_SIZE", 512)

HALLUCINATIONS: Set[str] = {
    "thank you.", "thank you", "thanks for watching.", "thanks for watching!",
    "subtitles by", "amara.org", "subscribe", "bye.", "you", "okay.", "so",
    "thank you for watching.", "listening", "i'm sorry.", "i'm sorry", "sorry.", "sorry",
}

_torch = None
_silero_vad_model = None
try:
    import torch as _torch
    vad_path = getattr(config, "SILERO_VAD_MODEL_PATH", "")
    if vad_path and os.path.exists(vad_path):
        _silero_vad_model = _torch.jit.load(vad_path)
        config.log_debug(f"[audio] Silero VAD loaded from {vad_path}!")
    else:
        _silero_vad_model, _ = _torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            trust_repo=True,
        )
        config.log_debug("[audio] Silero VAD neural voice activity detector initialized!")
except Exception as e:
    config.log_debug(f"[audio] Silero VAD init note: {e}")



def audio_to_wav_bytes(audio_np: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    pcm16 = (np.clip(audio_np, -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    buf.seek(0)
    return buf.read()


def is_valid_transcript(text: Optional[str]) -> bool:
    if not text or len(text) < config.MIN_TRANSCRIPT_CHARS:
        return False
    lower = text.lower().strip().strip(".").strip("!").strip("?")
    if lower in HALLUCINATIONS or text.lower().strip() in HALLUCINATIONS:
        return False
    for bad in ["subtitles by", "amara.org", "thanks for watching", "thank you for watching"]:
        if bad in lower:
            return False
    return True


def _groq_stt_available() -> bool:
    if not getattr(config, "STT_USE_GROQ", True):
        return False
    return bool(os.environ.get("GROQ_API_KEY", "").strip())


# Reused STT client: avoids a fresh TLS handshake per utterance (~2s saved
# on the first call after idle; steady-state then ~0.6s).
_groq_stt_client = None
_groq_stt_client_key = ""


def _get_groq_stt_client():
    global _groq_stt_client, _groq_stt_client_key
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        return None
    if _groq_stt_client is not None and _groq_stt_client_key == key:
        return _groq_stt_client
    try:
        from groq import Groq
        timeout = float(getattr(config, "GROQ_STT_TIMEOUT", 8.0))
        try:
            _groq_stt_client = Groq(api_key=key, timeout=timeout)
        except TypeError:
            _groq_stt_client = Groq(api_key=key)
        _groq_stt_client_key = key
        return _groq_stt_client
    except Exception as e:
        config.log_debug(f"[audio] Groq STT client note: {e}")
        return None


def transcribe_via_groq(audio_np: np.ndarray) -> Optional[str]:
    """Cloud STT via Groq (whisper-large-v3-turbo). ~0.6s warm, zero local CPU.

    This is the primary path when a key is set — it is the 'lighter STT':
    no faster-whisper load, no Pi CPU burn. Returns None on any failure so
    the caller falls back to local tiny.
    """
    if len(audio_np) == 0 or not _groq_stt_available():
        return None
    try:
        wav = audio_to_wav_bytes(
            np.ascontiguousarray(audio_np.astype(np.float32))
            if audio_np.dtype != np.float32 else audio_np
        )
        model = getattr(config, "GROQ_STT_MODEL", "whisper-large-v3-turbo")
        timeout = float(getattr(config, "GROQ_STT_TIMEOUT", 8.0))
        client = _get_groq_stt_client()
        if client is None:
            return None
        lang = (getattr(config, "WHISPER_LANGUAGE", "") or "").strip() or None
        kwargs: dict = {
            "file": ("speech.wav", wav),
            "model": model,
            "response_format": "text",
            "temperature": 0.0,
        }
        if lang:
            kwargs["language"] = lang
        try:
            res = client.audio.transcriptions.create(**kwargs, timeout=timeout)
        except TypeError:
            res = client.audio.transcriptions.create(**kwargs)
        text = res if isinstance(res, str) else (getattr(res, "text", "") or "")
        text = (text or "").strip()
        if is_valid_transcript(text):
            config.log_debug(f"[audio] Groq STT: '{text[:60]}'")
            return text
    except Exception as e:
        config.log_debug(f"[audio] Groq STT note: {e}")
    return None


# Reused Gemini client (same rationale as the Groq client above).
_gemini_stt_client = None
_gemini_stt_client_key = ""
_GEMINI_STT_FALLBACK_MODELS = ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-3.5-transcribe")


def _gemini_stt_available() -> bool:
    if not getattr(config, "STT_USE_GEMINI", True):
        return False
    return bool((os.environ.get("GEMINI_API_KEY", "")
                 or os.environ.get("GOOGLE_API_KEY", "")).strip())


def _cloud_stt_available() -> bool:
    return _gemini_stt_available() or _groq_stt_available()


def _get_gemini_stt_client():
    global _gemini_stt_client, _gemini_stt_client_key
    key = (os.environ.get("GEMINI_API_KEY", "")
           or os.environ.get("GOOGLE_API_KEY", "")).strip()
    if not key:
        return None
    if _gemini_stt_client is not None and _gemini_stt_client_key == key:
        return _gemini_stt_client
    try:
        from google import genai
        from google.genai import types
        timeout = float(getattr(config, "GEMINI_STT_TIMEOUT", 15.0))
        _gemini_stt_client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(
                api_version=getattr(config, "GEMINI_API_VERSION", "v1beta"),
                timeout=int(timeout * 1000),
            ),
        )
        _gemini_stt_client_key = key
        return _gemini_stt_client
    except Exception as e:
        config.log_debug(f"[audio] Gemini STT client note: {e}")
        return None


def _gemini_stt_model_unavailable(err: str) -> bool:
    msg = (err or "").lower()
    return any(n in msg for n in (
        "no longer available", "not found", "does not exist", "unsupported",
        "not supported", "decommission", "shut down", "retired",
        "invalid model", "unknown model", "404",
        "503", "504", "429", "deadline_exceeded", "unavailable",
        "overloaded", "resource_exhausted", "quota",
    ))


_TRANSCRIPT_PREFIX_RE = re.compile(
    r"^(?:transcript(?:ion)?|text|spoken text|audio)\s*[:：]\s*", re.IGNORECASE)


_NOISE_TAG_RE = re.compile(r"^(?:<[^>]+>|\[[^\]]+\]|\([^)]+\))$")
_TIMESTAMP_ONLY_RE = re.compile(r"^[\d:.,\-\s>]+$")
_NON_SPEECH_SINGLE_WORDS = frozenset({
    "click", "clicks", "cough", "coughing", "sigh", "noise", "silence",
    "music", "beep", "static", "applause", "laughter", "breathing", "hum",
})


def _clean_gemini_transcript(text: str) -> str:
    """Strip labels/quotes/fences/noise tags/timestamps Gemini sometimes outputs."""
    text = (text or "").strip()
    if not text:
        return ""
    # Remove ```...``` fences (with optional language tag).
    text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    text = _TRANSCRIPT_PREFIX_RE.sub("", text.strip())
    text = text.strip().strip('"').strip("'").strip()
    # Keep the first non-empty line if the model appended commentary.
    if "\n" in text:
        first = text.splitlines()[0].strip()
        if first:
            text = first
    # Reject non-speech noise tags (<noise>, [silence], (music)), SRT timestamps,
    # and standalone audio-effect tokens (click, cough, static).
    if (
        _NOISE_TAG_RE.fullmatch(text)
        or _TIMESTAMP_ONLY_RE.fullmatch(text)
        or text.strip(".!? ").lower() in _NON_SPEECH_SINGLE_WORDS
    ):
        return ""
    return text


def transcribe_via_gemini(audio_np: np.ndarray) -> Optional[str]:
    """Cloud STT via Gemini (audio understanding). Fast, no local Whisper.

    The same Flash-Lite family used for cognition transcribes the mic clip,
    so the Pi pays only upload latency and zero local CPU.
    """
    if len(audio_np) == 0 or not _gemini_stt_available():
        return None
    try:
        wav = audio_to_wav_bytes(
            np.ascontiguousarray(audio_np.astype(np.float32))
            if audio_np.dtype != np.float32 else audio_np
        )
        client = _get_gemini_stt_client()
        if client is None:
            return None
        from google.genai import types
        primary = (getattr(config, "GEMINI_STT_MODEL", "gemini-3.1-flash-lite") or "gemini-3.1-flash-lite").strip()
        models = [primary]
        for fb in _GEMINI_STT_FALLBACK_MODELS:
            if fb not in models:
                models.append(fb)
        lang = (getattr(config, "WHISPER_LANGUAGE", "") or "").strip()
        prompt = (
            "Transcribe the speech in this audio verbatim in its original spoken language "
            "and native script (use Arabic script for Arabic, Latin script for English; "
            "never translate or romanize). "
            "Return only the spoken words, with no quotes, labels, timestamps, brackets, "
            "or tags like <noise> or [silence]. "
            "If there is no clear human speech, return an empty string."
        )
        if lang:
            prompt += f" The spoken language code is {lang}."
        part = types.Part.from_bytes(data=wav, mime_type="audio/wav")

        for model in models:
            cfg_kwargs: dict = {
                "temperature": 0.0,
                "max_output_tokens": 512,
            }
            # 2.5 Flash-Lite uses thinking_budget=0; 3.x models reject
            # thinking_budget=0 (400) and accept thinking_level="MINIMAL".
            model_l = str(model).lower()
            if model_l.startswith("gemini-2.5") and "lite" in model_l:
                try:
                    cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                except Exception:
                    pass
            elif model_l.startswith("gemini-3") and "transcribe" not in model_l:
                try:
                    cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="MINIMAL")
                except Exception:
                    pass
            try:
                gen_config = types.GenerateContentConfig(**cfg_kwargs)
            except (TypeError, ValueError):
                cfg_kwargs.pop("thinking_config", None)
                gen_config = types.GenerateContentConfig(**cfg_kwargs)
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=[prompt, part],
                    config=gen_config,
                )
            except Exception as e:
                if _gemini_stt_model_unavailable(str(e)) and model != models[-1]:
                    config.log_debug(f"[audio] Gemini STT {model} unavailable; retrying next model")
                    continue
                config.log_debug(f"[audio] Gemini STT note: {e}")
                return None
            text = _clean_gemini_transcript(getattr(resp, "text", "") or "")
            if is_valid_transcript(text):
                config.log_debug(f"[audio] Gemini STT ({model}): '{text[:60]}'")
                return text
            return None
    except Exception as e:
        config.log_debug(f"[audio] Gemini STT note: {e}")
    return None


def transcribe_local(audio_np: np.ndarray, local_whisper) -> Optional[str]:
    if not local_whisper or len(audio_np) == 0:
        return None
    try:
        if audio_np.dtype != np.float32:
            audio_np = audio_np.astype(np.float32)
        if not audio_np.flags["C_CONTIGUOUS"]:
            audio_np = np.ascontiguousarray(audio_np)

        target_lang = getattr(config, "WHISPER_LANGUAGE", "") or None
        # tiny.en only knows English — force en instead of auto-detect.
        model_hint = str(getattr(config, "WHISPER_MODEL_SIZE", "tiny"))
        if model_hint.endswith(".en") and not target_lang:
            target_lang = "en"
        segments, _ = local_whisper.transcribe(
            audio_np,
            language=target_lang,
            task="transcribe",
            vad_filter=False,
            beam_size=1,
            best_of=1,
            temperature=0.0,
            without_timestamps=True,
            word_timestamps=False,
            condition_on_previous_text=False,
            compression_ratio_threshold=None,
            log_prob_threshold=None,
            no_speech_threshold=None,
            initial_prompt=None,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        if is_valid_transcript(text):
            return text
    except Exception as e:
        print(f"[audio] Local STT error: {e}")
    return None


def transcribe_audio(audio_np: np.ndarray, local_whisper) -> Optional[str]:
    if len(audio_np) == 0:
        return None
    # Gemini first (fast + light), then Groq, then local tiny (offline).
    text = transcribe_via_gemini(audio_np)
    if text:
        return text
    text = transcribe_via_groq(audio_np)
    if text:
        return text
    return transcribe_local(audio_np, local_whisper)


class AudioPipeline:

    def __init__(self, memory, stop_event, speaking_event=None, interrupt_event=None):
        self.memory = memory
        self.stop_event = stop_event
        self.speaking_event = speaking_event
        self.interrupt_event = interrupt_event
        self.local_whisper = None
        self._local_whisper_tried = False

        # Load local Whisper only when no cloud STT is configured. With a
        # Gemini/Groq key the Pi skips the ~75MB model load entirely and
        # stays light; if cloud STT later fails we lazily load it on demand.
        if not _cloud_stt_available():
            self._load_local_whisper()

    def _load_local_whisper(self) -> None:
        """Best-effort local fallback STT (offline), never fatal to the loop.

        Lighter default tiny.en (~75MB, English-only, no lang-detect) is
        ~2x faster than multilingual tiny on Pi 4 CPU.
        """
        if self._local_whisper_tried:
            return
        self._local_whisper_tried = True
        try:
            from faster_whisper import WhisperModel
            candidates: list = []
            disk_path = getattr(config, "WHISPER_MODEL_PATH", "")
            if disk_path and os.path.exists(disk_path):
                candidates.append(disk_path)
            # Preferred size from env (.env sets tiny.en), then safe fallbacks.
            for name in (
                getattr(config, "WHISPER_MODEL_SIZE", "tiny.en"),
                getattr(config, "WHISPER_MODEL_SIZE_LIGHT", "tiny.en"),
                "tiny.en",
                "tiny",
            ):
                if name and name not in candidates:
                    candidates.append(name)
            threads = getattr(config, "N_THREADS", 2)
            last_err = None
            for cand in candidates:
                try:
                    config.log_debug(f"[audio] loading local faster-whisper '{cand}' with {threads} threads...")
                    try:
                        self.local_whisper = WhisperModel(
                            cand,
                            device="cpu",
                            compute_type="int8",
                            cpu_threads=threads,
                            num_workers=1,
                        )
                    except Exception:
                        # Some ARM ctranslate2 builds reject int8 — retry default.
                        self.local_whisper = WhisperModel(
                            cand,
                            device="cpu",
                            cpu_threads=threads,
                            num_workers=1,
                        )
                    try:
                        dummy = np.zeros(16000, dtype=np.float32)
                        wlang = getattr(config, "WHISPER_LANGUAGE", "") or None
                        if str(cand).endswith(".en") and not wlang:
                            wlang = "en"
                        self.local_whisper.transcribe(dummy, language=wlang, beam_size=1, without_timestamps=True)
                    except Exception:
                        pass
                    config.log_debug(f"[audio] local faster-whisper ready ({cand})!")
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    self.local_whisper = None
                    continue
            if self.local_whisper is None and last_err is not None:
                config.log_debug(f"[audio] local whisper init error: {last_err}")
                if _groq_stt_available():
                    config.log_debug("[audio] continuing with Groq cloud STT only.")
        except Exception as e:
            config.log_debug(f"[audio] local whisper init error: {e}")

    def run(self):
        q: queue.Queue = queue.Queue(maxsize=128)
        grace_frames = int(getattr(config, "VAD_POST_SPEECH_GRACE_MS", 200) / 100)
        state = {"was_speaking": False, "grace_frames": 0}

        def callback(indata, frames, time_info, status):
            barge_in = getattr(config, "BARGE_IN_ENABLED", False)
            if not barge_in and self.speaking_event and self.speaking_event.is_set():
                state["was_speaking"] = True
                state["grace_frames"] = grace_frames
                return

            if state["was_speaking"]:
                state["was_speaking"] = False

            if not barge_in and state["grace_frames"] > 0:
                state["grace_frames"] -= 1
                return

            try:
                q.put_nowait(indata.copy())
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(indata.copy())
                except Exception:
                    pass

        config.log_debug(f"[audio] ready -- streaming microphone audio locally (Barge-in: {getattr(config, 'BARGE_IN_ENABLED', False)})")

        bg_energy = 0.002
        alpha = 0.95
        SPEECH_MULT = 2.4
        SILENCE_TIMEOUT = getattr(config, "VAD_SILENCE_TIMEOUT", 0.42)
        MIN_SPEECH_DURATION = getattr(config, "MIN_SPEECH_DURATION", 0.25)

        pre_buffer_max = int(0.28 * SAMPLE_RATE)
        pre_buffer = np.zeros(0, dtype=np.float32)
        speech_buffer = []
        is_speaking = False
        was_agent_speaking = False
        silence_duration = 0.0
        barge_in_consec = 0

        def _set_listening(active: bool) -> None:
            self.memory.set_user_speaking(active)
            try:
                from src.state import internal_state as _st
                _st.set_user_speaking(active)
                if active:
                    # Clear stale reply subtitle the moment the user begins talking.
                    _st.clear_karma_speech()
                from src.ui.server import broadcast_state_threadsafe as _bcast
                _bcast()
            except Exception:
                pass

        # Resilient USB mic loop: if the mic glitches or reconnects on Pi 4B,
        # retry opening the stream instead of permanently deafening Karma.
        while not self.stop_event.is_set():
            try:
                with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                    blocksize=BLOCK_SIZE, callback=callback):
                    while not self.stop_event.is_set():
                        try:
                            data = q.get(timeout=0.2).flatten()
                        except queue.Empty:
                            continue

                        energy = float(np.abs(data).mean())

                        from src.state import internal_state
                        now = time.time()
                        time_since_speech = now - getattr(internal_state, "last_audio_played_time", 0.0)
                        is_agent_speaking = bool(
                            (self.speaking_event and self.speaking_event.is_set())
                            or getattr(internal_state, "is_playing_audio", False)
                            or getattr(internal_state, "is_thinking", False)
                            or (time_since_speech < 0.9)
                        )

                        barge_in = getattr(config, "BARGE_IN_ENABLED", False)
                        if is_agent_speaking and not barge_in:
                            was_agent_speaking = True
                            if is_speaking:
                                is_speaking = False
                                _set_listening(False)
                            speech_buffer = []
                            pre_buffer = np.zeros(0, dtype=np.float32)
                            barge_in_consec = 0
                            continue
                        if was_agent_speaking and not is_agent_speaking:
                            # Drain any buffered room-echo audio after Karma finishes talking.
                            was_agent_speaking = False
                            pre_buffer = np.zeros(0, dtype=np.float32)
                            speech_buffer = []
                            while not q.empty():
                                try:
                                    q.get_nowait()
                                except Exception:
                                    break
                            continue

                        if not is_agent_speaking and not is_speaking and energy > (bg_energy * 18) and energy > 0.25:
                            self.memory.add(kind="conscious_trigger", text="Loud noise detected!", salience=0.9)

                        threshold = max(bg_energy * SPEECH_MULT, 0.003)

                        # Pi 4B CPU saver: skip neural Silero VAD during quiet
                        # background frames when not already mid-utterance.
                        is_speech = False
                        quiet_floor = max(bg_energy * 1.15, 0.0012)
                        if not is_speaking and not is_agent_speaking and energy < quiet_floor:
                            is_speech = False
                        elif _silero_vad_model is not None and _torch is not None:
                            try:
                                audio_tensor = _torch.from_numpy(data)
                                prob = _silero_vad_model(audio_tensor, SAMPLE_RATE).item()
                                req_conf = getattr(config, "BARGE_IN_VAD_CONFIDENCE", 0.70) if is_agent_speaking else getattr(config, "VAD_SPEECH_CONFIDENCE", 0.35)
                                is_speech = (prob >= req_conf)
                            except Exception:
                                gate = (bg_energy * getattr(config, "BARGE_IN_ENERGY_MULT", 3.5)) if is_agent_speaking else threshold
                                is_speech = (energy > gate)
                        else:
                            gate = (bg_energy * getattr(config, "BARGE_IN_ENERGY_MULT", 3.5)) if is_agent_speaking else threshold
                            is_speech = (energy > gate)

                        if is_agent_speaking and is_speech and barge_in:
                            barge_in_consec += 1
                            if barge_in_consec >= 4:
                                print("[audio] 🚨 User spoke over agent — stopping speech immediately!")
                                if self.interrupt_event:
                                    self.interrupt_event.set()
                                if self.speaking_event:
                                    self.speaking_event.clear()
                                is_agent_speaking = False
                                barge_in_consec = 0
                        else:
                            barge_in_consec = 0

                        if not is_speaking:
                            if not is_agent_speaking:
                                bg_energy = alpha * bg_energy + (1 - alpha) * energy
                                pre_buffer = np.concatenate((pre_buffer, data))
                                if len(pre_buffer) > pre_buffer_max:
                                    pre_buffer = pre_buffer[-pre_buffer_max:]

                        if is_speech:
                            if not is_speaking:
                                is_speaking = True
                                _set_listening(True)
                                speech_buffer = [pre_buffer] if len(pre_buffer) > 0 else []
                            speech_buffer.append(data)
                            silence_duration = 0.0
                        else:
                            if is_speaking:
                                speech_buffer.append(data)
                                silence_duration += (BLOCK_SIZE / SAMPLE_RATE)
                                if silence_duration >= SILENCE_TIMEOUT:
                                    is_speaking = False
                                    _set_listening(False)
                                    full_audio = np.concatenate(speech_buffer)
                                    # Trim excess trailing silence (keep 0.12s pad) so WAV
                                    # upload to cloud STT is smaller and faster.
                                    trim_tail = max(0, int((silence_duration - 0.12) * SAMPLE_RATE))
                                    if trim_tail > 0 and len(full_audio) > trim_tail + int(0.2 * SAMPLE_RATE):
                                        full_audio = full_audio[:-trim_tail]
                                    dur = len(full_audio) / SAMPLE_RATE
                                    speech_buffer = []

                                    if dur >= MIN_SPEECH_DURATION:
                                        # Seamless LISTENING -> THINKING handoff right as the
                                        # user stops talking (no dead IDLE gap during STT!).
                                        try:
                                            internal_state.set_thinking(True)
                                            from src.ui.server import broadcast_state_threadsafe as _bcast
                                            _bcast()
                                        except Exception:
                                            pass
                                        text = transcribe_audio(full_audio, self.local_whisper)
                                        if (not text and self.local_whisper is None
                                                and not self._local_whisper_tried):
                                            # Cloud STT failed/unconfigured: load
                                            # local Whisper once, then retry.
                                            self._load_local_whisper()
                                            if self.local_whisper is not None:
                                                text = transcribe_local(full_audio, self.local_whisper)
                                        # Discard frames buffered while STT ran so
                                        # the loop resumes cleanly on live audio.
                                        while not q.empty():
                                            try:
                                                q.get_nowait()
                                            except Exception:
                                                break
                                        if text:
                                            print(f"[audio] heard: '{text}'")
                                            from src.ui import events as _events
                                            internal_state.set_user_speech(text)
                                            self.memory.add(kind="speech", text=text, counts_as_activity=True)
                                            internal_state.speech_ready_event.set()
                                            _events.post("heard", text)
                                        else:
                                            # Noise / empty audio: exit THINKING cleanly.
                                            try:
                                                internal_state.set_thinking(False)
                                                from src.ui.server import broadcast_state_threadsafe as _bcast
                                                _bcast()
                                            except Exception:
                                                pass
                                    pre_buffer = np.zeros(0, dtype=np.float32)
            except Exception as e:
                config.log_debug(f"[audio] stream error (retrying in 2s): {e}")
                if is_speaking:
                    is_speaking = False
                    _set_listening(False)
                self.stop_event.wait(2.0)



def run_audio(memory, stop_event, speaking_event=None, interrupt_event=None) -> None:
    pipeline = AudioPipeline(memory, stop_event, speaking_event, interrupt_event)
    pipeline.run()
