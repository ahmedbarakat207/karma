"""Real-time native audio-to-audio voice loop using Google Gemini Live API.

Streams 16 kHz mono PCM from the microphone directly into Gemini Live
(``gemini-3.1-flash-live-preview``) and streams 24 kHz mono PCM native voice
audio straight back to the speakers — achieving ~0.4-0.8s response latency
with authentic Egyptian Arabic & English speech, real-time 25 Hz lip-sync,
and near-zero Raspberry Pi 4B CPU load.

Falls back cleanly to the classic AudioPipeline (STT -> LLM -> TTS) whenever
``GEMINI_LIVE_ENABLED`` is disabled, no API key is configured, or the Live
endpoint is unreachable.
"""

import asyncio
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, List, Optional

import numpy as np
import sounddevice as sd

from src import config
from src.state import internal_state

IN_SAMPLE_RATE = 16000
IN_BLOCK_SIZE = 512          # 32 ms frames @ 16 kHz
OUT_SAMPLE_RATE = 24000
OUT_FRAME_BYTES = 1920       # 40 ms @ 24 kHz mono int16 (25 Hz lip-sync)

_LIVE_FALLBACK_MODELS = (
    "gemini-3.1-flash-live-preview",
    "gemini-2.5-flash-native-audio-latest",
)


def gemini_live_available() -> bool:
    """True when Gemini Live real-time voice mode is enabled and keyed."""
    if not getattr(config, "GEMINI_LIVE_ENABLED", True):
        return False
    if not getattr(config, "USE_GEMINI", True):
        return False
    key = (os.environ.get("GEMINI_API_KEY", "")
           or os.environ.get("GOOGLE_API_KEY", "")).strip()
    if not key:
        return False
    try:
        from google import genai  # noqa: F401
        return True
    except Exception:
        return False


def _bcast_state() -> None:
    try:
        from src.ui.server import broadcast_state_threadsafe
        broadcast_state_threadsafe()
    except Exception:
        pass


def _bcast_mouth(level: float) -> None:
    try:
        from src.ui.server import broadcast_mouth_threadsafe
        broadcast_mouth_threadsafe(level)
    except Exception:
        pass


class _LiveAudioPlayer:
    """Low-latency streaming 24 kHz mono int16 PCM player with 25 Hz RMS lip-sync.

    - macOS: ``sounddevice.RawOutputStream`` @ 24 kHz mono int16 (native CoreAudio).
    - Linux / Raspberry Pi 4B: streams raw PCM into ``paplay`` (non-HDMI sink)
      or ``aplay`` (non-HDMI ALSA device) so HDMI never blanks the 7" LCD,
      falling back to non-HDMI ``sounddevice``.
    """

    def __init__(self, tts: Optional[Any] = None,
                 speaking_event: Optional[threading.Event] = None,
                 interrupt_event: Optional[threading.Event] = None):
        self._tts = tts
        self._speaking_event = speaking_event
        self._interrupt_event = interrupt_event
        self._q: "queue.Queue[Optional[bytes]]" = queue.Queue(maxsize=256)
        self._stop = threading.Event()
        self._active = threading.Event()
        self._last_end_time: float = 0.0
        self._proc: Optional[subprocess.Popen] = None
        self._sd_stream: Optional[Any] = None
        self._proc_lock = threading.Lock()
        self._peak_rms: float = 0.12
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="gemini_live_player"
        )
        self._thread.start()

    def is_active(self) -> bool:
        return self._active.is_set() or (not self._q.empty())

    @property
    def last_end_time(self) -> float:
        return self._last_end_time

    def enqueue(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes or self._stop.is_set():
            return
        # Slice into 40 ms chunks (1920 bytes) so lip-sync updates smoothly at 25 Hz
        # and barge-in interruption responds within 40 ms.
        for i in range(0, len(pcm_bytes), OUT_FRAME_BYTES):
            chunk = pcm_bytes[i: i + OUT_FRAME_BYTES]
            if not chunk:
                continue
            try:
                self._q.put(chunk, timeout=1.0)
            except queue.Full:
                break

    def mark_turn_end(self) -> None:
        try:
            self._q.put(b"", timeout=0.5)
        except Exception:
            pass

    def flush(self) -> None:
        """Immediately stop current audio playback (barge-in / shutdown)."""
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except Exception:
                break
        with self._proc_lock:
            self._close_backend_locked()
        self._finish_speaking_state()

    def close(self) -> None:
        self._stop.set()
        self.flush()
        try:
            self._q.put_nowait(None)
        except Exception:
            pass
        self._thread.join(timeout=1.5)

    def _finish_speaking_state(self) -> None:
        was = self._active.is_set()
        self._active.clear()
        self._last_end_time = time.time()
        internal_state.set_mouth_open(0.0)
        internal_state.set_playing_audio(False)
        if self._speaking_event:
            self._speaking_event.clear()
        if was:
            _bcast_mouth(0.0)
            _bcast_state()

    def _open_backend_locked(self) -> bool:
        if self._proc is not None or self._sd_stream is not None:
            return True

        # Linux / Raspberry Pi 4B: prefer paplay/aplay on verified non-HDMI sink
        # so HDMI clock never re-syncs (which blanks the 7" LCD).
        if sys.platform.startswith("linux"):
            pulse_sink = None
            alsa_devs: List[str] = []
            if self._tts is not None:
                try:
                    pulse_sink = self._tts._find_best_pulse_sink()
                except Exception:
                    pulse_sink = None
                try:
                    alsa_devs = self._tts._find_best_alsa_devices()
                except Exception:
                    alsa_devs = []
            if pulse_sink and shutil.which("paplay"):
                try:
                    self._proc = subprocess.Popen(
                        [
                            "paplay", "--raw",
                            f"--rate={OUT_SAMPLE_RATE}",
                            "--channels=1", "--format=s16le",
                            "--device", pulse_sink,
                        ],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    return True
                except Exception as e:
                    config.log_debug(f"[live-audio] paplay open note: {e}")
                    self._proc = None
            if shutil.which("aplay"):
                devs = alsa_devs or (["default"] if getattr(config, "ALLOW_HDMI_AUDIO", False) else [])
                for dev in devs:
                    try:
                        cmd = [
                            "aplay", "-q", "-t", "raw",
                            "-r", str(OUT_SAMPLE_RATE), "-c", "1", "-f", "S16_LE",
                        ]
                        if dev != "default":
                            cmd += ["-D", dev]
                        self._proc = subprocess.Popen(
                            cmd,
                            stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                        return True
                    except Exception:
                        self._proc = None

        # macOS (native CoreAudio) or non-HDMI sounddevice fallback
        try:
            sd_dev = None
            if sys.platform.startswith("linux"):
                for idx, d in enumerate(sd.query_devices()):
                    if d.get("max_output_channels", 0) > 0:
                        n = d.get("name", "").lower()
                        if any(k in n for k in ("usb", "uac", "dac", "speaker", "headphone", "analog", "bcm2835")) and "hdmi" not in n:
                            sd_dev = idx
                            break
            self._sd_stream = sd.RawOutputStream(
                samplerate=OUT_SAMPLE_RATE,
                channels=1,
                dtype="int16",
                blocksize=OUT_FRAME_BYTES // 2,
                device=sd_dev,
            )
            self._sd_stream.start()
            return True
        except Exception as e:
            config.log_debug(f"[live-audio] sounddevice open note: {e}")
            self._sd_stream = None
            return False

    def _close_backend_locked(self) -> None:
        if self._proc is not None:
            proc = self._proc
            self._proc = None
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=0.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if self._sd_stream is not None:
            st = self._sd_stream
            self._sd_stream = None
            try:
                st.stop()
                st.close()
            except Exception:
                pass

    def _drain_backend_locked(self) -> None:
        """Let buffered playback finish cleanly at turn end without cutting off the tail."""
        if self._proc is not None:
            proc = self._proc
            self._proc = None
            try:
                if proc.stdin:
                    proc.stdin.flush()
                    proc.stdin.close()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
        # Keep sounddevice stream open for near-zero latency on the next turn;
        # pad 80ms silence so the speaker finishes cleanly without a click.
        if self._sd_stream is not None:
            try:
                self._sd_stream.write(bytes(OUT_FRAME_BYTES * 2))
            except Exception:
                self._close_backend_locked()

    def _update_lip_sync(self, chunk: bytes) -> None:
        if len(chunk) < 4:
            return
        # Ensure even byte count for int16 view
        usable = len(chunk) - (len(chunk) % 2)
        arr = np.frombuffer(chunk[:usable], dtype=np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(arr * arr))) if len(arr) else 0.0
        # Fast-attack, slow-decay adaptive gain so quiet & loud voices both animate naturally.
        self._peak_rms = max(rms, self._peak_rms * 0.992, 0.08)
        lvl = min(1.0, rms / self._peak_rms)
        if lvl < 0.08:
            lvl = 0.0
        internal_state.set_mouth_open(lvl)
        _bcast_mouth(lvl)

    def _run(self) -> None:
        idle_ticks = 0
        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.08)
            except queue.Empty:
                if self._active.is_set():
                    idle_ticks += 1
                    # If no audio arrives for 0.8s after a stream hiccup, close out cleanly.
                    if idle_ticks >= 10:
                        with self._proc_lock:
                            self._drain_backend_locked()
                        self._finish_speaking_state()
                        idle_ticks = 0
                continue

            if item is None:
                break

            if item == b"":
                # Clean end-of-turn sentinel
                with self._proc_lock:
                    self._drain_backend_locked()
                self._finish_speaking_state()
                idle_ticks = 0
                continue

            idle_ticks = 0
            if self._interrupt_event and self._interrupt_event.is_set():
                self.flush()
                continue

            if not self._active.is_set():
                self._active.set()
                internal_state.set_thinking(False)
                internal_state.set_playing_audio(True)
                if self._speaking_event:
                    self._speaking_event.set()
                _bcast_state()

            self._update_lip_sync(item)
            with self._proc_lock:
                if not self._open_backend_locked():
                    continue
                try:
                    if self._proc is not None and self._proc.stdin is not None:
                        self._proc.stdin.write(item)
                        self._proc.stdin.flush()
                    elif self._sd_stream is not None:
                        self._sd_stream.write(item)
                except Exception as e:
                    config.log_debug(f"[live-audio] write note: {e}")
                    self._close_backend_locked()

        with self._proc_lock:
            self._close_backend_locked()
        self._finish_speaking_state()


def _build_live_system_instruction(memory) -> str:
    """Build Karma's bilingual spoken persona + recent memory context for Live sessions."""
    from src.cognition.interaction import active_base_prompt

    parts = [
        active_base_prompt(),
        (
            "\nVOICE CONVERSATION RULES:\n"
            "- You are speaking live out loud right now in real time.\n"
            "- Match the user's language automatically:\n"
            "  * If the user speaks Arabic, reply in authentic, warm, witty Cairo Egyptian Arabic (عامية مصرية).\n"
            "  * If the user speaks English, reply in casual, natural spoken English.\n"
            "- Keep every reply short and punchy (1-2 brief sentences) so conversation feels fast and human.\n"
            "- Never read out stage directions, markdown, or emojis."
        ),
    ]
    try:
        mood = getattr(internal_state, "mood", "playful")
        parts.append(f"\nCurrent mood: {mood}.")
    except Exception:
        pass
    try:
        turns = memory.get_conversation_turns(n=4)
        if turns:
            hist_lines = []
            for item in turns[-6:]:
                if isinstance(item, dict):
                    role = item.get("role", "")
                    txt = item.get("content", "")
                elif isinstance(item, (tuple, list)) and len(item) >= 2:
                    role, txt = item[0], item[1]
                else:
                    continue
                if txt:
                    who = "User" if role == "user" else "Karma"
                    hist_lines.append(f"{who}: {txt}")
            if hist_lines:
                parts.append("\nRecent conversation:\n" + "\n".join(hist_lines))
    except Exception:
        pass
    return "\n".join(parts)


def run_gemini_live_audio(memory, stop_event: threading.Event,
                          speaking_event: Optional[threading.Event] = None,
                          interrupt_event: Optional[threading.Event] = None,
                          tts: Optional[Any] = None) -> bool:
    """Run Karma's real-time Gemini Live voice loop until ``stop_event`` is set.

    Returns True if it ran normally until shutdown, or False if Live failed to
    connect repeatedly so the caller can fall back to the classic AudioPipeline.
    """
    if not gemini_live_available():
        return False

    from google import genai
    from google.genai import types
    from src.ui import events as _events

    api_key = (os.environ.get("GEMINI_API_KEY", "")
               or os.environ.get("GOOGLE_API_KEY", "")).strip()
    primary_model = (getattr(config, "GEMINI_LIVE_MODEL", "gemini-3.1-flash-live-preview")
                     or "gemini-3.1-flash-live-preview").strip()
    voice_name = (getattr(config, "GEMINI_LIVE_VOICE", "Puck") or "Puck").strip()
    models = [primary_model] + [m for m in _LIVE_FALLBACK_MODELS if m != primary_model]

    player = _LiveAudioPlayer(tts=tts, speaking_event=speaking_event, interrupt_event=interrupt_event)
    mic_q: "queue.Queue[bytes]" = queue.Queue(maxsize=128)
    mic_stop = threading.Event()

    # Dedicated USB-resilient mic capture thread (never blocks asyncio loop).
    def _mic_capture() -> None:
        def _cb(indata, frames, time_info, status):
            raw = bytes(indata)
            try:
                mic_q.put_nowait(raw)
            except queue.Full:
                try:
                    mic_q.get_nowait()
                    mic_q.put_nowait(raw)
                except Exception:
                    pass

        while not stop_event.is_set() and not mic_stop.is_set():
            try:
                with sd.RawInputStream(
                    samplerate=IN_SAMPLE_RATE,
                    channels=1,
                    dtype="int16",
                    blocksize=IN_BLOCK_SIZE,
                    callback=_cb,
                ):
                    config.log_debug(
                        f"[live] mic streaming @ {IN_SAMPLE_RATE} Hz "
                        f"(model={primary_model}, voice={voice_name}, "
                        f"barge_in={getattr(config, 'BARGE_IN_ENABLED', False)})"
                    )
                    while not stop_event.is_set() and not mic_stop.is_set():
                        time.sleep(0.1)
            except Exception as e:
                config.log_debug(f"[live] mic stream error (retrying in 2s): {e}")
                stop_event.wait(2.0)

    mic_thread = threading.Thread(target=_mic_capture, daemon=True, name="gemini_live_mic")
    mic_thread.start()

    consecutive_failures = 0
    model_idx = 0
    ran_any_session = False

    async def _run_session(model_name: str) -> None:
        nonlocal ran_any_session, consecutive_failures
        client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        sys_inst = _build_live_system_instruction(memory)
        live_cfg = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
                )
            ),
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(
                    end_of_speech_sensitivity=types.EndSensitivity.END_SENSITIVITY_HIGH,
                    silence_duration_ms=350,
                )
            ),
            system_instruction=types.Content(parts=[types.Part(text=sys_inst)]),
        )

        async with client.aio.live.connect(model=model_name, config=live_cfg) as session:
            ran_any_session = True
            consecutive_failures = 0
            print(f"[live] Gemini Live connected ({model_name}, voice={voice_name}) — instant voice ready!")

            session_done = asyncio.Event()
            turn_in_tx: List[str] = []
            turn_out_tx: List[str] = []
            last_user_text = [""]

            async def _sender() -> None:
                bg_energy = 0.0025
                alpha = 0.95
                speech_mult = 2.4
                silence_timeout = float(getattr(config, "VAD_SILENCE_TIMEOUT", 0.38))
                pre_max = 8  # 8 * 32ms = 256ms pre-speech buffer
                pre_buf: List[bytes] = []
                in_speech = False
                speech_s = 0.0
                silence_s = 0.0
                thinking_since = 0.0
                was_playing = False

                while not stop_event.is_set() and not session_done.is_set():
                    try:
                        pcm = await asyncio.to_thread(mic_q.get, True, 0.1)
                    except queue.Empty:
                        if thinking_since and (time.time() - thinking_since) > 8.0 and not player.is_active():
                            thinking_since = 0.0
                            internal_state.set_thinking(False)
                            _bcast_state()
                        continue

                    now = time.time()
                    if thinking_since and (player.is_active() or not getattr(internal_state, "is_thinking", False)):
                        thinking_since = 0.0
                    elif thinking_since and (now - thinking_since) > 8.0 and not player.is_active():
                        thinking_since = 0.0
                        internal_state.set_thinking(False)
                        _bcast_state()

                    barge_in = bool(getattr(config, "BARGE_IN_ENABLED", False))
                    agent_busy = (
                        player.is_active()
                        or bool(speaking_event and speaking_event.is_set())
                        or (now - player.last_end_time) < 0.65
                    )

                    if agent_busy and not barge_in:
                        was_playing = True
                        if in_speech:
                            in_speech = False
                            speech_s = 0.0
                            internal_state.set_user_speaking(False)
                            memory.set_user_speaking(False)
                            _bcast_state()
                        pre_buf.clear()
                        silence_s = 0.0
                        continue

                    if was_playing and not agent_busy:
                        # Drain buffered room echo right after Karma stops speaking.
                        was_playing = False
                        pre_buf.clear()
                        while not mic_q.empty():
                            try:
                                mic_q.get_nowait()
                            except Exception:
                                break
                        continue

                    arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
                    energy = float(np.abs(arr).mean()) if len(arr) else 0.0
                    threshold = max(bg_energy * speech_mult, 0.004)
                    is_speech = energy > threshold

                    if not in_speech:
                        bg_energy = alpha * bg_energy + (1.0 - alpha) * energy
                        pre_buf.append(pcm)
                        if len(pre_buf) > pre_max:
                            pre_buf.pop(0)
                        if is_speech:
                            in_speech = True
                            speech_s = IN_BLOCK_SIZE / IN_SAMPLE_RATE
                            silence_s = 0.0
                            internal_state.set_user_speaking(True)
                            internal_state.clear_karma_speech()
                            memory.set_user_speaking(True)
                            _bcast_state()
                            # Flush pre-speech buffer so the opening syllable isn't clipped.
                            for pre_chunk in pre_buf:
                                await session.send_realtime_input(
                                    audio=types.Blob(data=pre_chunk, mime_type="audio/pcm;rate=16000")
                                )
                            pre_buf.clear()
                    else:
                        await session.send_realtime_input(
                            audio=types.Blob(data=pcm, mime_type="audio/pcm;rate=16000")
                        )
                        if is_speech:
                            speech_s += (IN_BLOCK_SIZE / IN_SAMPLE_RATE)
                            silence_s = 0.0
                        else:
                            silence_s += (IN_BLOCK_SIZE / IN_SAMPLE_RATE)
                            if silence_s >= silence_timeout:
                                in_speech = False
                                silence_s = 0.0
                                min_dur = float(getattr(config, "MIN_SPEECH_DURATION", 0.20))
                                internal_state.set_user_speaking(False)
                                memory.set_user_speaking(False)
                                if speech_s >= min_dur:
                                    internal_state.set_thinking(True)
                                    thinking_since = time.time()
                                    _bcast_state()
                                    await session.send_realtime_input(audio_stream_end=True)
                                else:
                                    _bcast_state()
                                speech_s = 0.0

            async def _receiver() -> None:
                # Note: google-genai's session.receive() generator yields until
                # each turn_complete and then returns, so loop across turns on
                # the same persistent WebSocket connection.
                while not stop_event.is_set() and not session_done.is_set():
                    got_any = False
                    async for msg in session.receive():
                        got_any = True
                        if stop_event.is_set():
                            break
                        sc = getattr(msg, "server_content", None)
                        if sc is None:
                            continue

                        if getattr(sc, "interrupted", False):
                            player.flush()
                            turn_out_tx.clear()
                            continue

                        in_t = getattr(sc, "input_transcription", None)
                        if in_t and getattr(in_t, "text", None):
                            turn_in_tx.append(in_t.text)

                        out_t = getattr(sc, "output_transcription", None)
                        if out_t and getattr(out_t, "text", None):
                            turn_out_tx.append(out_t.text)
                            live_sub = "".join(turn_out_tx).strip()
                            if live_sub:
                                internal_state.set_karma_speech(live_sub)
                                _bcast_state()

                        model_turn = getattr(sc, "model_turn", None)
                        if model_turn and getattr(model_turn, "parts", None):
                            for p in model_turn.parts:
                                inline = getattr(p, "inline_data", None)
                                if inline and getattr(inline, "data", None):
                                    player.enqueue(bytes(inline.data))

                        if getattr(sc, "turn_complete", False):
                            player.mark_turn_end()
                            heard = "".join(turn_in_tx).strip()
                            replied = "".join(turn_out_tx).strip()
                            turn_in_tx.clear()
                            turn_out_tx.clear()
                            if heard:
                                last_user_text[0] = heard
                                print(f"[live] heard: '{heard}'")
                                internal_state.set_user_speech(heard)
                                _events.post("heard", heard)
                            if replied:
                                print(f"[reply] ({internal_state.mood}) {replied}")
                                internal_state.set_karma_speech(replied)
                                _events.post("reply", replied, {"mood": internal_state.mood})
                                memory.add(kind="reply", text=replied, counts_as_activity=True)
                                if last_user_text[0]:
                                    memory.add_conversation(last_user_text[0], replied)
                            if not player.is_active():
                                internal_state.set_thinking(False)
                                _bcast_state()
                    if not got_any:
                        # Underlying WebSocket closed cleanly — exit to reconnect.
                        break

            sender_task = asyncio.create_task(_sender())
            receiver_task = asyncio.create_task(_receiver())
            try:
                done, pending = await asyncio.wait(
                    {sender_task, receiver_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                session_done.set()
                for task in pending:
                    task.cancel()
                for task in done:
                    exc = task.exception()
                    if exc is not None:
                        raise exc
            finally:
                session_done.set()
                for task in (sender_task, receiver_task):
                    if not task.done():
                        task.cancel()

    try:
        while not stop_event.is_set():
            model_name = models[model_idx % len(models)]
            try:
                asyncio.run(_run_session(model_name))
            except Exception as e:
                consecutive_failures += 1
                config.log_debug(
                    f"[live] session note ({model_name}, fail #{consecutive_failures}): "
                    f"{type(e).__name__}: {str(e)[:160]}"
                )
                internal_state.set_thinking(False)
                internal_state.set_user_speaking(False)
                _bcast_state()
                model_idx += 1
                if not ran_any_session and consecutive_failures >= len(models) * 2:
                    print("[live] Gemini Live unavailable — falling back to standard STT/LLM/TTS pipeline.")
                    return False
                stop_event.wait(min(5.0, 1.0 + consecutive_failures))
            else:
                if not stop_event.is_set():
                    # Clean session timeout (~10m limit): reconnect seamlessly.
                    config.log_debug("[live] session closed cleanly — reconnecting...")
                    stop_event.wait(0.5)
    finally:
        mic_stop.set()
        player.close()
        mic_thread.join(timeout=1.5)

    return True
