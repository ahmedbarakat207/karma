
import os
import random
import signal
import sys
import threading
import time
import warnings

warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from src.config import SilenceStderrFD

with SilenceStderrFD():
    from src import config
    from src.audio.pipeline import run_audio
    from src.cognition.engine import create_engine, create_switchable_engine
    from src.cognition.interaction import run_interaction_response
    from src.cognition.think import think_immediately, think_quietly
    from src.hardware.drive import drive_base
    from src.memory.consolidation import consolidate, run_idle_watcher
    from src.memory.store import MemoryStore
    from src.memory.working import WorkingMemory
    from src.navigation.explorer import run_explorer
    from src.speech.tts import TTSEngine
    from src.state import internal_state
    from src.vision.pipeline import run_vision


def _resolve_embedder(embedder):
    """Accept either a SentenceTransformer instance or a [embedder] box."""
    if isinstance(embedder, list):
        return embedder[0] if embedder else None
    return embedder


def cognition_loop(memory, engine, stop_event, tts, store, embedder, speaking_event):
    config.log_debug("[main] Cognition loop started.")
    last_quiet = 0.0
    while not stop_event.is_set():
        try:
            emb = _resolve_embedder(embedder)
            state = memory.consciousness
            busy_voice = bool(
                (speaking_event and speaking_event.is_set())
                or getattr(internal_state, "is_playing_audio", False)
                or getattr(internal_state, "is_user_speaking", False)
                or memory.is_user_speaking()
            )
            if memory.unhandled_speech(0):
                internal_state.speech_ready_event.clear()
                run_interaction_response(memory, engine, tts, store=store, embedder=emb)
            elif not busy_voice and state.prediction_error > 0.7:
                think_immediately(memory, engine, tts, store, emb, urgency="HIGH", speaking_event=speaking_event)
            else:
                # Instant (<1ms) wakeup as soon as STT posts a transcript;
                # otherwise idle-sleep cleanly at 0.15s intervals.
                if internal_state.speech_ready_event.wait(timeout=0.15):
                    internal_state.speech_ready_event.clear()
                    continue
                if stop_event.is_set():
                    break
                now_t = time.time()
                since_spoken = now_t - float(getattr(internal_state, "last_audio_played_time", 0.0) or 0.0)
                since_heard = now_t - float(getattr(internal_state, "last_user_speech_time", 0.0) or 0.0)
                if (not busy_voice
                        and not getattr(internal_state, "is_thinking", False)
                        and since_spoken >= 45.0
                        and since_heard >= 45.0
                        and (now_t - last_quiet) >= 60.0
                        and random.random() < 0.02):
                    last_quiet = now_t
                    think_quietly(memory, engine, store, emb)
        except Exception as e:
            config.log_debug(f"[main] cognition loop error: {e}")
            try:
                internal_state.set_thinking(False)
            except Exception:
                pass
            time.sleep(0.5)


def _warm_cloud_clients(engine, tts) -> None:
    """Pre-import the Gemini SDK and open its clients in the background.

    Importing ``google.genai`` costs ~2-3s on a Pi 4 the first time. Doing it
    on the first user utterance adds that to the first reply; warming it here
    means the very first turn is already cloud-fast. Failures are non-fatal.
    """
    try:
        from src.audio.pipeline import _gemini_stt_available, _get_gemini_stt_client
        if _gemini_stt_available():
            _get_gemini_stt_client()
    except Exception as e:
        config.log_debug(f"[main] Gemini STT warmup note: {e}")
    try:
        if tts is not None and getattr(tts, "_gemini_tts_available", lambda: False)():
            tts._get_gemini_tts_client()
    except Exception as e:
        config.log_debug(f"[main] Gemini TTS warmup note: {e}")
    try:
        if engine is not None and hasattr(engine, "warmup_gemini"):
            engine.warmup_gemini()
    except Exception as e:
        config.log_debug(f"[main] Gemini LLM warmup note: {e}")


def main():
    config.apply_cli_args()

    try:
        import faulthandler
        faulthandler.enable()  # dump Python tracebacks on segfaults (exit 139s) into karma.log
    except Exception:
        pass

    from src.ui.server import apply_saved_overrides, load_persona_override
    applied = apply_saved_overrides()
    if applied:
        print(f"[main] restored settings: {', '.join(sorted(applied))}")
    if load_persona_override():
        print("[main] custom system prompt loaded from data/persona.json")

    stop_event = threading.Event()
    speaking_event = threading.Event()
    interrupt_event = threading.Event()
    consolidation_lock = threading.Lock()

    # Always run the face/kiosk WebSocket server so browser tabs (/face/) and
    # Electron kiosks both receive live state updates, even with --no-electron.
    try:
        from src.ui.server import start_ui_server
        start_ui_server(
            host=getattr(config, "UI_WS_HOST", "127.0.0.1"),
            port=getattr(config, "UI_WS_PORT", 8765)
        )
    except Exception as e:
        config.log_debug(f"[main] UI WS server init note: {e}")

    electron_proc = None
    if getattr(config, "USE_ELECTRON", True):
        try:
            ui_dir = os.path.join(config.BASE_DIR, "ui")
            if os.path.isdir(ui_dir):
                import shutil
                import subprocess
                # Reap stale face UIs from previous generations: every main.py
                # restart used to orphan its Electron, stacking fullscreen
                # windows that each burn ~30% CPU and starve the LLM.
                # (Bracket in pattern avoids matching our own command line.)
                try:
                    # Bracket trick on first char of basename avoids matching pkill's own cmdline.
                    abs_ui = os.path.abspath(ui_dir)
                    pat = f"app-path={abs_ui[:-1]}[{abs_ui[-1]}]" if abs_ui else "app-path=.*[/]ui"
                    subprocess.run(
                        ["pkill", "-f", pat],
                        capture_output=True, timeout=5,
                    )
                    time.sleep(0.5)
                except Exception as e:
                    config.log_debug(f"[main] stale UI reap note: {e}")
                electron_bin = shutil.which("electron")
                local_node_bin = os.path.join(ui_dir, "node_modules", ".bin", "electron")
                cmd = None
                # --force-device-scale-factor=1 + --disable-pinch keep the
                # CSS zoomFactor (ui/main.js) as the single source of truth
                # for fitting — otherwise Chromium auto-scale crops the
                # console on 800x480 panels.
                _scale_flags = ["--force-device-scale-factor=1", "--disable-pinch"]
                if os.path.exists(local_node_bin):
                    cmd = [local_node_bin, ".", "--no-sandbox", "--kiosk"] + _scale_flags
                elif electron_bin:
                    cmd = [electron_bin, ".", "--no-sandbox", "--kiosk"] + _scale_flags
                elif shutil.which("chromium-browser"):
                    index_path = os.path.abspath(os.path.join(ui_dir, "index.html"))
                    cmd = ["chromium-browser", "--kiosk", "--noerrdialogs", "--disable-infobars", "--no-first-run", "--no-sandbox", "--disable-pinch", "--force-device-scale-factor=1", "--window-size=1024,600", f"file://{index_path}"]
                elif shutil.which("chromium"):
                    index_path = os.path.abspath(os.path.join(ui_dir, "index.html"))
                    cmd = ["chromium", "--kiosk", "--noerrdialogs", "--disable-infobars", "--no-first-run", "--no-sandbox", "--disable-pinch", "--force-device-scale-factor=1", "--window-size=1024,600", f"file://{index_path}"]
                elif shutil.which("npx"):
                    cmd = ["npx", "electron", ".", "--no-sandbox", "--kiosk"] + _scale_flags

                if cmd:
                    env = dict(os.environ)
                    env["KARMA_KIOSK"] = "1"
                    electron_proc = subprocess.Popen(
                        cmd,
                        cwd=ui_dir,
                        env=env,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL
                    )
        except Exception as e:
            config.log_debug(f"[main] UI server / electron init note: {e}")

    engine = None
    try:
        config.log_debug("[main] loading LLM engine...")
        engine = create_switchable_engine()
        try:
            config.log_debug(f"[main] LLM active: {engine.active_provider} "
                             f"({engine.active_model_name})")
        except Exception:
            pass
    except Exception as e:
        config.log_debug(f"[main] engine load note: {e}")

    # Load SentenceTransformer off the startup path (~36s on Pi 4B):
    # face, dashboard, mic, and Gemini cognition come online in ~2-3s,
    # and semantic memory/RAG activates as soon as the embedder finishes.
    embedder_box = [None]

    def _load_embedder_bg():
        try:
            embed_model_path = getattr(config, "EMBED_MODEL_PATH", config.EMBED_MODEL_NAME)
            config.log_debug(f"[main] loading semantic embedding model in background from {embed_model_path}...")
            with SilenceStderrFD():
                from sentence_transformers import SentenceTransformer
                emb = SentenceTransformer(embed_model_path)
            embedder_box[0] = emb
            try:
                from src.ui.server import set_runtime
                set_runtime(embedder=emb)
            except Exception:
                pass
            config.log_debug("[main] semantic embedding model ready.")
        except Exception as e:
            config.log_debug(f"[main] embedder load note: {e}")

    store = MemoryStore()
    memory = WorkingMemory()

    try:
        from src.ui.server import set_runtime, set_inject_memory
        set_runtime(store, None, engine=engine)
        set_inject_memory(memory)
    except Exception as e:
        config.log_debug(f"[main] dashboard runtime note: {e}")

    try:
        from src.ui.server import (
            dashboard_password,
            dashboard_password_generated,
            start_dashboard_server,
        )
        from src.ui import telemetry as _telemetry
        dash_host = getattr(config, "UI_DASH_HOST", "0.0.0.0")
        dash_port = int(getattr(config, "UI_DASH_PORT", 8080))
        if start_dashboard_server(host=dash_host, port=dash_port):
            net = _telemetry.net_info(dash_port)
            for ip in net["ips"]:
                print(f"[dash] dashboard: http://{ip}:{dash_port}")
            if not net["ips"]:
                print(f"[dash] dashboard on port {dash_port} (no LAN ip found yet)")
            if dashboard_password_generated():
                print(f"[dash] generated password: {dashboard_password()}")
                print("[dash] set KARMA_UI_PASSWORD to use your own")
            from src.ui import events as _events
            _events.post("system", f"dashboard up on port {dash_port}")
    except Exception as e:
        config.log_debug(f"[main] dashboard init note: {e}")

    tts = None
    try:
        config.log_debug("[main] loading TTS engine...")
        tts = TTSEngine(speaking_event=speaking_event, interrupt_event=interrupt_event)
        try:
            from src.ui.server import set_runtime
            set_runtime(tts=tts)
        except Exception:
            pass
    except Exception as e:
        config.log_debug(f"[main] TTS load note: {e}")

    # Warm the Gemini SDK/clients and semantic embedder off the startup path
    # so boot takes ~2-3s on Pi 4B and the very first turn is already cloud-fast.
    try:
        threading.Thread(target=_warm_cloud_clients, args=(engine, tts),
                         daemon=True, name="cloud_warmup").start()
        threading.Thread(target=_load_embedder_bg,
                         daemon=True, name="embedder_loader").start()
    except Exception:
        pass


    def do_sleep():
        if consolidation_lock.acquire(blocking=False):
            try:
                consolidate(memory, engine, _resolve_embedder(embedder_box), store, tts=tts)
            finally:
                consolidation_lock.release()

    def shutdown(signum=None, frame=None):
        if not stop_event.is_set():
            if getattr(config, "DEBUG", False):
                print("\n[main] shutting down Karma cleanly...")
            stop_event.set()
            interrupt_event.set()
            speaking_event.clear()
            time.sleep(0.3)

            try:
                drive_base.stop()
                drive_base.cleanup()
            except Exception:
                pass

            try:
                import sounddevice as _sd
                _sd.stop()
            except Exception:
                pass

            try:
                import cv2 as _cv2
                _cv2.destroyAllWindows()
            except Exception:
                pass

            if electron_proc:
                try:
                    electron_proc.terminate()
                except Exception:
                    pass

            try:
                from src.ui.server import stop_ui_server, stop_dashboard_server
                stop_ui_server()
                stop_dashboard_server()
            except Exception:
                pass

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    def listen_stdin():
        if not sys.stdin or not hasattr(sys.stdin, "isatty") or not sys.stdin.isatty():
            return
        try:
            for line in sys.stdin:
                cmd = line.strip().lower()
                if cmd in ("sleep", "sleep now"):
                    threading.Thread(target=do_sleep, daemon=True, name="manual_sleep").start()
                elif cmd in ("quit", "exit"):
                    shutdown()
                    break
                elif cmd in ("stop", "halt"):
                    try:
                        from src.navigation.explorer import explorer
                        explorer.stop()
                    except Exception:
                        pass
                elif cmd in ("explore", "wander"):
                    try:
                        from src.navigation.explorer import explorer
                        explorer.start_explore()
                    except Exception:
                        pass
                elif cmd in ("forward", "back", "left", "right"):
                    try:
                        fn = {"forward": drive_base.forward, "back": drive_base.backward,
                              "left": drive_base.turn_left, "right": drive_base.turn_right}[cmd]
                        threading.Thread(target=fn, kwargs={"duration": 1.0},
                                         daemon=True, name="manual_drive").start()
                    except Exception:
                        pass
        except Exception:
            pass

    def _audio_entry():
        try:
            from src.audio.gemini_live import gemini_live_available, run_gemini_live_audio
            if gemini_live_available():
                handled = run_gemini_live_audio(
                    memory, stop_event, speaking_event, interrupt_event, tts=tts
                )
                if handled or stop_event.is_set():
                    return
        except Exception as le:
            config.log_debug(f"[main] Gemini Live fallback note: {le}")
        run_audio(memory, stop_event, speaking_event, interrupt_event)

    threads = [
        threading.Thread(target=_audio_entry, daemon=True, name="audio_streamer"),
        threading.Thread(target=cognition_loop,
                         args=(memory, engine, stop_event, tts, store, embedder_box, speaking_event),
                         daemon=True, name="cognition"),
        threading.Thread(target=run_idle_watcher, args=(memory, stop_event, do_sleep),
                         daemon=True, name="idle_watcher"),
        threading.Thread(target=run_explorer, args=(memory, stop_event, drive_base, internal_state),
                         daemon=True, name="explorer"),
        threading.Thread(target=listen_stdin, daemon=True, name="stdin_listener"),
    ]

    for t in threads:
        t.start()

    try:
        from src.audio.gemini_live import gemini_live_available as _live_avail
        _live_on = _live_avail()
    except Exception:
        _live_on = False
    try:
        _prov = getattr(engine, "active_provider", None) if engine is not None else None
        _name = getattr(engine, "active_model_name", "") if engine is not None else ""
    except Exception:
        _prov, _name = None, ""
    if _live_on:
        cloud_note = f" [Gemini Live: {getattr(config, 'GEMINI_LIVE_MODEL', 'gemini-3.1-flash-live-preview')}]"
    elif _prov in ("gemini", "groq"):
        cloud_note = f" [{_prov.capitalize()}: {_name}]"
    else:
        cloud_note = ""
    print(f"Karma running{cloud_note}. Press Ctrl+D to exit.")

    while not stop_event.is_set():
        try:
            run_vision(memory, stop_event, speaking_event)
        except (KeyboardInterrupt, SystemExit):
            break
        except Exception as e:
            config.log_debug(f"[main] vision loop caught: {e}")
        if not stop_event.is_set():
            time.sleep(0.5)

    shutdown()
    for t in threads:
        t.join(timeout=2.0)


if __name__ == "__main__":
    main()

