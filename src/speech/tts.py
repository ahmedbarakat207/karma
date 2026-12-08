#!/usr/bin/env python3
import io
import os
import re
import sys
import threading
import time
import zipfile
from typing import Optional, List, Dict, Any, Tuple
import numpy as np
import sounddevice as sd

from src import config
from src.state import internal_state
from src.speech.arabic_g2p import is_arabic, ArabicG2P, EXTRA_SYMBOLS, clean_phonemes


def _ensure_num2words() -> None:
    """Ensure num2words is available in sys.modules so Kokoro/Misaki never crash on import.

    Kokoro and Misaki depend on num2words for English G2P normalization.
    If num2words is not installed in the python environment, provide a built-in
    fallback implementation so TTS never crashes with ModuleNotFoundError.
    """
    try:
        import num2words  # noqa: F401
    except ImportError:
        import types
        import importlib.machinery

        def _fallback_num2words(n, to="cardinal", **kwargs):
            try:
                num = float(n) if "." in str(n) else int(n)
            except Exception:
                return str(n)

            ONES = [
                "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
                "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
                "seventeen", "eighteen", "nineteen"
            ]
            TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
            ORDINALS = {
                0: "zeroth", 1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
                6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
                11: "eleventh", 12: "twelfth", 13: "thirteenth", 14: "fourteenth",
                15: "fifteenth", 16: "sixteenth", 17: "seventeenth", 18: "eighteenth",
                19: "nineteenth", 20: "twentieth", 30: "thirtieth", 40: "fortieth",
                50: "fiftieth", 60: "sixtieth", 70: "seventieth", 80: "eightieth", 90: "ninetieth"
            }

            def _int_to_cardinal(val: int) -> str:
                if val < 0:
                    return "minus " + _int_to_cardinal(-val)
                if val < 20:
                    return ONES[val]
                if val < 100:
                    rem = val % 10
                    return TENS[val // 10] + (("-" + ONES[rem]) if rem else "")
                if val < 1000:
                    rem = val % 100
                    return ONES[val // 100] + " hundred" + ((" " + _int_to_cardinal(rem)) if rem else "")
                if val < 1000000:
                    thousands = val // 1000
                    rem = val % 1000
                    return _int_to_cardinal(thousands) + " thousand" + ((" " + _int_to_cardinal(rem)) if rem else "")
                if val < 1000000000:
                    millions = val // 1000000
                    rem = val % 1000000
                    return _int_to_cardinal(millions) + " million" + ((" " + _int_to_cardinal(rem)) if rem else "")
                return str(val)

            if isinstance(num, float):
                int_part = int(num)
                dec_part = str(num).split(".")[1]
                dec_words = " ".join(ONES[int(d)] for d in dec_part if d.isdigit())
                return f"{_int_to_cardinal(int_part)} point {dec_words}"

            val = int(num)
            if to == "year" and 1000 <= val <= 2999:
                century = val // 100
                rest = val % 100
                if rest == 0:
                    return f"{_int_to_cardinal(century)} hundred"
                elif rest < 10:
                    return f"{_int_to_cardinal(century)} oh {ONES[rest]}"
                else:
                    return f"{_int_to_cardinal(century)} {_int_to_cardinal(rest)}"

            cardinal = _int_to_cardinal(val)
            if to == "ordinal":
                if val in ORDINALS:
                    return ORDINALS[val]
                if val % 100 in ORDINALS:
                    base = _int_to_cardinal(val - (val % 100))
                    return f"{base} {ORDINALS[val % 100]}"
                if val % 10 in ORDINALS and val % 10 != 0:
                    base = _int_to_cardinal(val - (val % 10))
                    return f"{base}-{ORDINALS[val % 10]}"
                return cardinal + "th"

            return cardinal

        mod = types.ModuleType("num2words")
        mod.num2words = _fallback_num2words
        mod.__spec__ = importlib.machinery.ModuleSpec("num2words", None)
        mod.__file__ = "<fallback_num2words>"
        sys.modules["num2words"] = mod


_ensure_num2words()


def clean_for_speech(text: str) -> str:
    """Clean text for speech synthesis while preserving English and Arabic script and punctuation."""
    if not text:
        return ""

    text = re.sub(r"\*.*?\*", "", text)
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"\(.*?\)", "", text)
    # Preserve alphanumeric, English, Arabic unicode range, diacritics, and both English/Arabic punctuation
    text = re.sub(r"[^\w\s.,!?'\-،؟\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def set_system_volume_max() -> None:
    """Automatically unmute and set ALSA, PulseAudio, and PipeWire volume to 100% across all cards and controls."""
    if not sys.platform.startswith("linux"):
        return
    import shutil
    import subprocess

    # 1. ALSA mixer controls
    if shutil.which("amixer"):
        controls = ["Headphone", "Headphones", "Master", "PCM", "Speaker", "Playback"]
        cards = ["Headphones", "0", "1", "2", "3", "Device"]
        for ctrl in controls:
            try:
                subprocess.run(["amixer", "sset", ctrl, "100%", "unmute"], capture_output=True, timeout=1)
            except Exception:
                pass
            for card in cards:
                try:
                    subprocess.run(["amixer", "-c", str(card), "sset", ctrl, "100%", "unmute"], capture_output=True, timeout=1)
                except Exception:
                    pass
        # Force Raspberry Pi bcm2835 audio routing to 3.5mm analog jack (numid=3 1)
        try:
            subprocess.run(["amixer", "cset", "numid=3", "1"], capture_output=True, timeout=1)
            subprocess.run(["amixer", "-c", "Headphones", "cset", "numid=3", "1"], capture_output=True, timeout=1)
        except Exception:
            pass

    # 2. PulseAudio controls (if PulseAudio daemon is running)
    if shutil.which("pactl"):
        try:
            res = subprocess.run(["pactl", "list", "sinks", "short"], capture_output=True, text=True, timeout=2)
            if res.returncode == 0:
                for line in res.stdout.splitlines():
                    parts = line.split()
                    if len(parts) >= 2:
                        sname = parts[1]
                        if "hdmi" in sname.lower():
                            subprocess.run(["pactl", "suspend-sink", sname, "1"], capture_output=True, timeout=1)
                            subprocess.run(["pactl", "set-sink-mute", sname, "1"], capture_output=True, timeout=1)
                        elif any(k in sname.lower() for k in ("usb", "uac", "dac", "speaker", "headphone", "analog", "bcm2835")):
                            subprocess.run(["pactl", "suspend-sink", sname, "0"], capture_output=True, timeout=1)
                            subprocess.run(["pactl", "set-default-sink", sname], capture_output=True, timeout=1)
                            subprocess.run(["pactl", "set-sink-mute", sname, "0"], capture_output=True, timeout=1)
                            subprocess.run(["pactl", "set-sink-volume", sname, "100%"], capture_output=True, timeout=1)
        except Exception:
            pass

    # 3. PipeWire controls (if PipeWire is running)
    if shutil.which("wpctl"):
        try:
            subprocess.run(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "0"], capture_output=True, timeout=1)
            subprocess.run(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", "1.0"], capture_output=True, timeout=1)
        except Exception:
            pass




def _compute_mouth_envelope(audio: np.ndarray, sample_rate: int = 24000, fps: int = 25) -> List[float]:
    """Compute a normalized [0.0..1.0] speech RMS envelope for real-time lip-sync."""
    if audio is None or len(audio) == 0:
        return []
    hop = max(1, int(sample_rate // max(1, fps)))
    n_frames = len(audio) // hop
    if n_frames <= 0:
        rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float32)))))
        return [min(1.0, rms * 3.5)]
    trimmed = audio[: n_frames * hop].reshape(n_frames, hop).astype(np.float32)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1))
    peak = float(np.percentile(rms, 92)) if len(rms) >= 4 else float(np.max(rms))
    scale = max(peak, 0.08)
    norm = np.clip(rms / scale, 0.0, 1.0)
    # Close mouth cleanly during quiet pauses between words/sentences.
    norm = np.where(norm < 0.09, 0.0, norm)
    return [round(float(v), 3) for v in norm]


def _normalize_audio(audio: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if audio is None or len(audio) == 0:
        return audio

    max_val = float(np.max(np.abs(audio)))
    if max_val > 0.01:
        audio = (audio / max_val) * 0.98

    fade_len = min(60, len(audio) // 4)
    if fade_len > 4:
        fade_in = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, fade_len, dtype=np.float32)))
        fade_out = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, fade_len, dtype=np.float32)))
        audio[:fade_len] *= fade_in
        audio[-fade_len:] *= fade_out

    return np.ascontiguousarray(audio, dtype=np.float32)


# Audio-device caches: pactl/aplay subprocess probes cost seconds per
# call on Pi — never run them more than once a minute. Reset on
# playback failure by the caller paths (they fall through to the next
# backend, and the 60s TTL re-probes soon enough for hotplug).
_PULSE_SINK_CACHE: Optional[str] = None
_PULSE_SINK_TS: float = 0.0
_ALSA_DEVS_CACHE: Optional[List[str]] = None
_ALSA_DEVS_TS: float = 0.0


def _groq_tts_block_path() -> str:
    """Disk location persisting the Groq TTS terms-block backoff deadline."""
    try:
        base = getattr(config, "BASE_DIR", None) or os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))
    except Exception:
        base = "."
    return os.path.join(base, "data", ".groq_tts_blocked_until")


def _read_groq_tts_blocked_until() -> float:
    """Return persisted backoff deadline (0.0 = no block)."""
    try:
        with open(_groq_tts_block_path(), "r") as f:
            return float((f.read() or "").strip() or 0.0)
    except Exception:
        return 0.0


def _write_groq_tts_blocked_until(ts: float) -> None:
    try:
        path = _groq_tts_block_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            f.write(str(float(ts)))
        os.replace(tmp, path)
    except Exception as e:
        config.log_debug(f"[speech] Groq TTS block persist note: {e}")


def _gemini_tts_cooldowns_path() -> str:
    try:
        base = getattr(config, "BASE_DIR", None) or os.path.dirname(
            os.path.dirname(os.path.abspath(__file__)))
    except Exception:
        base = "."
    return os.path.join(base, "data", ".gemini_tts_cooldowns.json")


def _read_gemini_tts_cooldowns() -> Dict[str, float]:
    try:
        import json
        with open(_gemini_tts_cooldowns_path(), "r") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
        now = time.time()
        return {str(k): float(v) for k, v in data.items() if float(v) > now}
    except Exception:
        return {}


def _write_gemini_tts_cooldowns(cooldowns: Dict[str, float]) -> None:
    try:
        import json
        path = _gemini_tts_cooldowns_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        now = time.time()
        live = {str(k): float(v) for k, v in cooldowns.items() if float(v) > now}
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(live, f)
        os.replace(tmp, path)
    except Exception as e:
        config.log_debug(f"[speech] Gemini TTS cooldown persist note: {e}")


class TTSEngine:
    """Bilingual Text-to-Speech engine supporting Kokoro-82M (English) and Nabra-82M (Arabic)

    Automatically routes sentences to the correct neural pipeline based on language detection.
    """

    def __init__(self, lang_code: str = config.TTS_LANG_CODE, voice: str = config.TTS_VOICE,
                 speaking_event: Optional[threading.Event] = None,
                 interrupt_event: Optional[threading.Event] = None):
        self.voice = voice
        self.lang_code = lang_code
        self.speaking_event = speaking_event
        self.interrupt_event = interrupt_event
        self._synth_lock = threading.Lock()
        self.onnx_session = None
        self.onnx_kokoro = None
        self._onnx_init_attempted = False
        self._voices_cache: Dict[str, np.ndarray] = {}
        # Piper (lightweight TTS) voices, lazy-loaded per voice id.
        self._piper_voices: Dict[str, Any] = {}
        self._piper_lock = threading.Lock()
        # Synth cache: repeated greetings skip synthesis entirely (28s saved).
        self._tts_cache: Dict[tuple, np.ndarray] = {}
        self._groq_tts_client = None
        self._groq_tts_client_key = ""
        self._groq_tts_warned = False
        self._gemini_tts_client = None
        self._gemini_tts_client_key = ""
        self._gemini_tts_model = None
        self._gemini_tts_cooldowns: Dict[str, float] = _read_gemini_tts_cooldowns()
        self._gemini_tts_warned = False
        # Terms-block backoff: once Groq returns model_terms_required, skip
        # cloud attempts for a while (each failed attempt costs ~1.5s of
        # network roundtrip before falling back to local anyway).
        # Pre-loaded from disk so a restart doesn't repay the penalty on
        # its first sentence.
        self._groq_tts_blocked_until = _read_groq_tts_blocked_until()

        # English pipeline (Kokoro-82M PyTorch) — lazy: only built if ONNX
        # fast path is unavailable or fails. Building KPipeline pulls torch
        # weights and runs a slow warmup, so never do it eagerly here.
        self.en_pipeline = None
        self._en_init_attempted = False
        self.pipeline = None  # for backward compatibility; set on lazy init

        # Arabic pipeline (Nabra-82M) - initialized lazily on first Arabic request
        self.ar_pipeline = None
        self.ar_voice = None
        self.ar_g2p = None
        self._ar_init_attempted = False

        model_path = getattr(config, "KOKORO_MODEL_PATH", "")
        voices_path = getattr(config, "KOKORO_VOICES_PATH", "")

        # When a cloud voice (Gemini/Groq) is configured, skip local model
        # startup entirely: the Pi pays no load time or RAM until a cloud
        # failure actually needs the offline fallback (both Piper and ONNX
        # load lazily on first use).
        cloud_tts = self._gemini_tts_available() or self._groq_tts_available()
        if str(getattr(config, "TTS_ENGINE", "kokoro")).lower() == "piper":
            # Piper is primary: skip the heavy Kokoro session build at
            # startup entirely (saves seconds + ~300MB RAM). It is still
            # built lazily via _ensure_onnx() if Piper ever falls back.
            # Preload the English Piper voice in the background so the
            # first reply doesn't pay the ~6s model load.
            if not cloud_tts:
                try:
                    threading.Thread(target=self._preload_piper, daemon=True,
                                     name="piper_preload").start()
                except Exception:
                    pass
        elif not cloud_tts:
            self._ensure_onnx(model_path, voices_path)

        try:
            threading.Thread(target=set_system_volume_max, daemon=True, name="auto_max_volume").start()
        except Exception:
            pass

        # No blocking warmup here: synthesis of even "warmup" costs 10-40s
        # of torch/ONNX inference on Pi CPUs and stalls the whole robot
        # startup (watchdog restarts). First real utterance warms the model.

    def _ensure_onnx_files(self, model_path: str, voices_path: str):
        """Download missing ONNX model/voices from correct upstreams. Returns (model_path, voices_path)."""
        import shutil
        import subprocess
        import urllib.request

        models_dir = getattr(config, "MODELS_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "models"))
        models_dir = os.path.abspath(models_dir)
        os.makedirs(models_dir, exist_ok=True)

        if not model_path:
            model_path = os.path.join(models_dir, "kokoro_q4.onnx")
        if not voices_path:
            voices_path = os.path.join(models_dir, "voices-v1.0.bin")

        if not os.path.exists(model_path):
            try:
                from huggingface_hub import hf_hub_download
                print(f"[speech] downloading Kokoro ONNX model (onnx-community/Kokoro-82M-v1.0-ONNX:onnx/model_q4.onnx)...")
                dl = hf_hub_download(repo_id="onnx-community/Kokoro-82M-v1.0-ONNX", filename="onnx/model_q4.onnx", local_dir=models_dir)
                # hf_hub_download places it under models_dir/onnx/; move to expected path
                if os.path.abspath(dl) != os.path.abspath(model_path):
                    os.makedirs(os.path.dirname(os.path.abspath(model_path)), exist_ok=True)
                    shutil.move(dl, model_path)
                print(f"[speech] ONNX model ready: {model_path}")
            except Exception as e:
                config.log_debug(f"[speech] ONNX model download note: {e}")

        if not os.path.exists(voices_path):
            url = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
            try:
                print(f"[speech] downloading Kokoro voices (~27MB)...")
                os.makedirs(os.path.dirname(os.path.abspath(voices_path)), exist_ok=True)
                tmp = voices_path + ".part"
                with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f)
                os.replace(tmp, voices_path)
                print(f"[speech] voices ready: {voices_path}")
            except Exception as e:
                # curl fallback (better retry/proxy handling on Pi)
                try:
                    if shutil.which("curl"):
                        subprocess.run(["curl", "-L", "--retry", "3", "-o", voices_path, url], check=True, timeout=300)
                    else:
                        raise e
                except Exception as e2:
                    config.log_debug(f"[speech] voices download note: {e2}")
        return model_path, voices_path

    def _ensure_onnx(self, model_path: str = "", voices_path: str = "") -> None:
        """Build the Kokoro ONNX session (idempotent).

        Called eagerly at init in kokoro mode, lazily on first fallback
        use in piper mode so startup never pays for an unused engine.
        """
        if self._onnx_init_attempted:
            return
        self._onnx_init_attempted = True
        model_path = model_path or getattr(config, "KOKORO_MODEL_PATH", "")
        voices_path = voices_path or getattr(config, "KOKORO_VOICES_PATH", "")

        # Auto-fetch the quantized ONNX voice files from their correct
        # upstream locations when USE_KOKORO_ONNX is on but files are absent.
        # (setup.sh previously pointed at hexgrad/Kokoro-82M filenames that
        # don't exist there, so Pi installs silently fell back to slow torch.)
        if getattr(config, "USE_KOKORO_ONNX", False):
            try:
                model_path, voices_path = self._ensure_onnx_files(model_path, voices_path)
            except Exception as e:
                config.log_debug(f"[speech] ONNX auto-download note: {e}")

        if getattr(config, "USE_KOKORO_ONNX", False) and model_path and os.path.exists(model_path) and voices_path and os.path.exists(voices_path):
            try:
                import onnxruntime as ort
                from kokoro_onnx import Kokoro
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = getattr(config, "TTS_THREADS", getattr(config, "N_THREADS", 4))
                opts.inter_op_num_threads = 1
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                session = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
                self.onnx_session = session
                try:
                    self.onnx_kokoro = Kokoro.from_session(session, voices_path)
                except Exception:
                    # Older kokoro-onnx without from_session: construct directly
                    # (builds a second session; still far faster than torch).
                    self.onnx_kokoro = Kokoro(model_path, voices_path)
                print(f"[speech] ONNX Kokoro ready ({os.path.basename(model_path)}, voice={self.voice})")
            except Exception as e:
                print(f"[speech] ONNX init note: {e}", file=sys.stderr)
                config.log_debug(f"[speech] ONNX init note: {e}")
                self.onnx_session = None
                self.onnx_kokoro = None
        elif getattr(config, "USE_KOKORO_ONNX", False):
            print(f"[speech] ONNX enabled but files missing ({model_path}, {voices_path}); using PyTorch fallback (slow).", file=sys.stderr)

    def _init_english_torch(self):
        """Lazy PyTorch KPipeline init (slow). Only used when ONNX is unavailable."""
        if self.en_pipeline is not None:
            return self.en_pipeline
        if self._en_init_attempted:
            return None
        self._en_init_attempted = True
        _ensure_num2words()
        try:
            from kokoro import KPipeline
            self.en_pipeline = KPipeline(lang_code=self.lang_code)
            self.pipeline = self.en_pipeline
            return self.en_pipeline
        except Exception as e:
            config.log_debug(f"[speech] Kokoro English pipeline init error: {e}")
            self.en_pipeline = None
            return None

    def _init_nabra(self) -> Optional[Any]:
        """Lazy-initialize Nabra-82M Arabic TTS pipeline."""
        if self.ar_pipeline is not None:
            return self.ar_pipeline
        if self._ar_init_attempted:
            return None

        self._ar_init_attempted = True
        try:
            import torch
            from huggingface_hub import hf_hub_download
            from kokoro import KModel, KPipeline
            from kokoro import pipeline as kpipeline_mod

            repo_id = getattr(config, "NABRA_REPO_ID", "oddadmix/Nabra-82M-v0.1")
            nabra_dir = getattr(config, "NABRA_MODEL_DIR", os.path.join(config.MODELS_DIR, "nabra"))
            os.makedirs(nabra_dir, exist_ok=True)

            cfg_file = os.path.join(nabra_dir, "config.json")
            model_file = os.path.join(nabra_dir, "kokoro_arabic.pth")
            voice_file = os.path.join(nabra_dir, "af_msa.pt")

            if not os.path.exists(cfg_file):
                config.log_debug(f"[speech] downloading Nabra config from {repo_id}...")
                cfg_file = hf_hub_download(repo_id=repo_id, filename="config.json", local_dir=nabra_dir)
            if not os.path.exists(model_file):
                config.log_debug(f"[speech] downloading Nabra model weights from {repo_id}...")
                model_file = hf_hub_download(repo_id=repo_id, filename="kokoro_arabic.pth", local_dir=nabra_dir)
            if not os.path.exists(voice_file):
                config.log_debug(f"[speech] downloading Nabra voice from {repo_id}...")
                voice_file = hf_hub_download(repo_id=repo_id, filename="af_msa.pt", local_dir=nabra_dir)

            kmodel = KModel(repo_id=repo_id, config=cfg_file, model=model_file, disable_complex=True).eval()
            kmodel.vocab.update(EXTRA_SYMBOLS)

            kpipeline_mod.LANG_CODES.setdefault("ar", "ar")
            pipeline = KPipeline(lang_code="ar", repo_id=repo_id, model=kmodel)
            _orig_g2p = pipeline.g2p

            def _nabra_g2p(t):
                ph, toks = _orig_g2p(t)
                return clean_phonemes(ph), toks

            pipeline.g2p = _nabra_g2p

            self.ar_voice = torch.load(voice_file, map_location="cpu", weights_only=True)
            self.ar_pipeline = pipeline
            self.ar_g2p = ArabicG2P(diacritize=False)
            config.log_debug("[speech] Nabra-82M Arabic TTS pipeline ready!")
            return self.ar_pipeline
        except Exception as e:
            config.log_debug(f"[speech] Nabra Arabic TTS init note: {e}")
            return None

    def _load_voice_tensor(self, voices_path: str, voice_name: str) -> Optional[np.ndarray]:
        if voice_name in self._voices_cache:
            return self._voices_cache[voice_name]
        try:
            with zipfile.ZipFile(voices_path, "r") as z:
                target_file = f"{voice_name}.npy"
                if target_file in z.namelist():
                    with z.open(target_file) as f:
                        arr = np.load(io.BytesIO(f.read()))
                        self._voices_cache[voice_name] = arr
                        return arr
        except Exception as e:
            config.log_debug(f"[speech] voice load error: {e}")
        return None

    @staticmethod
    def _piper_relpath(voice_id: str) -> str:
        """Map a voice id like en_US-lessac-medium to its repo subpath."""
        parts = voice_id.split("-")
        locale = parts[0] if len(parts) > 0 else "en_US"
        speaker = parts[1] if len(parts) > 1 else "lessac"
        quality = parts[2] if len(parts) > 2 else "medium"
        lang = locale.split("_")[0]
        return f"{lang}/{locale}/{speaker}/{quality}/{voice_id}"

    def _ensure_piper_files(self, voice_id: str) -> Tuple[str, str]:
        """Local (.onnx, .onnx.json) paths, downloading from HF if absent."""
        base = getattr(config, "PIPER_MODEL_DIR",
                       os.path.join(config.MODELS_DIR, "piper"))
        rel = self._piper_relpath(voice_id)
        model_path = os.path.join(base, rel + ".onnx")
        config_path = os.path.join(base, rel + ".onnx.json")
        if os.path.exists(model_path) and os.path.exists(config_path):
            return model_path, config_path
        try:
            from huggingface_hub import hf_hub_download
            repo_id = getattr(config, "PIPER_REPO_ID", "rhasspy/piper-voices")
            print(f"[speech] downloading Piper voice {voice_id}...")
            for suffix in (".onnx", ".onnx.json"):
                hf_hub_download(repo_id=repo_id, filename=rel + suffix,
                                local_dir=base)
            print(f"[speech] Piper voice ready: {voice_id}")
        except Exception as e:
            config.log_debug(f"[speech] Piper voice download note: {e}")
        return model_path, config_path

    def _init_piper(self, voice_id: str) -> Optional[Any]:
        """Lazy-load (and cache) a Piper voice. Thread-safe."""
        with self._piper_lock:
            if voice_id in self._piper_voices:
                return self._piper_voices[voice_id]
            try:
                from piper import PiperVoice
                model_path, config_path = self._ensure_piper_files(voice_id)
                if not (os.path.exists(model_path) and os.path.exists(config_path)):
                    return None
                t0 = time.time()
                voice = PiperVoice.load(model_path, config_path)
                self._piper_voices[voice_id] = voice
                config.log_debug(
                    f"[speech] Piper voice {voice_id} ready in {time.time()-t0:.1f}s")
                return voice
            except Exception as e:
                config.log_debug(f"[speech] Piper init note ({voice_id}): {e}")
                return None

    def _preload_piper(self) -> None:
        """Background warmup so the first replies don't pay load costs
        while the user is waiting: scipy import (~2-3s cold on Pi) plus
        the English + Arabic voice loads (~6s each, one-time)."""
        try:
            import scipy.signal  # noqa: F401  (warm the resampler import)
        except Exception:
            pass
        try:
            self._init_piper(getattr(config, "PIPER_VOICE_EN", "en_US-lessac-medium"))
        except Exception:
            pass
        try:
            self._init_piper(getattr(config, "PIPER_VOICE_AR", "ar_JO-kareem-medium"))
        except Exception:
            pass

    @staticmethod
    def _resample_to_24k(audio: np.ndarray, sr: int) -> np.ndarray:
        """Resample Piper output (16/22.05kHz) to the 24kHz pipeline rate."""
        target = int(config.TTS_SAMPLE_RATE)
        arr = np.asarray(audio, dtype=np.float32).flatten()
        if int(sr) == target or len(arr) == 0:
            return arr
        try:
            import math
            import scipy.signal
            g = math.gcd(int(sr), target)
            return scipy.signal.resample_poly(
                arr, target // g, int(sr) // g).astype(np.float32)
        except Exception:
            if int(sr) > 0:
                # Crude linear-interp fallback (keeps audio usable).
                x_old = np.linspace(0.0, 1.0, len(arr))
                x_new = np.linspace(0.0, 1.0, max(1, int(len(arr) * target / int(sr))))
                return np.interp(x_new, x_old, arr).astype(np.float32)
            return arr

    def _synthesize_piper(self, spoken: str, speed: float = 1.0) -> Optional[np.ndarray]:
        """Synthesize with a Piper VITS voice (~10x faster than Kokoro on Pi).

        `spoken` must already be cleaned. Returns 24kHz mono float32.
        """
        if not spoken:
            return None
        try:
            voice_id = (getattr(config, "PIPER_VOICE_AR", "ar_JO-kareem-medium")
                        if is_arabic(spoken)
                        else getattr(config, "PIPER_VOICE_EN", "en_US-lessac-medium"))
            voice = self._init_piper(voice_id)
            if voice is None:
                return None
            from piper.config import SynthesisConfig
            length_scale: Optional[float] = None
            try:
                if speed and abs(float(speed) - 1.0) > 1e-3:
                    length_scale = max(0.5, min(2.0, 1.0 / float(speed)))
            except Exception:
                length_scale = None
            t0 = time.time()
            parts: List[np.ndarray] = []
            sr = int(getattr(getattr(voice, "config", None), "sample_rate",
                             config.TTS_SAMPLE_RATE))
            for chunk in voice.synthesize(spoken, syn_config=SynthesisConfig(
                    length_scale=length_scale)):
                arr = getattr(chunk, "audio_float_array", None)
                if arr is not None and len(arr) > 0:
                    parts.append(np.asarray(arr, dtype=np.float32).flatten())
            if not parts:
                return None
            full = self._resample_to_24k(np.concatenate(parts), sr)
            config.log_debug(
                f"[speech] Piper synth {len(full)} samples in {time.time()-t0:.1f}s ({voice_id})")
            return _normalize_audio(full)
        except Exception as e:
            config.log_debug(f"[speech] Piper synthesis note: {e}")
            return None

    def _synthesize_arabic(self, text: str, speed: float = 1.0) -> Optional[np.ndarray]:
        """Synthesize Arabic text using Nabra-82M."""
        pipeline = self._init_nabra()
        if pipeline is None or self.ar_voice is None:
            config.log_debug("[speech] Nabra-82M pipeline not ready, cannot synthesize Arabic.")
            return None

        try:
            chunks: List[np.ndarray] = []
            for _, _, audio in pipeline(text, voice=self.ar_voice, speed=speed):
                if audio is not None:
                    if hasattr(audio, "detach"):
                        arr = audio.detach().cpu().numpy().flatten().astype(np.float32)
                    else:
                        arr = np.asarray(audio, dtype=np.float32).flatten()
                    if len(arr) > 0:
                        chunks.append(arr)
            if chunks:
                full = np.concatenate(chunks).astype(np.float32)
                return _normalize_audio(full)
        except Exception as e:
            config.log_debug(f"[speech] Nabra Arabic synthesis error: {e}")
        return None

    def _synthesize_english(self, text: str, speed: float = 1.0) -> Optional[np.ndarray]:
        """Synthesize English text using Kokoro-82M (ONNX fast path, PyTorch fallback)."""
        # In piper mode the ONNX session is built lazily (startup skips
        # it); ensure it exists before the fast path below.
        try:
            self._ensure_onnx()
        except Exception:
            pass
        # Fast path: quantized ONNX via kokoro-onnx (no torch, ~3-10x faster on Pi).
        if self.onnx_kokoro is not None:
            try:
                import time
                t0 = time.time()
                audio, sr = self.onnx_kokoro.create(text, voice=self.voice, speed=float(speed), lang="en-us")
                if audio is not None and len(audio) > 0:
                    arr = np.asarray(audio, dtype=np.float32).flatten()
                    # kokoro-onnx outputs 24kHz; resample only if engine rate differs
                    if sr and int(sr) != int(config.TTS_SAMPLE_RATE):
                        try:
                            import scipy.signal
                            arr = scipy.signal.resample_poly(
                                arr, int(config.TTS_SAMPLE_RATE), int(sr)).astype(np.float32)
                        except Exception:
                            pass
                    config.log_debug(f"[speech] ONNX synth {len(arr)} samples in {time.time()-t0:.1f}s")
                    return _normalize_audio(arr)
            except Exception as e:
                print(f"[speech] ONNX synthesis note: {e}", file=sys.stderr)
                config.log_debug(f"[speech] ONNX synthesis note: {e}")
                # fall through to PyTorch

        # Legacy manual ONNX session path (kept if onnx_kokoro missing but
        # raw session exists). Uses model.vocab (kokoro>=0.9 moved it off KPipeline).
        if self.onnx_kokoro is None and self.onnx_session is not None:
            try:
                pipe = self._init_english_torch()
                model = getattr(pipe, "model", None) if pipe is not None else None
                vocab = getattr(model, "vocab", None) if model is not None else None
                voices_path = getattr(config, "KOKORO_VOICES_PATH", "")
                voice_arr = self._load_voice_tensor(voices_path, self.voice)
                if pipe is not None and vocab and voice_arr is not None:
                    ps, _ = pipe.g2p(text)
                    if ps:
                        ids = [vocab[c] for c in ps if c in vocab]
                        if ids:
                            import numpy as _np
                            input_ids = _np.array([[0] + ids + [0]], dtype=_np.int64)
                            tokens_len = len(input_ids[0])
                            style = _np.ascontiguousarray(voice_arr[min(tokens_len, len(voice_arr) - 1)], dtype=_np.float32)
                            if style.ndim == 1:
                                style = style[_np.newaxis, :]
                            names = {i.name for i in self.onnx_session.get_inputs()}
                            feed = {}
                            feed["input_ids" if "input_ids" in names else "tokens"] = input_ids
                            feed["style"] = style.astype(_np.float32)
                            feed["speed"] = _np.array([float(speed)], dtype=_np.float32)
                            waveform = self.onnx_session.run(None, feed)[0]
                            if waveform is not None:
                                return _normalize_audio(_np.asarray(waveform).flatten().astype(_np.float32))
            except Exception as e:
                config.log_debug(f"[speech] manual ONNX note: {e}")

        # Slow path: PyTorch KPipeline (lazy init so startup never blocks).
        try:
            pipe = self._init_english_torch()
            if pipe is None:
                config.log_debug("[speech] English pipeline not available.")
                return None
            chunks: List[np.ndarray] = []
            for _, _, audio in pipe(text, voice=self.voice, speed=speed):
                if audio is not None:
                    if hasattr(audio, "detach"):
                        arr = audio.detach().cpu().numpy().flatten().astype(np.float32)
                    else:
                        arr = np.asarray(audio, dtype=np.float32).flatten()
                    if len(arr) > 0:
                        chunks.append(arr)
            if chunks:
                full = np.concatenate(chunks).astype(np.float32)
                return _normalize_audio(full)
        except Exception as e:
            print(f"[speech] English synthesis error: {e}", file=sys.stderr)
            config.log_debug(f"[speech] English synthesis error: {e}")
        return None

    def _groq_tts_available(self) -> bool:
        if not getattr(config, "TTS_USE_GROQ", True):
            return False
        return bool(os.environ.get("GROQ_API_KEY", "").strip())

    def _get_groq_tts_client(self):
        key = os.environ.get("GROQ_API_KEY", "").strip()
        if self._groq_tts_client is not None:
            cached_key = getattr(self, "_groq_tts_client_key", "")
            if not cached_key or cached_key == key:
                return self._groq_tts_client
        if not key:
            return None
        try:
            from groq import Groq
            timeout = float(getattr(config, "GROQ_TTS_TIMEOUT", 15.0))
            try:
                self._groq_tts_client = Groq(api_key=key, timeout=timeout)
            except TypeError:
                self._groq_tts_client = Groq(api_key=key)
            self._groq_tts_client_key = key
            return self._groq_tts_client
        except Exception as e:
            config.log_debug(f"[speech] Groq TTS client note: {e}")
            return None

    @staticmethod
    def _chunk_for_groq(text: str, limit: int = 190) -> List[str]:
        # Orpheus caps input at 200 chars — split at sentence/word bounds.
        if len(text) <= limit:
            return [text]
        parts = re.split(r'(?<=[.!?،؟])\s+', text)
        chunks: List[str] = []
        cur = ""
        for p in parts:
            if len(p) > limit:
                # Hard-split long sentence at word bounds.
                words = p.split()
                for w in words:
                    if len(cur) + len(w) + 1 > limit:
                        if cur:
                            chunks.append(cur.strip())
                        cur = w
                    else:
                        cur = (cur + " " + w).strip()
            elif len(cur) + len(p) + 1 > limit:
                if cur:
                    chunks.append(cur.strip())
                cur = p
            else:
                cur = (cur + " " + p).strip() if cur else p
        if cur.strip():
            chunks.append(cur.strip())
        return chunks or [text[:limit]]

    @staticmethod
    def _wav_bytes_to_float24k(data: bytes) -> Optional[np.ndarray]:
        try:
            import wave as _wave
            with _wave.open(io.BytesIO(data), "rb") as wf:
                nch, sw, sr, nfr = (wf.getnchannels(), wf.getsampwidth(),
                                    wf.getframerate(), wf.getnframes())
                raw = wf.readframes(nfr)
            if sw == 2:
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            elif sw == 1:
                arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            else:
                return None
            if nch > 1:
                arr = arr.reshape(-1, nch).mean(axis=1).astype(np.float32)
            target = int(config.TTS_SAMPLE_RATE)
            if sr != target:
                arr = TTSEngine._resample_to_24k(arr, sr)
            return _normalize_audio(np.ascontiguousarray(arr, dtype=np.float32))
        except Exception as e:
            config.log_debug(f"[speech] Groq TTS decode note: {e}")
            return None

    def _gemini_tts_available(self) -> bool:
        if not getattr(config, "TTS_USE_GEMINI", True):
            return False
        return bool((os.environ.get("GEMINI_API_KEY", "")
                     or os.environ.get("GOOGLE_API_KEY", "")).strip())

    def _get_gemini_tts_client(self):
        key = (os.environ.get("GEMINI_API_KEY", "")
               or os.environ.get("GOOGLE_API_KEY", "")).strip()
        if self._gemini_tts_client is not None:
            cached_key = getattr(self, "_gemini_tts_client_key", "")
            if not cached_key or cached_key == key:
                return self._gemini_tts_client
        if not key:
            return None
        try:
            from google import genai
            from google.genai import types
            timeout = float(getattr(config, "GEMINI_TTS_TIMEOUT", 20.0))
            self._gemini_tts_client = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(
                    api_version=getattr(config, "GEMINI_API_VERSION", "v1beta"),
                    timeout=int(timeout * 1000),
                ),
            )
            self._gemini_tts_client_key = key
            return self._gemini_tts_client
        except Exception as e:
            config.log_debug(f"[speech] Gemini TTS client note: {e}")
            return None

    @staticmethod
    def _gemini_pcm_to_float(data: bytes, mime_type: str = "") -> Optional[np.ndarray]:
        """Decode Gemini TTS output (raw L16 PCM, usually 24kHz) to float32."""
        try:
            # Some responses may come back as a full WAV container.
            if data[:4] == b"RIFF":
                return TTSEngine._wav_bytes_to_float24k(data)
            rate = int(getattr(config, "GEMINI_TTS_SAMPLE_RATE", 24000))
            m = re.search(r"rate=(\d+)", mime_type or "")
            if m:
                rate = int(m.group(1))
            arr = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
            if len(arr) == 0:
                return None
            return _normalize_audio(TTSEngine._resample_to_24k(arr, rate))
        except Exception as e:
            config.log_debug(f"[speech] Gemini TTS decode note: {e}")
            return None

    @staticmethod
    def _gemini_model_unavailable(err: str) -> bool:
        msg = (err or "").lower()
        return any(n in msg for n in (
            "not found", "does not exist", "unsupported", "not supported",
            "not available", "no longer", "decommission", "shut down",
            "retired", "invalid model", "unknown model", "404",
        ))

    @staticmethod
    def _gemini_tts_rate_limited(err: str) -> Optional[float]:
        """Return cooldown seconds if error is 429/503/504, else None."""
        msg = (err or "").lower()
        if not any(n in msg for n in (
            "429", "resource_exhausted", "quota", "rate limit",
            "503", "504", "deadline_exceeded", "unavailable", "overloaded",
        )):
            return None
        if "perday" in msg or "per day" in msg:
            return 3600.0
        m = re.search(r"retry(?:delay)?[^0-9]*(\d+(?:\.\d+)?)s", msg)
        if m:
            try:
                return max(15.0, min(3600.0, float(m.group(1))))
            except Exception:
                pass
        return 60.0

    def _gemini_tts_models(self) -> List[str]:
        """Configured model first, then current GA + legacy TTS fallbacks.

        Skips models currently in rate-limit cooldown so the robot doesn't
        keep hammering an exhausted quota bucket on every sentence.
        """
        primary = getattr(config, "GEMINI_TTS_MODEL", "gemini-3.8-flash-lite-tts")
        ordered: List[str] = []
        cached = getattr(self, "_gemini_tts_model", None)
        if cached:
            ordered.append(cached)
        for m in (primary, "gemini-3.8-flash-lite-tts",
                  "gemini-3.8-flash-tts", "gemini-2.5-flash-preview-tts"):
            if m and m not in ordered:
                ordered.append(m)
        cooldowns = getattr(self, "_gemini_tts_cooldowns", None)
        if cooldowns:
            now = time.time()
            active = [m for m in ordered if now >= float(cooldowns.get(m, 0.0))]
            return active
        return ordered

    def _gemini_tts_active_now(self) -> bool:
        """True only when Gemini TTS is enabled AND at least one model is off cooldown."""
        return bool(self._gemini_tts_available() and self._gemini_tts_models())

    def _synthesize_gemini(self, text: str, speed: float = 1.0) -> Optional[np.ndarray]:
        """Cloud TTS via Gemini (multilingual, ~1s, no local CPU)."""
        if not self._gemini_tts_available():
            return None
        client = self._get_gemini_tts_client()
        if client is None:
            return None
        try:
            from google.genai import types
        except Exception as e:
            config.log_debug(f"[speech] Gemini TTS SDK note: {e}")
            return None

        voice = getattr(config, "GEMINI_TTS_VOICE", "Kore")
        limit = max(80, int(getattr(config, "GEMINI_TTS_MAX_CHARS", 500)))
        chunks = self._chunk_for_groq(text, limit=limit)
        t0 = time.time()
        last_err = ""
        for model in self._gemini_tts_models():
            parts: List[np.ndarray] = []
            try:
                for chunk in chunks:
                    if self.interrupt_event and self.interrupt_event.is_set():
                        return None
                    def _gen_tts_chunk(prompt_text: str):
                        return client.models.generate_content(
                            model=model,
                            contents=prompt_text,
                            config=types.GenerateContentConfig(
                                response_modalities=["AUDIO"],
                                speech_config=types.SpeechConfig(
                                    voice_config=types.VoiceConfig(
                                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                            voice_name=voice,
                                        )
                                    )
                                ),
                            ),
                        )

                    try:
                        resp = _gen_tts_chunk(chunk)
                    except Exception as ce:
                        # Legacy TTS models (e.g. 2.5 preview) occasionally
                        # mistake questions for prompts and return 400 "tried
                        # to generate text". Retry once with explicit read cue.
                        if "tried to generate text" in str(ce).lower():
                            resp = _gen_tts_chunk(f"Read aloud verbatim: {chunk}")
                        else:
                            raise
                    cands = getattr(resp, "candidates", None) or []
                    if not cands:
                        parts = []
                        break
                    content = getattr(cands[0], "content", None)
                    rparts = getattr(content, "parts", None) or []
                    for p in rparts:
                        inline = getattr(p, "inline_data", None)
                        data = getattr(inline, "data", None) if inline else None
                        if not data:
                            continue
                        mime = getattr(inline, "mime_type", "") or ""
                        arr = self._gemini_pcm_to_float(bytes(data), mime)
                        if arr is not None and len(arr) > 0:
                            parts.append(arr)
                if not parts:
                    continue
                full = np.concatenate(parts).astype(np.float32) if len(parts) > 1 else parts[0]
                self._gemini_tts_model = model
                config.log_debug(
                    f"[speech] Gemini TTS {len(full)} samples in "
                    f"{time.time()-t0:.1f}s ({model}, {voice})"
                )
                return full
            except Exception as e:
                last_err = str(e)
                if self._gemini_model_unavailable(last_err):
                    config.log_debug(
                        f"[speech] Gemini TTS model {model} unavailable: {last_err[:120]}"
                    )
                    continue
                cd = self._gemini_tts_rate_limited(last_err)
                if cd is not None:
                    cooldowns = getattr(self, "_gemini_tts_cooldowns", None)
                    if cooldowns is None:
                        cooldowns = {}
                        self._gemini_tts_cooldowns = cooldowns
                    cooldowns[model] = time.time() + cd
                    _write_gemini_tts_cooldowns(cooldowns)
                    if self._gemini_tts_model == model:
                        self._gemini_tts_model = None
                    config.log_debug(
                        f"[speech] Gemini TTS model {model} rate-limited/transient ({cd:.0f}s backoff); trying fallback"
                    )
                    continue
                break
        if last_err:
            if not self._gemini_tts_warned:
                self._gemini_tts_warned = True
                low = last_err.lower()
                if "not found" in low or "permission" in low or "not available" in low:
                    print(f"[speech] Gemini TTS unavailable ({last_err[:80]}); using fallback voice.", file=sys.stderr)
            config.log_debug(f"[speech] Gemini TTS error: {last_err}")
        return None

    def _synthesize_groq(self, text: str, speed: float = 1.0) -> Optional[np.ndarray]:
        """Cloud TTS via Groq Orpheus (~1s vs ~28s local Kokoro on Pi 4)."""
        if not self._groq_tts_available():
            return None
        # Fast-skip while terms-blocked: avoids a doomed 0.1-1.7s network
        # roundtrip on every sentence. Retried automatically after TTL in
        # case the org admin accepts terms mid-run.
        try:
            if time.time() < float(getattr(self, "_groq_tts_blocked_until", 0.0)):
                return None
        except Exception:
            pass
        client = self._get_groq_tts_client()
        if client is None:
            return None
        arabic = is_arabic(text)
        model = (getattr(config, "GROQ_TTS_MODEL_AR", "canopylabs/orpheus-v1-english")
                 if arabic else getattr(config, "GROQ_TTS_MODEL_EN", "canopylabs/orpheus-v1-english"))
        voice = (getattr(config, "GROQ_TTS_VOICE_AR", "hannah")
                 if arabic else getattr(config, "GROQ_TTS_VOICE_EN", "troy"))
        timeout = float(getattr(config, "GROQ_TTS_TIMEOUT", 15.0))
        try:
            import time as _time
            t0 = _time.time()
            chunks = self._chunk_for_groq(text)
            audios: List[np.ndarray] = []
            for ch in chunks:
                if self.interrupt_event and self.interrupt_event.is_set():
                    return None
                try:
                    try:
                        resp = client.audio.speech.create(
                            model=model, voice=voice, input=ch,
                            response_format="wav", timeout=timeout)
                    except TypeError:
                        resp = client.audio.speech.create(
                            model=model, voice=voice, input=ch,
                            response_format="wav")
                except Exception as e:
                    msg = str(e)
                    if "terms" in msg.lower():
                        if not self._groq_tts_warned:
                            self._groq_tts_warned = True
                            print("[speech] Groq TTS needs one-click terms acceptance at "
                                  "console.groq.com/playground — using local voice until then.",
                                  file=sys.stderr)
                        # Back off cloud attempts for 1h (persisted to disk so
                        # restarts skip immediately); local fallback is
                        # immediate from here until retry.
                        try:
                            import time as _t2
                            self._groq_tts_blocked_until = _t2.time() + 3600.0
                            _write_groq_tts_blocked_until(self._groq_tts_blocked_until)
                        except Exception:
                            pass
                    config.log_debug(f"[speech] Groq TTS request note: {e}")
                    return None
                try:
                    data = resp.read() if hasattr(resp, "read") else bytes(resp)  # type: ignore
                except Exception:
                    try:
                        data = resp.content  # type: ignore
                    except Exception:
                        return None
                if not data:
                    return None
                arr = self._wav_bytes_to_float24k(bytes(data))
                if arr is not None and len(arr) > 0:
                    audios.append(arr)
            if not audios:
                return None
            full = np.concatenate(audios).astype(np.float32) if len(audios) > 1 else audios[0]
            config.log_debug(f"[speech] Groq TTS {len(full)} samples in {_time.time()-t0:.1f}s")
            return full
        except Exception as e:
            config.log_debug(f"[speech] Groq TTS error: {e}")
            return None

    def _edge_tts_available(self) -> bool:
        if not getattr(config, "TTS_USE_EDGE", True):
            return False
        try:
            import edge_tts  # noqa: F401
            return True
        except Exception:
            return False

    def _synthesize_edge_tts(self, text: str, speed: float = 1.0) -> Optional[np.ndarray]:
        """Free unlimited neural cloud TTS (native Egyptian Arabic + English).

        Works identically on Raspberry Pi 4B and macOS with zero local CPU load
        and automatically kicks in when Gemini/Groq TTS hit quota limits.
        """
        if not text or not text.strip() or not self._edge_tts_available():
            return None
        if self.interrupt_event and self.interrupt_event.is_set():
            return None
        import asyncio
        import shutil
        import subprocess
        import tempfile
        import wave
        import edge_tts

        arabic = is_arabic(text)
        primary_voice = (
            getattr(config, "EDGE_TTS_VOICE_AR", "ar-EG-SalmaNeural")
            if arabic else getattr(config, "EDGE_TTS_VOICE_EN", "en-US-AvaNeural")
        )
        # Keep a fast secondary voice so a slow/stalled Microsoft TTS node
        # automatically fails over instead of dropping speech.
        alt_voice = (
            ("ar-EG-ShakirNeural" if primary_voice == "ar-EG-SalmaNeural" else "ar-EG-SalmaNeural")
            if arabic else ("en-US-AriaNeural" if primary_voice == "en-US-AvaNeural" else "en-US-AvaNeural")
        )
        pct = int(round((max(0.75, min(1.30, float(speed or 1.0))) - 1.0) * 100))
        rate_str = f"{pct:+d}%"
        timeout = float(getattr(config, "EDGE_TTS_TIMEOUT", 10.0))
        t0 = time.time()

        async def _fetch_mp3(v_name: str) -> bytes:
            out = bytearray()
            comm = edge_tts.Communicate(text, voice=v_name, rate=rate_str)
            async for msg in comm.stream():
                if self.interrupt_event and self.interrupt_event.is_set():
                    return b""
                if msg.get("type") == "audio":
                    out.extend(msg["data"])
            return bytes(out)

        voice = primary_voice
        mp3_bytes = b""
        for candidate_voice in (primary_voice, alt_voice):
            try:
                mp3_bytes = asyncio.run(asyncio.wait_for(_fetch_mp3(candidate_voice), timeout=timeout))
                if mp3_bytes:
                    voice = candidate_voice
                    break
            except Exception as e:
                config.log_debug(f"[speech] Edge TTS fetch note ({candidate_voice}): {type(e).__name__}: {e}")
                if self.interrupt_event and self.interrupt_event.is_set():
                    return None

        if not mp3_bytes:
            return None

        sr = int(config.TTS_SAMPLE_RATE)
        # Fast path: ffmpeg pipe decode (zero temp files, works on Pi 4B + Mac).
        if shutil.which("ffmpeg"):
            try:
                proc = subprocess.run(
                    [
                        "ffmpeg", "-hide_banner", "-loglevel", "error",
                        "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", str(sr), "pipe:1",
                    ],
                    input=mp3_bytes,
                    capture_output=True,
                    timeout=10,
                )
                if proc.returncode == 0 and proc.stdout:
                    arr = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
                    if len(arr) > 0:
                        config.log_debug(
                            f"[speech] Edge TTS {len(arr)} samples in {time.time()-t0:.2f}s ({voice})"
                        )
                        return _normalize_audio(arr)
            except Exception as e:
                config.log_debug(f"[speech] Edge TTS ffmpeg decode note: {e}")

        # Fallback MP3 decoder on minimal Linux/Pi images if ffmpeg is absent.
        if shutil.which("mpg123"):
            try:
                proc = subprocess.run(
                    ["mpg123", "-q", "-r", str(sr), "-m", "-s", "-"],
                    input=mp3_bytes,
                    capture_output=True,
                    timeout=10,
                )
                if proc.returncode == 0 and proc.stdout:
                    arr = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
                    if len(arr) > 0:
                        config.log_debug(
                            f"[speech] Edge TTS (mpg123) {len(arr)} samples in {time.time()-t0:.2f}s ({voice})"
                        )
                        return _normalize_audio(arr)
            except Exception as e:
                config.log_debug(f"[speech] Edge TTS mpg123 decode note: {e}")

        # macOS fallback decoder via afconvert if ffmpeg is absent.
        if sys.platform == "darwin" and shutil.which("afconvert"):
            mp3_p = wav_p = None
            try:
                fd1, mp3_p = tempfile.mkstemp(prefix="karma_edge_", suffix=".mp3")
                os.close(fd1)
                with open(mp3_p, "wb") as f:
                    f.write(mp3_bytes)
                fd2, wav_p = tempfile.mkstemp(prefix="karma_edge_", suffix=".wav")
                os.close(fd2)
                res = subprocess.run(
                    ["afconvert", "-f", "WAVE", "-d", f"LEI16@{sr}", mp3_p, wav_p],
                    capture_output=True, timeout=10,
                )
                if res.returncode == 0 and os.path.exists(wav_p):
                    with wave.open(wav_p, "rb") as wf:
                        raw = wf.readframes(wf.getnframes())
                    if raw:
                        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                        if len(arr) > 0:
                            config.log_debug(
                                f"[speech] Edge TTS {len(arr)} samples in {time.time()-t0:.2f}s ({voice})"
                            )
                            return _normalize_audio(arr)
            except Exception as e:
                config.log_debug(f"[speech] Edge TTS afconvert note: {e}")
            finally:
                for p in (mp3_p, wav_p):
                    if p and os.path.exists(p):
                        try:
                            os.unlink(p)
                        except Exception:
                            pass
        return None

    def _synthesize_macos_say(self, text: str, speed: float = 1.0) -> Optional[np.ndarray]:
        """Zero-dependency macOS `say` fallback (English only — Arabic stub says 'dot')."""
        if sys.platform != "darwin" or not text or not text.strip() or is_arabic(text):
            return None
        import shutil
        import subprocess
        import tempfile
        import wave
        if not shutil.which("say"):
            return None
        voice = "Samantha"
        rate = max(120, min(230, int(round(172 * max(0.75, min(1.25, float(speed or 1.0)))))))
        tmp_path = None
        try:
            fd, tmp_path = tempfile.mkstemp(prefix="karma_say_", suffix=".wav")
            os.close(fd)
            res = subprocess.run(
                [
                    "say", "-v", voice, "-r", str(rate),
                    "-o", tmp_path,
                    "--file-format=WAVE",
                    f"--data-format=LEI16@{int(config.TTS_SAMPLE_RATE)}",
                    text,
                ],
                capture_output=True,
                timeout=15,
            )
            if res.returncode != 0 or not os.path.exists(tmp_path):
                return None
            with wave.open(tmp_path, "rb") as wf:
                raw = wf.readframes(wf.getnframes())
            if not raw:
                return None
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if len(arr) < 1000:
                return None
            return _normalize_audio(arr)
        except Exception as e:
            config.log_debug(f"[speech] macOS say fallback note: {e}")
            return None
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except Exception:
                    pass

    def _synthesize(self, text: str, speed: float = 1.0) -> Optional[np.ndarray]:
        spoken = clean_for_speech(text)
        if not spoken:
            return None

        with self._synth_lock:
            # Cache hit skips synthesis entirely (greetings etc.).
            try:
                ckey = (spoken, round(float(speed), 2))
                hit = self._tts_cache.get(ckey)
                if hit is not None and len(hit) > 0:
                    return hit.copy()
            except Exception:
                pass
            try:
                # Serialize against LLM inference: overlapping onnxruntime and
                # llama.cpp thread pools browns out marginal Pi PSUs (SIGSEGV).
                # Playback stays concurrent — only synthesis takes the gate.
                # (Groq LLM is cloud = no local contention, gate is near-free.)
                from src.cognition.engine import heavy_compute
                gate = heavy_compute()
            except Exception:
                import contextlib
                gate = contextlib.nullcontext()
            with gate:
                try:
                    # Cloud first: Edge TTS (primary — free, unlimited, native
                    # Egyptian Arabic + English, zero quota caps), then Gemini TTS,
                    # then Groq Orpheus, then local Piper/Kokoro fallback (offline).
                    edge_audio = self._synthesize_edge_tts(spoken, speed=speed)
                    if edge_audio is not None:
                        try:
                            if len(self._tts_cache) >= max(4, int(getattr(config, "TTS_CACHE_SIZE", 32))):
                                self._tts_cache.pop(next(iter(self._tts_cache)))
                            self._tts_cache[(spoken, round(float(speed), 2))] = edge_audio.copy()
                        except Exception:
                            pass
                        return edge_audio
                    gemini_audio = self._synthesize_gemini(spoken, speed=speed)
                    if gemini_audio is not None:
                        try:
                            if len(self._tts_cache) >= max(4, int(getattr(config, "TTS_CACHE_SIZE", 32))):
                                self._tts_cache.pop(next(iter(self._tts_cache)))
                            self._tts_cache[(spoken, round(float(speed), 2))] = gemini_audio.copy()
                        except Exception:
                            pass
                        return gemini_audio
                    groq_audio = self._synthesize_groq(spoken, speed=speed)
                    if groq_audio is not None:
                        try:
                            if len(self._tts_cache) >= max(4, int(getattr(config, "TTS_CACHE_SIZE", 32))):
                                self._tts_cache.pop(next(iter(self._tts_cache)))
                            self._tts_cache[(spoken, round(float(speed), 2))] = groq_audio.copy()
                        except Exception:
                            pass
                        return groq_audio
                    use_arabic = is_arabic(spoken) and getattr(config, "NABRA_ENABLED", True)
                    engine_name = str(getattr(config, "TTS_ENGINE", "kokoro")).strip().lower()
                    if engine_name == "piper":
                        # Lightweight VITS first (~1-2s/sentence on Pi 4),
                        # legacy neural pipelines as automatic fallback.
                        audio = self._synthesize_piper(spoken, speed=speed)
                        if audio is None:
                            if use_arabic:
                                audio = self._synthesize_arabic(spoken, speed=speed)
                            if audio is None:
                                audio = self._synthesize_english(spoken, speed=speed)
                    elif use_arabic:
                        audio = self._synthesize_arabic(spoken, speed=speed)
                        if audio is not None:
                            return audio
                        # Fallback to English pipeline if Arabic synthesis failed
                        audio = self._synthesize_english(spoken, speed=speed)
                    else:
                        audio = self._synthesize_english(spoken, speed=speed)
                    if audio is None and sys.platform == "darwin":
                        audio = self._synthesize_macos_say(spoken, speed=speed)
                    if audio is not None:
                        try:
                            if len(self._tts_cache) >= max(4, int(getattr(config, "TTS_CACHE_SIZE", 32))):
                                self._tts_cache.pop(next(iter(self._tts_cache)))
                            self._tts_cache[(spoken, round(float(speed), 2))] = audio.copy()
                        except Exception:
                            pass
                    return audio
                except Exception as e:
                    config.log_debug(f"[speech] synthesis error: {e}")
                    return None

    def _find_best_pulse_sink(self) -> Optional[str]:
        """Find non-HDMI PulseAudio/PipeWire sink (cached 60s).

        The old code ran `pactl list` (2s timeout) on EVERY sentence —
        2-4s of pure overhead before each audio playback and its
        SPEAKING broadcast to the screen.
        """
        global _PULSE_SINK_CACHE, _PULSE_SINK_TS
        try:
            if _PULSE_SINK_CACHE is not None and (time.time() - _PULSE_SINK_TS) < 60:
                return _PULSE_SINK_CACHE
        except Exception:
            pass
        sink = self._find_best_pulse_sink_uncached()
        try:
            _PULSE_SINK_CACHE, _PULSE_SINK_TS = sink, time.time()
        except Exception:
            pass
        return sink

    def _find_best_pulse_sink_uncached(self) -> Optional[str]:
        if not sys.platform.startswith("linux"):
            return None
        import shutil
        import subprocess
        if not shutil.which("pactl"):
            return None
        try:
            res = subprocess.run(["pactl", "list", "sinks", "short"], capture_output=True, text=True, timeout=2)
            if res.returncode != 0 or not res.stdout:
                return None
            sinks = []
            for line in res.stdout.splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    sinks.append(parts[1])
            # 1. USB Audio
            for s in sinks:
                if any(k in s.lower() for k in ("usb", "uac", "dac", "speaker", "codec")):
                    return s
            # 2. 3.5mm analog headphones
            for s in sinks:
                if any(k in s.lower() for k in ("headphone", "analog", "bcm2835")) and "hdmi" not in s.lower():
                    return s
            # 3. Any other non-HDMI sink
            for s in sinks:
                if "hdmi" not in s.lower():
                    return s
            return None
        except Exception:
            return None

    def _find_best_alsa_devices(self) -> List[str]:
        """Find non-HDMI ALSA playback devices (cached 60s, same rationale
        as the PulseAudio cache above: `aplay -l` per sentence stalls audio
        and the screen's SPEAKING state by seconds on every reply)."""
        # Explicit override always wins and bypasses the cache (it can
        # change at runtime via dashboard/config without waiting for TTL).
        configured = (getattr(config, "AUDIO_OUTPUT_DEVICE", "") or os.environ.get("AUDIO_OUTPUT_DEVICE", "")).strip()
        if configured:
            return [configured]
        global _ALSA_DEVS_CACHE, _ALSA_DEVS_TS
        try:
            if _ALSA_DEVS_CACHE is not None and (time.time() - _ALSA_DEVS_TS) < 60:
                return list(_ALSA_DEVS_CACHE)
        except Exception:
            pass
        devs = self._find_best_alsa_devices_uncached()
        try:
            _ALSA_DEVS_CACHE, _ALSA_DEVS_TS = list(devs), time.time()
        except Exception:
            pass
        return devs

    def _find_best_alsa_devices_uncached(self) -> List[str]:
        """Find non-HDMI ALSA playback devices on Linux/Raspberry Pi.

        Routing audio to HDMI (vc4-hdmi) on Raspberry Pi causes the HDMI clock
        to re-synchronize, which blanks the 7-inch LCD display (turns off and on again)
        and sends audio to a display that has no speakers.
        """
        configured = (getattr(config, "AUDIO_OUTPUT_DEVICE", "") or os.environ.get("AUDIO_OUTPUT_DEVICE", "")).strip()
        if configured:
            return [configured]

        if not sys.platform.startswith("linux"):
            return []

        import shutil
        if not shutil.which("aplay"):
            return []

        try:
            import subprocess
            proc = subprocess.run(["aplay", "-l"], capture_output=True, text=True, timeout=2)
            if proc.returncode != 0 or not proc.stdout:
                return []

            cards = []
            for line in proc.stdout.splitlines():
                m = re.match(r"^card\s+(\d+):\s+([\w\-]+)\s+\[([^\]]+)\]", line)
                if m:
                    card_id, card_name, card_desc = m.group(1), m.group(2), m.group(3)
                    cards.append((card_id, card_name, card_desc))

            candidates = []

            # Priority 1: USB audio devices (headphones, dongles, speakers, DACs)
            for cid, cname, cdesc in cards:
                text = (cname + " " + cdesc).lower()
                if any(k in text for k in ("usb", "uac", "dac", "speaker", "codec")):
                    for dev in (f"plughw:CARD={cname},DEV=0", f"plughw:{cid},0", f"sysdefault:CARD={cname}", f"sysdefault:{cid}", f"hw:{cid},0"):
                        if dev not in candidates:
                            candidates.append(dev)

            # Priority 2: 3.5mm analog headphone jack (bcm2835 Headphones)
            for cid, cname, cdesc in cards:
                text = (cname + " " + cdesc).lower()
                if any(k in text for k in ("headphone", "analog", "bcm2835")) and "hdmi" not in text:
                    for dev in (f"plughw:CARD={cname},DEV=0", f"plughw:{cid},0", f"sysdefault:CARD={cname}", f"sysdefault:{cid}", f"hw:{cid},0"):
                        if dev not in candidates:
                            candidates.append(dev)

            # Priority 3: Any non-HDMI card
            for cid, cname, cdesc in cards:
                text = (cname + " " + cdesc).lower()
                if "hdmi" not in text:
                    for dev in (f"plughw:CARD={cname},DEV=0", f"plughw:{cid},0", f"sysdefault:CARD={cname}", f"sysdefault:{cid}", f"hw:{cid},0"):
                        if dev not in candidates:
                            candidates.append(dev)

            # Priority 4: PulseAudio ALSA plugin ONLY if an active non-HDMI sink exists
            pulse_sink = self._find_best_pulse_sink()
            if pulse_sink and "pulse" not in candidates:
                candidates.append("pulse")

            return candidates
        except Exception as e:
            print(f"[speech] device discovery error: {e}", file=sys.stderr)
            return []

    def _play_audio(self, audio: Optional[np.ndarray]) -> bool:
        if audio is None or len(audio) == 0:
            return False
        if self.interrupt_event and self.interrupt_event.is_set():
            return False

        played = False
        backend_used = None
        errors: List[str] = []

        try:
            audio_arr = np.ascontiguousarray(audio, dtype=np.float32)
            mouth_env = _compute_mouth_envelope(audio_arr, int(config.TTS_SAMPLE_RATE), fps=25)
            env_stop = threading.Event()
            env_thread = None

            def _start_lip_sync() -> None:
                nonlocal env_thread
                if env_thread is not None or not mouth_env:
                    return
                env_stop.clear()
                internal_state.set_playing_audio(True)
                try:
                    from src.ui.server import broadcast_state_threadsafe, broadcast_mouth_threadsafe
                    broadcast_state_threadsafe()
                except Exception:
                    broadcast_mouth_threadsafe = None

                def _driver():
                    t_start = time.monotonic()
                    last_lvl = -1.0
                    n_env = len(mouth_env)
                    while not env_stop.is_set():
                        if self.interrupt_event and self.interrupt_event.is_set():
                            break
                        idx = int((time.monotonic() - t_start) * 25.0)
                        if idx >= n_env:
                            break
                        lvl = mouth_env[idx]
                        if abs(lvl - last_lvl) >= 0.03:
                            last_lvl = lvl
                            internal_state.set_mouth_open(lvl)
                            if broadcast_mouth_threadsafe is not None:
                                try:
                                    broadcast_mouth_threadsafe(lvl)
                                except Exception:
                                    pass
                        env_stop.wait(0.04)
                    internal_state.set_mouth_open(0.0)
                    if broadcast_mouth_threadsafe is not None:
                        try:
                            broadcast_mouth_threadsafe(0.0)
                        except Exception:
                            pass

                env_thread = threading.Thread(target=_driver, daemon=True, name="lip_sync_env")
                env_thread.start()

            def _stop_lip_sync() -> None:
                nonlocal env_thread
                env_stop.set()
                if env_thread is not None and env_thread.is_alive():
                    env_thread.join(timeout=0.15)
                env_thread = None
                internal_state.set_mouth_open(0.0)

            # Volume ramp runs in the background: the synchronous
            # amixer/pactl/wpctl storm costs ~0.6s on Pi and would
            # otherwise stall the very first audio playback (it also
            # runs once at engine init).
            if not getattr(self, "_volume_maxed", False):
                self._volume_maxed = True
                try:
                    threading.Thread(target=set_system_volume_max, daemon=True,
                                     name="max_volume_playback").start()
                except Exception:
                    pass

            # Native 24kHz mono first: aplay/paplay go through the ALSA plug
            # layer which resamples in C far faster than scipy in Python on
            # Pi CPUs. Only pay for the scipy 44.1kHz stereo resample if the
            # native file fails on every hardware backend.
            int16_mono = np.clip(audio_arr * 32767.0, -32768, 32767).astype(np.int16)
            resampled = None

            def _write_wav(path: str, pcm: np.ndarray, channels: int, rate: int) -> None:
                import wave as _wave
                with _wave.open(path, "wb") as wf:
                    wf.setnchannels(channels)
                    wf.setsampwidth(2)
                    wf.setframerate(rate)
                    if channels == 2:
                        wf.writeframes(np.column_stack((pcm, pcm)).flatten().tobytes())
                    else:
                        wf.writeframes(pcm.tobytes())

            def _ensure_resampled() -> tuple:
                nonlocal resampled
                if resampled is not None:
                    return resampled
                try:
                    import scipy.signal
                    rs = scipy.signal.resample_poly(audio_arr, 147, 80).astype(np.float32)
                    rs16 = np.clip(rs * 32767.0, -32768, 32767).astype(np.int16)
                    resampled = (rs, rs16)
                except Exception:
                    # Pure-NumPy fallback when scipy is absent so 24kHz audio is
                    # never played back at 44.1kHz (1.84x chipmunk speed).
                    src_rate = max(8000, int(config.TTS_SAMPLE_RATE))
                    if src_rate != 44100 and len(audio_arr) > 1:
                        n_out = max(1, int(round(len(audio_arr) * 44100.0 / src_rate)))
                        x_old = np.linspace(0.0, 1.0, len(audio_arr), dtype=np.float32)
                        x_new = np.linspace(0.0, 1.0, n_out, dtype=np.float32)
                        rs = np.interp(x_new, x_old, audio_arr).astype(np.float32)
                        rs16 = np.clip(rs * 32767.0, -32768, 32767).astype(np.int16)
                        resampled = (rs, rs16)
                    else:
                        resampled = (audio_arr, int16_mono)
                return resampled

            import tempfile
            import wave
            import shutil
            import subprocess

            tmp_wav = None
            try:
                # Prefer RAM-backed /dev/shm on Linux/Pi to eliminate SD card
                # latency and write wear on every spoken sentence.
                tmp_dir = "/dev/shm" if (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)) else None
                with tempfile.NamedTemporaryFile(suffix=".wav", dir=tmp_dir, delete=False) as tf:
                    tmp_wav = tf.name

                _write_wav(tmp_wav, int16_mono, 1, int(config.TTS_SAMPLE_RATE))

                def _run_player_proc(cmd_list: List[str], timeout_s: float = 30.0) -> tuple:
                    """Run a CLI audio player with live interrupt polling + lip-sync."""
                    _start_lip_sync()
                    proc = subprocess.Popen(
                        cmd_list,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                    )
                    deadline = time.monotonic() + timeout_s
                    try:
                        while proc.poll() is None:
                            if self.interrupt_event and self.interrupt_event.is_set():
                                proc.terminate()
                                try:
                                    proc.wait(timeout=1.0)
                                except Exception:
                                    proc.kill()
                                break
                            if time.monotonic() > deadline:
                                proc.kill()
                                break
                            time.sleep(0.03)
                    finally:
                        _stop_lip_sync()
                    err_b = proc.stderr.read() if proc.stderr else b""
                    err_s = err_b.decode(errors="ignore").strip().replace("\n", " ")
                    ok = (proc.returncode == 0) or bool(self.interrupt_event and self.interrupt_event.is_set())
                    return ok, err_s

                # Method 0 (macOS): native CoreAudio afplay handles 24kHz WAV
                # directly at exact pitch/speed and supports clean barge-in.
                if not played and sys.platform == "darwin" and shutil.which("afplay"):
                    try:
                        ok, err_s = _run_player_proc(["afplay", tmp_wav])
                        if ok:
                            played = True
                            backend_used = "afplay (CoreAudio)"
                        else:
                            errors.append(f"afplay: {err_s[:80]}")
                    except Exception as ae:
                        _stop_lip_sync()
                        errors.append(f"afplay: {ae}")

                # Method 1: PulseAudio native paplay explicitly targeted to verified NON-HDMI sink
                pulse_sink = self._find_best_pulse_sink()
                if not played and pulse_sink and shutil.which("paplay"):
                    try:
                        ok, err_s = _run_player_proc(["paplay", "--device", pulse_sink, tmp_wav])
                        if ok:
                            played = True
                            backend_used = f"paplay ({pulse_sink})"
                        else:
                            errors.append(f"paplay {pulse_sink}: {err_s[:80]}")
                    except Exception as pe:
                        _stop_lip_sync()
                        errors.append(f"paplay: {pe}")

                # Method 2: ALSA aplay on prioritized non-HDMI hardware devices
                # (native 24kHz mono — plug layer resamples if needed).
                if not played and shutil.which("aplay"):
                    devices_to_try = self._find_best_alsa_devices()
                    if not devices_to_try and getattr(config, "ALLOW_HDMI_AUDIO", False):
                        devices_to_try = ["default"]

                    for dev in devices_to_try:
                        try:
                            cmd = ["aplay", "-D", dev, tmp_wav] if dev != "default" else ["aplay", tmp_wav]
                            ok, err_s = _run_player_proc(cmd)
                            if ok:
                                played = True
                                backend_used = f"aplay ({dev})"
                                break
                            else:
                                errors.append(f"aplay {dev}: {err_s[:80]}")
                        except Exception as e:
                            _stop_lip_sync()
                            errors.append(f"aplay {dev}: {e}")

                # Only now pay for 44.1kHz stereo (some DACs reject 24k mono).
                if not played:
                    _, int16_resampled = _ensure_resampled()
                    _write_wav(tmp_wav, int16_resampled, 2, 44100)

                # Method 3: sounddevice strictly targeted to non-HDMI output index
                if not played:
                    try:
                        import sounddevice as sd
                        sd_dev = None
                        all_devs = sd.query_devices()
                        # Prefer USB DAC
                        for idx, d in enumerate(all_devs):
                            if d.get("max_output_channels", 0) > 0:
                                n = d.get("name", "").lower()
                                if any(k in n for k in ("usb", "uac", "dac", "speaker", "codec")):
                                    sd_dev = idx
                                    break
                        # Then prefer Headphones / bcm2835 (non-HDMI)
                        if sd_dev is None:
                            for idx, d in enumerate(all_devs):
                                if d.get("max_output_channels", 0) > 0:
                                    n = d.get("name", "").lower()
                                    if any(k in n for k in ("headphone", "analog", "bcm2835")) and "hdmi" not in n:
                                        sd_dev = idx
                                        break
                        # On Linux, ONLY play if an explicit non-HDMI device index was found!
                        if sd_dev is not None or not sys.platform.startswith("linux"):
                            rs_float, _ = _ensure_resampled()
                            play_data = rs_float
                            rate = 44100
                            _start_lip_sync()
                            sd.play(play_data, rate, device=sd_dev)
                            sd.wait()
                            _stop_lip_sync()
                            played = True
                            backend_used = f"sounddevice (device #{sd_dev})"
                    except Exception as sde:
                        _stop_lip_sync()
                        errors.append(f"sounddevice: {sde}")


                # Method 4: ffplay / mpv fallback
                if not played:
                    for player, player_cmd in [("ffplay", ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", tmp_wav]),
                                               ("mpv", ["mpv", "--no-video", tmp_wav])]:
                        if shutil.which(player):
                            try:
                                proc = subprocess.run(player_cmd, capture_output=True, timeout=30)
                                if proc.returncode == 0:
                                    played = True
                                    backend_used = player
                                    break
                            except Exception:
                                pass

            finally:
                if tmp_wav and os.path.exists(tmp_wav):
                    try:
                        os.remove(tmp_wav)
                    except Exception:
                        pass

            if played:
                print(f"[speech] 🔊 audio played via {backend_used}")
            else:
                print(f"[speech] ⚠️ all audio playback attempts failed. Errors: {'; '.join(errors)}", file=sys.stderr)
                # Visual fallback: keep mouth animation running for the duration of the speech
                duration = max(1.5, len(audio_arr) / config.TTS_SAMPLE_RATE)
                t0 = time.time()
                while time.time() - t0 < duration:
                    if self.interrupt_event and self.interrupt_event.is_set():
                        break
                    time.sleep(0.05)
        except Exception as e:
            print(f"[speech] playback exception: {e}", file=sys.stderr)
        finally:
            internal_state.set_playing_audio(False)
            try:
                from src.ui.server import broadcast_state_threadsafe
                broadcast_state_threadsafe()
            except Exception:
                pass
        return played

    def speak(self, text: str, speed: float = 1.0) -> bool:
        spoken_text = clean_for_speech(text)
        if not spoken_text:
            return False

        if self.interrupt_event:
            self.interrupt_event.clear()
        if self.speaking_event:
            self.speaking_event.set()

        played = False
        try:
            audio = self._synthesize(spoken_text, speed=speed)
            if audio is None:
                print(f"[speech] ⚠️ TTS synthesis returned no audio for: '{spoken_text[:40]}...'", file=sys.stderr)
                return False
            print(f"[speech] synthesized {len(audio)} samples ({len(audio)/config.TTS_SAMPLE_RATE:.1f}s), playing...")
            if not (self.interrupt_event and self.interrupt_event.is_set()):
                played = self._play_audio(audio)
        except Exception as e:
            print(f"[speech] TTS speak error: {e}", file=sys.stderr)
        finally:
            if self.speaking_event:
                self.speaking_event.clear()
        return played

