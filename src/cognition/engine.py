
import os
import re
import sys
import threading
import time
from typing import Any, Dict, Generator, List, Optional, Union


from src import config

# Global heavy-compute gate: LLM inference and TTS synthesis must never run
# concurrently. On Pi 4 both libraries (llama.cpp OpenMP + onnxruntime) spawn
# full thread pools; overlapping them oversubscribes the 4 cores ~3x, and the
# resulting current spikes brown out marginal PSUs (under-voltage -> SIGSEGV).
# TTS *playback* (paplay/aplay subprocess) stays concurrent — only synthesis
# and inference serialize. Must be re-entrant for nested engine calls.
_HEAVY_COMPUTE_LOCK = threading.RLock()


def heavy_compute():
    """Context manager acquiring the heavy-compute gate."""
    return _HEAVY_COMPUTE_LOCK

_OPEN_TAGS = {"<think>": "</think>", "<thought>": "</thought>"}
_MAX_TAG_LEN = max(len(t) for t in list(_OPEN_TAGS.keys()) + list(_OPEN_TAGS.values()))


def _strip_thinking(text: str) -> str:
    if not text:
        return ""
    for open_t, close_t in _OPEN_TAGS.items():
        while open_t in text:
            if close_t in text:
                pattern = re.escape(open_t) + r".*?" + re.escape(close_t)
                text = re.sub(pattern, "", text, flags=re.DOTALL).strip()
            else:
                text = text.split(open_t)[0].strip()
    return text


def _strip_thinking_from_stream(token_iter: Generator[str, None, None]) -> Generator[str, None, None]:
    buf = ""
    active_close_tag = None

    for token in token_iter:
        buf += token
        while True:
            if active_close_tag is None:
                earliest_idx = -1
                matched_open = None
                for open_t in _OPEN_TAGS:
                    idx = buf.find(open_t)
                    if idx != -1 and (earliest_idx == -1 or idx < earliest_idx):
                        earliest_idx = idx
                        matched_open = open_t

                if earliest_idx == -1:
                    safe = buf[:-_MAX_TAG_LEN] if len(buf) > _MAX_TAG_LEN else ""
                    if safe:
                        yield safe
                        buf = buf[len(safe):]
                    break
                else:
                    if earliest_idx > 0:
                        yield buf[:earliest_idx]
                    buf = buf[earliest_idx + len(matched_open):]
                    active_close_tag = _OPEN_TAGS[matched_open]
            else:
                idx = buf.find(active_close_tag)
                if idx == -1:
                    discard_up_to = max(0, len(buf) - len(active_close_tag))
                    buf = buf[discard_up_to:]
                    break
                else:
                    buf = buf[idx + len(active_close_tag):]
                    active_close_tag = None

    if buf and active_close_tag is None:
        yield buf


def _strip_roleplay_and_markdown(text: str) -> str:
    """Strip *stage directions* and inline markdown outside fenced code blocks."""
    if not text:
        return text
    if "```" in text:
        # Preserve fenced code blocks untouched; clean only prose segments.
        parts = re.split(r'(```.*?```)', text, flags=re.DOTALL)
        for i in range(0, len(parts), 2):
            parts[i] = _strip_roleplay_and_markdown(parts[i])
        return "".join(parts).strip()
    # Unwrap **bold** first so emphasis stays spoken.
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
    # Remove multi-word *stage directions* (e.g. *rolls closer and grins.*).
    text = re.sub(r'\*[^*\n]{2,120}\*', lambda m: '' if len(m.group(0).split()) >= 3 or m.group(0).endswith('.*') or m.group(0).endswith('!*') else m.group(0).strip('*'), text)
    text = re.sub(r'[ \t]{2,}', ' ', text).strip()
    return text


def clean_companion_reply(text: str, user_input: Optional[str] = None) -> str:
    if not text:
        return text
    orig = text
    text = _strip_roleplay_and_markdown(text)
    while True:
        prev = text
        text = re.sub(r'^(?:friend said|user said|user|karma|friend)[!:,.\s\"-]*', '', text, flags=re.IGNORECASE).strip()
        text = re.sub(r'^(?:hello|hi|hey)(?: there)?[!,.]?\s*how can i (?:assist|help) you(?: today)?\??', "Hey! What's up?", text, flags=re.IGNORECASE).strip()
        text = re.sub(r'how can i (?:assist|help) you(?: today)?\??', "what's up?", text, flags=re.IGNORECASE).strip()
        text = re.sub(r'^as (?:an? )?(?:ai|artificial intelligence|language model|human friend|friend|machine)[^.!?\n]*(?:[.,!?]|\b(?:but|however),?)\s*', '', text, flags=re.IGNORECASE).strip()
        text = re.sub(r'^i (?:do not|don\'t) have (?:personal )?(?:preferences|emotions|feelings)[^.!?\n]*(?:[.,!?]|\b(?:but|however),?)\s*', '', text, flags=re.IGNORECASE).strip()
        text = re.sub(r'^(?:however|but),?\s*', '', text, flags=re.IGNORECASE).strip()
        if text == prev:
            break

    # Strip bilingual / translation leakage
    is_ar_user = any('\u0600' <= ch <= '\u06FF' for ch in user_input) if user_input else False
    if is_ar_user:
        # Guard against stray Hebrew yod (י) LLM slip inside diacritized Arabic.
        text = text.replace("\u05d9", "ي")
        m = re.search(r'\*?بالعامية(?: المصرية)?:\*?\s*(.+)$', text, flags=re.DOTALL | re.IGNORECASE)
        if m:
            text = m.group(1).strip()
    else:
        text = re.sub(r'\n+\s*\*?بالعامية(?: المصرية)?:\*?.*$', '', text, flags=re.DOTALL | re.IGNORECASE).strip()
        text = re.sub(r'\n+\s*(?:In Egyptian Arabic|Egyptian Arabic|Arabic translation):\s*.*$', '', text, flags=re.DOTALL | re.IGNORECASE).strip()

    if text and text != orig:
        text = text[0].upper() + text[1:]
    return text


class LocalEngine:

    def __init__(self, model_path: Optional[str] = None):
        from llama_cpp import Llama
        self.model_path = model_path or getattr(config, "MODEL_PATH", "")

        if not os.path.exists(self.model_path):
            repo = getattr(config, "HF_REPO", "Qwen/Qwen2.5-0.5B-Instruct-GGUF")
            filename = getattr(config, "HF_FILENAME", "qwen2.5-0.5b-instruct-q4_k_m.gguf")
            print(f"[llm] model file not found at {self.model_path} -- downloading {filename} from {repo}...")
            try:
                from huggingface_hub import hf_hub_download
                parent_dir = os.path.dirname(self.model_path)
                if parent_dir:
                    os.makedirs(parent_dir, exist_ok=True)
                downloaded = hf_hub_download(repo_id=repo, filename=filename, local_dir=parent_dir)
                self.model_path = downloaded
                print(f"[llm] download complete: {self.model_path}")
            except Exception as e:
                raise FileNotFoundError(f"Could not load or download model at {self.model_path}: {e}")

        threads = getattr(config, "N_THREADS", 4)
        draft_model = None
        spec_mode = str(getattr(config, "SPECULATIVE_DECODING", "none")).lower()
        is_arm_linux = sys.platform.startswith("linux") and (
            hasattr(os, "uname") and any(a in os.uname().machine.lower() for a in ("arm", "aarch"))
        )
        if spec_mode == "prompt_lookup" and not is_arm_linux:
            try:
                from llama_cpp.llama_speculative import LlamaPromptLookupDecoding
                ngram_size = getattr(config, "SPECULATIVE_NGRAM_SIZE", 2)
                num_pred = getattr(config, "SPECULATIVE_NUM_PRED_TOKENS", 8)
                draft_model = LlamaPromptLookupDecoding(max_ngram_size=ngram_size, num_pred_tokens=num_pred)
                config.log_debug(f"[llm] enabled Prompt-Lookup Speculative Decoding (ngram={ngram_size}, pred_tokens={num_pred})")
            except Exception as e:
                config.log_debug(f"[llm] speculative decoding init note: {e}")

        import llama_cpp
        type_k = llama_cpp.GGML_TYPE_Q8_0 if getattr(config, "KV_CACHE_TYPE", "q8_0") == "q8_0" else llama_cpp.GGML_TYPE_F16
        type_v = llama_cpp.GGML_TYPE_Q8_0 if getattr(config, "KV_CACHE_TYPE", "q8_0") == "q8_0" else llama_cpp.GGML_TYPE_F16

        # Flash attention is only supported on CUDA or Apple Silicon MPS; never on ARM CPU
        gpu_device = getattr(config, "_DEFAULT_YOLO_DEVICE", "cpu")
        flash_attn = getattr(config, "FLASH_ATTN", False) if gpu_device in ("mps", "cuda") else False
        n_gpu_layers = getattr(config, "N_GPU_LAYERS", 0) if gpu_device in ("mps", "cuda") else 0

        try:
            self.llm = Llama(
                model_path=self.model_path,
                n_ctx=getattr(config, "CTX_SIZE", 2048),
                n_batch=getattr(config, "N_BATCH", 512),
                n_threads=threads,
                n_threads_batch=threads,
                n_gpu_layers=n_gpu_layers,
                type_k=type_k,
                type_v=type_v,
                flash_attn=flash_attn,
                draft_model=draft_model,
                verbose=False,
            )
        except Exception as e_init:
            config.log_debug(f"[llm] Llama initial load note ({e_init}), retrying with safe CPU defaults...")
            self.llm = Llama(
                model_path=self.model_path,
                n_ctx=min(getattr(config, "CTX_SIZE", 2048), 2048),
                n_batch=min(getattr(config, "N_BATCH", 512), 256),
                n_threads=threads,
                n_threads_batch=threads,
                n_gpu_layers=0,
                flash_attn=False,
                draft_model=None,
                verbose=False,
            )
        self.stop_tokens = ["<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<start_of_turn>"]

        import atexit
        atexit.register(self.close)

    def close(self) -> None:
        if hasattr(self, "llm") and self.llm is not None:
            try:
                self.llm.close()
            except Exception:
                pass
            self.llm = None

    def _format_prompt(self, system_prompt: str, user_prompt: str, history: Optional[List[Dict[str, str]]] = None) -> str:
        prompt = f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        if history:
            for turn in history:
                role = turn.get("role", "user")
                content = turn.get("content", "").strip()
                if content:
                    prompt += f"<|im_start|>{role}\n{content}<|im_end|>\n"
        prompt += f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        prompt += "<|im_start|>assistant\n"
        return prompt

    def chat(self, system_prompt: str, user_prompt: str, max_tokens: int = 160,
             temperature: float = 0.7, history: Optional[List[Dict[str, str]]] = None) -> str:
        if self.llm is None:
            return ""
        # Collect via the streaming path so telemetry records an honest
        # TTFT + decode-only tok/s (the old non-streaming call lumped slow
        # prompt processing into "TPS"). Sampling params identical.
        # Serialized against TTS synthesis via the heavy-compute gate.
        parts: List[str] = []
        t0 = time.time()
        first = 0.0
        with heavy_compute():
            for tok in self.stream_chat(system_prompt, user_prompt, max_tokens=max_tokens,
                                        temperature=temperature, history=history):
                if not first:
                    first = time.time()
                parts.append(tok)
        text = "".join(parts).strip()
        try:
            from src.ui import telemetry as _telemetry
            # stream_chat already recorded TTFT/decode; ensure non-stream
            # callers without a running loop still get a sane entry.
            if not first:
                _telemetry.record_llm(time.time() - t0, time.time() - t0,
                                      max(1, len(text) // 4))
        except Exception:
            pass
        return clean_companion_reply(_strip_thinking(text).strip())

    def stream_chat(self, system_prompt: str, user_prompt: str, max_tokens: int = 160,
                    temperature: float = 0.7, history: Optional[List[Dict[str, str]]] = None) -> Generator[str, None, None]:
        if self.llm is None:
            return
        prompt = self._format_prompt(system_prompt, user_prompt, history=history)

        _t0 = time.time()
        _first = [0.0]
        _count = [0]

        def raw_tokens():
            with config.SilenceStderrFD():
                stream = self.llm(
                    prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=getattr(config, "DEFAULT_TOP_P", 0.90),
                    repeat_penalty=getattr(config, "DEFAULT_REPEAT_PENALTY", 1.05),
                    frequency_penalty=getattr(config, "DEFAULT_FREQUENCY_PENALTY", 0.0),
                    presence_penalty=getattr(config, "DEFAULT_PRESENCE_PENALTY", 0.0),
                    stop=self.stop_tokens,
                    stream=True
                )
                for chunk in stream:
                    if not _first[0]:
                        _first[0] = time.time()
                    _count[0] += 1
                    yield chunk["choices"][0]["text"]
            try:
                from src.ui import telemetry as _telemetry
                _telemetry.record_llm((_first[0] or time.time()) - _t0,
                                      time.time() - _t0, max(1, _count[0]))
            except Exception:
                pass

        yield from _strip_thinking_from_stream(raw_tokens())



class GroqEngine:

    def __init__(self, model_name: Optional[str] = None, api_key: Optional[str] = None):
        raw = model_name or getattr(config, "GROQ_MODEL", "openai/gpt-oss-20b")
        self.model = f"openai/{raw}" if raw in ("gpt-oss-20b", "gpt-oss-120b", "gpt-oss-safeguard-20b") else raw
        self._explicit_key = api_key is not None
        self.api_key = (api_key if self._explicit_key else os.environ.get("GROQ_API_KEY", "")).strip()
        self._client_key = ""
        self.client = None
        self.timeout = float(getattr(config, "GROQ_TIMEOUT", 8.0))

        if not self.api_key:
            # Fail fast: no network attempt without a key. SwitchableEngine
            # falls back to local immediately instead of paying a timeout.
            config.log_debug("[groq] no GROQ_API_KEY — engine will return empty (fast fallback to local)")
            return

        self._init_client(self.api_key)

    def _init_client(self, key: str) -> None:
        self.client = None
        self._client_key = ""
        if not key:
            return
        try:
            from groq import Groq
            # Single short timeout: a dead network must not stall every
            # utterance, then pay a second full local inference as fallback.
            try:
                self.client = Groq(api_key=key, timeout=self.timeout)
            except TypeError:
                self.client = Groq(api_key=key)
            self._client_key = key
            config.log_debug(f"[llm] Groq engine initialized with model: {self.model}")

        except Exception as e:
            try:
                from openai import OpenAI
                self.client = OpenAI(
                    base_url="https://api.groq.com/openai/v1",
                    api_key=key,
                    timeout=self.timeout,
                )
                self._client_key = key
                config.log_debug(f"[llm] Groq OpenAI-compatible client initialized with model: {self.model}")
            except Exception as e2:
                config.log_debug(f"[llm] Groq client init note: {e2}")

    def _build_groq_messages(self, system_prompt: str, user_prompt: str,
                             history: Optional[List[Dict[str, str]]] = None) -> List[Dict[str, str]]:
        msgs = [{"role": "system", "content": system_prompt}]
        if history:
            for turn in history:
                if turn.get("content"):
                    msgs.append({"role": turn.get("role", "user"), "content": turn["content"]})
        msgs.append({"role": "user", "content": user_prompt})
        return msgs

    def _has_key(self) -> bool:
        # Re-read env each call so dashboard key updates apply without restart.
        if self._explicit_key:
            return bool(self.api_key and self.client is not None)
        env_key = os.environ.get("GROQ_API_KEY", "").strip()
        if not env_key:
            return False
        if env_key != self._client_key or self.client is None:
            self.api_key = env_key
            self._init_client(env_key)
        return self.client is not None

    def _create_kwargs(self, budget: int, temperature: float, stream: bool = False) -> Dict[str, Any]:
        # Prefer max_completion_tokens (new Groq API); fall back to max_tokens
        # only on TypeError (old SDK), never with a second network call.
        base: Dict[str, Any] = {
            "model": self.model,
            "temperature": temperature,
        }
        # gpt-oss reasoning models think out loud before answering — default
        # effort burns hundreds of hidden tokens (≈ seconds) while the robot
        # screen stays blank. "low" keeps answers instant; quality is fine
        # for 1-2 sentence companion replies.
        if "gpt-oss" in str(self.model):
            base["reasoning_effort"] = "low"
        if stream:
            base["stream"] = True
        return base

    def _budget(self, max_tokens: int) -> int:
        # gpt-oss reasoning models burn ~50 hidden reasoning tokens before
        # the answer — a tiny budget (e.g. 20-75) starves the answer and
        # returns empty. Groq bills caps, not targets (0.06s either way),
        # so give reasoning models headroom; others use the caller's budget.
        want = max(1, int(max_tokens))
        if "gpt-oss" in str(self.model):
            return max(want, 1024)
        return want

    def chat(self, system_prompt: str, user_prompt: str, max_tokens: int = 160,
             temperature: float = 0.7, history: Optional[List[Dict[str, str]]] = None) -> str:
        if not self._has_key() or not self.client:
            config.log_debug("[groq] client not initialized (set GROQ_API_KEY)")
            return ""
        budget = self._budget(max_tokens)
        t0 = time.time()
        msgs = self._build_groq_messages(system_prompt, user_prompt, history=history)
        try:
            try:
                response = self.client.chat.completions.create(
                    **self._create_kwargs(budget, temperature),
                    messages=msgs,
                    max_completion_tokens=budget,
                    timeout=self.timeout,
                )
            except TypeError:
                # Old SDK without max_completion_tokens/timeout kwargs.
                try:
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=msgs,
                        max_tokens=budget,
                        temperature=temperature,
                    )
                except TypeError:
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=msgs,
                        max_tokens=budget,
                        temperature=temperature,
                    )
            text = response.choices[0].message.content or ""
            try:
                from src.ui import telemetry as _telemetry
                usage = getattr(response, "usage", None)
                done = int(getattr(usage, "completion_tokens", 0) or max(1, len(text) // 4))
                _telemetry.record_llm(time.time() - t0, time.time() - t0, done)
            except Exception:
                pass
            return clean_companion_reply(_strip_thinking(text).strip())
        except Exception as e:
            # Single attempt only — no second network call. Caller
            # (SwitchableEngine) falls back to local immediately.
            config.log_debug(f"[groq] chat error: {e}")
            return ""

    def stream_chat(self, system_prompt: str, user_prompt: str, max_tokens: int = 160,
                    temperature: float = 0.7, history: Optional[List[Dict[str, str]]] = None) -> Generator[str, None, None]:
        if not self._has_key() or not self.client:
            config.log_debug("[groq] client not initialized (set GROQ_API_KEY)")
            return

        budget = self._budget(max_tokens)
        groq_msgs = self._build_groq_messages(system_prompt, user_prompt, history=history)
        _t0 = time.time()
        _first = [0.0]
        _count = [0]

        def raw_tokens():
            try:
                try:
                    _stream_kwargs: Dict[str, Any] = {
                        "model": self.model,
                        "messages": groq_msgs,
                        "max_completion_tokens": budget,
                        "temperature": temperature,
                        "stream": True,
                        "timeout": self.timeout,
                    }
                    if "gpt-oss" in str(self.model):
                        _stream_kwargs["reasoning_effort"] = "low"
                    stream = self.client.chat.completions.create(**_stream_kwargs)
                except TypeError:
                    stream = self.client.chat.completions.create(
                        model=self.model,
                        messages=groq_msgs,
                        max_tokens=budget,
                        temperature=temperature,
                        stream=True,
                    )
                for chunk in stream:
                    if chunk.choices and len(chunk.choices) > 0:
                        delta = getattr(chunk.choices[0], "delta", None)
                        content = getattr(delta, "content", None) if delta else None
                        if content:
                            if not _first[0]:
                                _first[0] = time.time()
                            _count[0] += 1
                            yield content
            except Exception as e:
                # Single attempt only — no second stream (was doubling tail latency).
                config.log_debug(f"[groq] stream error: {e}")
                return

        for tok in _strip_thinking_from_stream(raw_tokens()):
            yield tok
        try:
            from src.ui import telemetry as _telemetry
            _telemetry.record_llm((_first[0] or time.time()) - _t0,
                                  time.time() - _t0, max(1, _count[0]))
        except Exception:
            pass

    def close(self) -> None:
        pass



_GEMINI_FALLBACK_MODELS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")


def _gemini_model_unavailable(err: str) -> bool:
    """True when the API says the requested model no longer exists/is retired."""
    msg = (err or "").lower()
    return any(n in msg for n in (
        "no longer available", "not found", "does not exist", "unsupported",
        "not supported", "decommission", "shut down", "retired",
        "invalid model", "unknown model", "404",
    ))


def _gemini_transient_error(err: str) -> bool:
    """True on transient server/quota errors where a sibling model can answer."""
    msg = (err or "").lower()
    return any(n in msg for n in (
        "503", "504", "429", "deadline_exceeded", "deadline expired",
        "unavailable", "overloaded", "high demand", "resource_exhausted",
        "quota", "timed out", "timeout",
    ))


def _gemini_candidate_models(current: str) -> List[str]:
    cur = str(current or "").strip()
    out = [cur] if cur else []
    for fb in _GEMINI_FALLBACK_MODELS:
        if fb not in out:
            out.append(fb)
    return out


class GeminiEngine:
    """Cognition via Google Gemini (default: gemini-3.5-flash-lite).

    All inference happens in the cloud, so the Pi 4 only pays network
    latency — no local model load, no CPU/thermal contention. Uses the
    official ``google-genai`` SDK with single-attempt timeouts; the
    SwitchableEngine falls back to Groq/local on any empty response.
    """

    def __init__(self, model_name: Optional[str] = None, api_key: Optional[str] = None):
        self.model = (model_name or getattr(config, "GEMINI_MODEL", "gemini-3.5-flash-lite")).strip()
        self._explicit_key = api_key is not None
        self.api_key = (api_key if self._explicit_key
                        else (os.environ.get("GEMINI_API_KEY", "")
                              or os.environ.get("GOOGLE_API_KEY", ""))).strip()
        self._client_key = ""
        self.client = None
        self._types = None
        self.timeout = float(getattr(config, "GEMINI_TIMEOUT", 15.0))

        if not self.api_key:
            config.log_debug("[gemini] no GEMINI_API_KEY — engine returns empty (fast fallback)")
            return

        self._init_client(self.api_key)

    def _init_client(self, key: str) -> None:
        self.client = None
        self._client_key = ""
        if not key:
            return
        try:
            from google import genai
            from google.genai import types
            self._types = types
            http_options = types.HttpOptions(
                api_version=getattr(config, "GEMINI_API_VERSION", "v1beta"),
                timeout=int(self.timeout * 1000),
            )
            self.client = genai.Client(api_key=key, http_options=http_options)
            self._client_key = key
            config.log_debug(f"[llm] Gemini engine initialized with model: {self.model}")
        except Exception as e:
            config.log_debug(f"[llm] Gemini client init note: {e}")

    def _has_key(self) -> bool:
        if self._explicit_key:
            return bool(self.api_key and self.client is not None)
        env_key = (os.environ.get("GEMINI_API_KEY", "")
                   or os.environ.get("GOOGLE_API_KEY", "")).strip()
        if not env_key:
            return False
        if env_key != self._client_key or self.client is None:
            self.api_key = env_key
            self._init_client(env_key)
        return self.client is not None

    @staticmethod
    def _contents(user_prompt: str,
                  history: Optional[List[Dict[str, str]]] = None) -> str:
        if not history:
            return user_prompt
        lines: List[str] = []
        for turn in history:
            content = (turn.get("content") or "").strip()
            if not content:
                continue
            role = turn.get("role", "user")
            lines.append(f"{role}: {content}")
        lines.append(f"user: {user_prompt}")
        return "\n".join(lines)

    def _config(self, system_prompt: str, max_tokens: int, temperature: float,
                model: Optional[str] = None):
        types = self._types
        model = model or self.model
        kwargs: Dict[str, Any] = dict(
            system_instruction=system_prompt,
            temperature=float(temperature),
            top_p=getattr(config, "DEFAULT_TOP_P", 0.90),
            max_output_tokens=max(1, int(max_tokens)),
        )
        # 2.5 Flash-Lite accepts thinking_budget=0; 3.x models reject
        # thinking_budget=0 (400) and instead use thinking_level="MINIMAL" to
        # prevent hidden thought tokens from truncating short replies or
        # stalling latency.
        model_l = str(model).lower()
        if model_l.startswith("gemini-2.5") and "lite" in model_l:
            try:
                kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            except Exception:
                pass
        elif model_l.startswith("gemini-3") or "flash-lite-latest" in model_l:
            try:
                kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="MINIMAL")
            except Exception:
                pass
        try:
            return types.GenerateContentConfig(**kwargs)
        except (TypeError, ValueError):
            # Older SDKs / models without thinking support: drop the field.
            kwargs.pop("thinking_config", None)
            return types.GenerateContentConfig(**kwargs)

    def chat(self, system_prompt: str, user_prompt: str, max_tokens: int = 160,
             temperature: float = 0.7, history: Optional[List[Dict[str, str]]] = None) -> str:
        if not self._has_key() or not self.client:
            config.log_debug("[gemini] client not initialized (set GEMINI_API_KEY)")
            return ""
        t0 = time.time()
        models = _gemini_candidate_models(self.model)
        permanent_switch = False
        for model in models:
            try:
                response = self.client.models.generate_content(
                    model=model,
                    contents=self._contents(user_prompt, history),
                    config=self._config(system_prompt, max_tokens, temperature, model=model),
                )
                text = (getattr(response, "text", "") or "").strip()
                if permanent_switch:
                    self.model = model
                try:
                    from src.ui import telemetry as _telemetry
                    usage = getattr(response, "usage_metadata", None)
                    done = int(getattr(usage, "candidates_token_count", 0) or max(1, len(text) // 4))
                    _telemetry.record_llm(time.time() - t0, time.time() - t0, done)
                except Exception:
                    pass
                return clean_companion_reply(_strip_thinking(text).strip())
            except Exception as e:
                err_s = str(e)
                if _gemini_model_unavailable(err_s) and model != models[-1]:
                    permanent_switch = True
                    config.log_debug(
                        f"[gemini] {model} unavailable; retrying with next fallback")
                    continue
                if _gemini_transient_error(err_s) and model != models[-1]:
                    config.log_debug(
                        f"[gemini] {model} transient error ({err_s[:80]}); retrying with next fallback")
                    continue
                config.log_debug(f"[gemini] chat error: {e}")
                return ""
        return ""

    def stream_chat(self, system_prompt: str, user_prompt: str, max_tokens: int = 160,
                    temperature: float = 0.7, history: Optional[List[Dict[str, str]]] = None) -> Generator[str, None, None]:
        if not self._has_key() or not self.client:
            config.log_debug("[gemini] client not initialized (set GEMINI_API_KEY)")
            return

        _t0 = time.time()
        _first = [0.0]
        _count = [0]

        models = _gemini_candidate_models(self.model)

        def raw_tokens():
            permanent_switch = False
            for model in models:
                yielded = False
                try:
                    stream = self.client.models.generate_content_stream(
                        model=model,
                        contents=self._contents(user_prompt, history),
                        config=self._config(system_prompt, max_tokens, temperature, model=model),
                    )
                    for chunk in stream:
                        text = getattr(chunk, "text", None)
                        if text:
                            if not _first[0]:
                                _first[0] = time.time()
                            _count[0] += 1
                            yielded = True
                            yield text
                    if yielded and permanent_switch:
                        self.model = model
                    return
                except Exception as e:
                    err_s = str(e)
                    if not yielded and _gemini_model_unavailable(err_s) and model != models[-1]:
                        permanent_switch = True
                        config.log_debug(
                            f"[gemini] stream {model} unavailable; retrying with next fallback")
                        continue
                    if not yielded and _gemini_transient_error(err_s) and model != models[-1]:
                        config.log_debug(
                            f"[gemini] stream {model} transient error ({err_s[:80]}); retrying with next fallback")
                        continue
                    config.log_debug(f"[gemini] stream error: {e}")
                    return

        yield from _strip_thinking_from_stream(raw_tokens())
        if _count[0] > 0:
            try:
                from src.ui import telemetry as _telemetry
                _telemetry.record_llm((_first[0] or time.time()) - _t0,
                                      time.time() - _t0, max(1, _count[0]))
            except Exception:
                pass

    def close(self) -> None:
        pass


def _gemini_key_present() -> bool:
    return bool((os.environ.get("GEMINI_API_KEY", "")
                 or os.environ.get("GOOGLE_API_KEY", "")).strip())


def _groq_key_present() -> bool:
    return bool(os.environ.get("GROQ_API_KEY", "").strip())


class SwitchableEngine:
    """Thread-safe engine wrapper that switches between Gemini (primary),
    Groq (cloud fallback) and LocalEngine (offline GGUF) at runtime.

    The active provider is tried first; on an empty/failed response the
    remaining cloud provider is tried, then local. Local is only loaded
    when every cloud path fails, so a healthy Gemini key means zero local
    model load on the Pi 4.
    """

    def __init__(self, use_groq: Optional[bool] = None, groq_model: Optional[str] = None,
                 use_gemini: Optional[bool] = None, gemini_model: Optional[str] = None):
        self._lock = threading.RLock()
        self._local_engine: Optional[LocalEngine] = None
        self._groq_engine: Optional[GroqEngine] = None
        self._gemini_engine: Optional[GeminiEngine] = None
        # Explicit use_groq/use_gemini args win; auto-enable Gemini only when
        # the caller gave no explicit provider (main.py does this), so legacy
        # create_switchable_engine(use_groq=False) still means local-only.
        if use_gemini is None:
            init_gemini = getattr(config, "USE_GEMINI", False) and use_groq is None
        else:
            init_gemini = bool(use_gemini)
        init_groq = getattr(config, "USE_GROQ", False) if use_groq is None else bool(use_groq)
        if init_gemini and _gemini_key_present():
            self._active_provider = "gemini"
        elif init_groq and _groq_key_present():
            self._active_provider = "groq"
        elif init_groq:
            self._active_provider = "groq"
        elif init_gemini:
            self._active_provider = "gemini"
        else:
            self._active_provider = "local"
        raw = groq_model or getattr(config, "GROQ_MODEL", "openai/gpt-oss-20b")
        self._groq_model = f"openai/{raw}" if raw in ("gpt-oss-20b", "gpt-oss-120b", "gpt-oss-safeguard-20b") else raw
        self._gemini_model = (gemini_model or getattr(config, "GEMINI_MODEL", "gemini-3.5-flash-lite")).strip()

    @property
    def active_provider(self) -> str:
        with self._lock:
            return self._active_provider

    @property
    def is_groq(self) -> bool:
        with self._lock:
            return self._active_provider == "groq"

    @property
    def is_gemini(self) -> bool:
        with self._lock:
            return self._active_provider == "gemini"

    @property
    def active_model_name(self) -> str:
        with self._lock:
            if self._active_provider == "gemini":
                return getattr(self._gemini_engine, "model",
                               getattr(config, "GEMINI_MODEL", self._gemini_model))
            if self._active_provider == "groq":
                return getattr(self._groq_engine, "model", getattr(config, "GROQ_MODEL", self._groq_model))
            return os.path.basename(getattr(config, "MODEL_PATH", "model.gguf") or "model.gguf")

    def _get_engine(self, provider: str) -> Union[LocalEngine, GroqEngine, GeminiEngine]:
        if provider == "gemini":
            if self._gemini_engine is None:
                current_model = self._gemini_model or getattr(config, "GEMINI_MODEL", "gemini-3.5-flash-lite")
                self._gemini_engine = GeminiEngine(model_name=current_model)
            return self._gemini_engine
        if provider == "groq":
            if self._groq_engine is None:
                current_model = self._groq_model or getattr(config, "GROQ_MODEL", "openai/gpt-oss-20b")
                self._groq_engine = GroqEngine(model_name=current_model)
            return self._groq_engine
        if self._local_engine is None:
            self._local_engine = LocalEngine()
        return self._local_engine

    def warmup_gemini(self) -> None:
        """Build the Gemini client ahead of the first turn (background-safe)."""
        if not _gemini_key_present():
            return
        with self._lock:
            if self._gemini_engine is None:
                self._get_engine("gemini")

    def _provider_order(self, active: str) -> List[str]:
        order: List[str] = [active]
        if "gemini" not in order and _gemini_key_present():
            order.append("gemini")
        if "groq" not in order and _groq_key_present():
            order.append("groq")
        if "local" not in order:
            order.append("local")
        return order

    def switch(self, provider: str, groq_model: Optional[str] = None,
               gemini_model: Optional[str] = None) -> None:
        with self._lock:
            if provider not in ("gemini", "groq", "local"):
                raise ValueError(f"Invalid engine provider: {provider}")
            if gemini_model:
                self._gemini_model = gemini_model.strip()
                config.GEMINI_MODEL = self._gemini_model
            if groq_model:
                val = groq_model.strip()
                normalized = f"openai/{val}" if val in ("gpt-oss-20b", "gpt-oss-120b", "gpt-oss-safeguard-20b") else val
                self._groq_model = normalized
                config.GROQ_MODEL = normalized
            if provider == "gemini":
                target_model = self._gemini_model or getattr(config, "GEMINI_MODEL", "gemini-3.5-flash-lite")
                cur_key = (os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")).strip()
                if (self._gemini_engine is None
                        or getattr(self._gemini_engine, "model", "") != target_model
                        or (cur_key and getattr(self._gemini_engine, "api_key", "") != cur_key)):
                    self._gemini_engine = GeminiEngine(model_name=target_model)
            elif provider == "groq":
                target_model = self._groq_model or getattr(config, "GROQ_MODEL", "openai/gpt-oss-20b")
                cur_key = os.environ.get("GROQ_API_KEY", "").strip()
                if (self._groq_engine is None
                        or getattr(self._groq_engine, "model", "") != target_model
                        or (cur_key and getattr(self._groq_engine, "api_key", "") != cur_key)):
                    self._groq_engine = GroqEngine(model_name=target_model)
            elif provider == "local":
                if self._local_engine is None:
                    self._local_engine = LocalEngine()
            config.USE_GEMINI = (provider == "gemini")
            config.USE_GROQ = (provider == "groq")
            self._active_provider = provider

    def sync_with_config(self) -> None:
        with self._lock:
            if getattr(config, "USE_GEMINI", False) and _gemini_key_present():
                target_provider = "gemini"
            elif getattr(config, "USE_GROQ", False):
                target_provider = "groq"
            else:
                target_provider = "local"
            target_gemini = getattr(config, "GEMINI_MODEL", self._gemini_model)
            target_groq = getattr(config, "GROQ_MODEL", self._groq_model)
            needs_switch = (
                target_provider != self._active_provider
                or (target_provider == "gemini" and getattr(self._gemini_engine, "model", "") != target_gemini)
                or (target_provider == "groq" and getattr(self._groq_engine, "model", "") != target_groq)
            )
            if needs_switch:
                self.switch(target_provider, groq_model=target_groq, gemini_model=target_gemini)

    def _chat_once(self, provider: str, system_prompt: str, user_prompt: str,
                   max_tokens: int, temperature: float,
                   history: Optional[List[Dict[str, str]]]) -> str:
        try:
            with self._lock:
                eng = self._get_engine(provider)
        except Exception as eg_err:
            config.log_debug(f"[SwitchableEngine] {provider} init failed: {eg_err}")
            return ""
        try:
            return eng.chat(system_prompt, user_prompt, max_tokens=max_tokens,
                            temperature=temperature, history=history) or ""
        except Exception as e:
            config.log_debug(f"[SwitchableEngine] {provider} chat exception: {e}")
            return ""

    def chat(self, system_prompt: str, user_prompt: str, max_tokens: int = 160,
             temperature: float = 0.7, history: Optional[List[Dict[str, str]]] = None) -> str:
        with self._lock:
            active = self._active_provider
        for provider in self._provider_order(active):
            res = self._chat_once(provider, system_prompt, user_prompt, max_tokens,
                                  temperature, history)
            if res and res.strip():
                return res
            if provider != active:
                config.log_debug(f"[SwitchableEngine] fallback provider {provider} returned empty")
        return ""

    def stream_chat(self, system_prompt: str, user_prompt: str, max_tokens: int = 160,
                    temperature: float = 0.7, history: Optional[List[Dict[str, str]]] = None) -> Generator[str, None, None]:
        with self._lock:
            active = self._active_provider
        for provider in self._provider_order(active):
            try:
                with self._lock:
                    eng = self._get_engine(provider)
            except Exception as eg_err:
                config.log_debug(f"[SwitchableEngine] {provider} stream init failed: {eg_err}")
                continue

            yielded_any = False
            try:
                for token in eng.stream_chat(system_prompt, user_prompt, max_tokens=max_tokens,
                                             temperature=temperature, history=history):
                    yielded_any = True
                    yield token
            except Exception as e:
                config.log_debug(f"[SwitchableEngine] {provider} stream exception: {e}")
            if yielded_any:
                return
            if provider != active:
                config.log_debug(f"[SwitchableEngine] fallback provider {provider} stream empty")

    def close(self) -> None:
        with self._lock:
            if self._local_engine is not None:
                try:
                    self._local_engine.close()
                except Exception:
                    pass
                self._local_engine = None
            if self._groq_engine is not None:
                try:
                    self._groq_engine.close()
                except Exception:
                    pass
                self._groq_engine = None
            if self._gemini_engine is not None:
                try:
                    self._gemini_engine.close()
                except Exception:
                    pass
                self._gemini_engine = None


def create_switchable_engine(use_groq: Optional[bool] = None, groq_model: Optional[str] = None,
                             use_gemini: Optional[bool] = None,
                             gemini_model: Optional[str] = None) -> SwitchableEngine:
    return SwitchableEngine(use_groq=use_groq, groq_model=groq_model,
                            use_gemini=use_gemini, gemini_model=gemini_model)


def create_engine(use_groq: Optional[bool] = None, model_name: Optional[str] = None,
                  switchable: bool = False, use_gemini: Optional[bool] = None,
                  gemini_model: Optional[str] = None) -> Union[LocalEngine, GroqEngine, GeminiEngine, SwitchableEngine]:
    if switchable:
        return create_switchable_engine(use_groq=use_groq, groq_model=model_name,
                                        use_gemini=use_gemini, gemini_model=gemini_model)
    if use_gemini is None:
        should_use_gemini = getattr(config, "USE_GEMINI", False) and use_groq is None
    else:
        should_use_gemini = bool(use_gemini)
    should_use_groq = getattr(config, "USE_GROQ", False) if use_groq is None else use_groq
    if should_use_gemini:
        return GeminiEngine(model_name=gemini_model or getattr(config, "GEMINI_MODEL", "gemini-3.5-flash-lite"))
    if should_use_groq:
        model = model_name or getattr(config, "GROQ_MODEL", "gpt-oss-20b")
        return GroqEngine(model_name=model)
    return LocalEngine()


