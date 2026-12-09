#!/usr/bin/env bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHELL_LOG="$SCRIPT_DIR/start_robot.log"
KARMA_LOG="$SCRIPT_DIR/karma.log"

# Rotate logs > 5 MB so 24/7 Pi operation never fills the SD card.
_rotate_log() {
    local f="$1"
    if [ -f "$f" ] && [ "$(wc -c < "$f" 2>/dev/null || echo 0)" -gt 5242880 ]; then
        mv -f "$f" "${f}.1" 2>/dev/null || true
    fi
}
_rotate_log "$SHELL_LOG"
_rotate_log "$KARMA_LOG"

# Pi 4B stability caps: stop OpenMP/OpenBLAS thread oversubscription and
# glibc per-thread malloc arenas from causing OOM or thermal brownouts.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export PYTHONUNBUFFERED=1

# Shell-level startup log — separate from karma.log (Python output).
# If karma.log is empty but start_robot.log has entries, Python is crashing on import.
# If start_robot.log is missing entirely, the shell script itself never ran.
_slog() { echo "[$(date '+%H:%M:%S')] $*" >> "$SHELL_LOG"; }
_slog "──────────────────────────────────"
_slog "start_robot.sh launched (PID $$)"

# ── Display: make sure X is actually ready before we connect ──────────────────
export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-$HOME/.Xauthority}"
_slog "DISPLAY=$DISPLAY  XAUTHORITY=$XAUTHORITY  HOME=${HOME:-<unset>}"

# Wait up to 15 s for the X server to accept connections
_x_wait=0
until xset q &>/dev/null || [ $_x_wait -ge 15 ]; do
    sleep 1; _x_wait=$((_x_wait + 1))
done
_slog "X ready after ${_x_wait}s (xset q=$(xset q &>/dev/null && echo OK || echo FAIL))"

xset s off    2>/dev/null || true
xset -dpms    2>/dev/null || true
xset s noblank 2>/dev/null || true

unclutter -idle 0.1 -root &

openbox &

# ── Audio: auto-unmute and maximize playback volume to 100% ──────────────────
for _ctrl in "Master" "Headphone" "Headphones" "PCM" "Speaker" "Playback"; do
    amixer sset "$_ctrl" 100% unmute 2>/dev/null || true
    for _c in 0 1 2 3 Headphones Device; do
        amixer -c "$_c" sset "$_ctrl" 100% unmute 2>/dev/null || true
    done
done
amixer cset numid=3 1 2>/dev/null || true
amixer -c Headphones cset numid=3 1 2>/dev/null || true

# Suspend any HDMI sinks in PulseAudio so no sound server ever touches HDMI
if command -v pactl &>/dev/null; then
    while read -r _idx _name _rest; do
        if echo "$_name" | grep -qi "hdmi"; then
            pactl suspend-sink "$_name" 1 2>/dev/null || true
            pactl set-sink-mute "$_name" 1 2>/dev/null || true
        elif echo "$_name" | grep -qiE "usb|uac|dac|speaker|headphone|analog|bcm2835"; then
            pactl suspend-sink "$_name" 0 2>/dev/null || true
            pactl set-default-sink "$_name" 2>/dev/null || true
            pactl set-sink-mute "$_name" 0 2>/dev/null || true
            pactl set-sink-volume "$_name" 100% 2>/dev/null || true
        fi
    done < <(pactl list sinks short 2>/dev/null || true)
fi

wpctl set-mute @DEFAULT_AUDIO_SINK@ 0 2>/dev/null || true
wpctl set-volume @DEFAULT_AUDIO_SINK@ 1.0 2>/dev/null || true



# ── Python binary ────────────────────────────────────────────────────────────
PYTHON_BIN=""
if [ -f "$SCRIPT_DIR/.venv/bin/python3" ]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python3"
else
    PYTHON_BIN="$(command -v python3 2>/dev/null || true)"
fi

if [ -z "$PYTHON_BIN" ]; then
    _slog "ERROR: python3 not found — cannot start"
    exit 1
fi
_slog "Python: $PYTHON_BIN  ($("$PYTHON_BIN" --version 2>&1))"

# ── Auto-provision lightweight cloud deps after `git pull` ───────────────────
# Auto-provision/upgrade lightweight cloud deps after `git pull`.
# Checks for google.genai Live API support (`LiveConnectConfig` + `RealtimeInputConfig`)
# so an older google-genai on the Pi upgrades automatically once on boot.
if ! "$PYTHON_BIN" -c "import google.genai, edge_tts, aiohttp, dotenv; from google.genai import types; assert hasattr(types, 'LiveConnectConfig') and hasattr(types, 'RealtimeInputConfig')" 2>/dev/null; then
    _slog "installing/updating lightweight cloud deps (google-genai, edge-tts, groq, aiohttp, python-dotenv)..."
    PIP_BIN="$(dirname "$PYTHON_BIN")/pip"
    if [ -x "$PIP_BIN" ]; then
        timeout 120 "$PIP_BIN" install -q --upgrade google-genai edge-tts groq aiohttp python-dotenv >> "$SHELL_LOG" 2>&1 || true
    else
        timeout 120 "$PYTHON_BIN" -m pip install -q --upgrade google-genai edge-tts groq aiohttp python-dotenv >> "$SHELL_LOG" 2>&1 || true
    fi
fi

_backoff=3
while true; do
    _rotate_log "$KARMA_LOG"
    _rotate_log "$SHELL_LOG"
    _t_start=$(date +%s)
    _slog "launching main.py…"
    "$PYTHON_BIN" "$SCRIPT_DIR/main.py" >> "$KARMA_LOG" 2>&1
    _rc=$?
    _uptime=$(( $(date +%s) - _t_start ))
    if [ "$_uptime" -ge 60 ]; then
        _backoff=3
    else
        _backoff=$(( _backoff < 10 ? _backoff + 2 : 10 ))
    fi
    _slog "main.py exited (code $_rc after ${_uptime}s), restarting in ${_backoff}s…"
    echo "[start_robot] process exited (code $_rc), restarting in ${_backoff}s…" >> "$KARMA_LOG"
    sleep "$_backoff"
done
