#!/system/bin/sh
set -eu
ROOT=$(CDPATH= cd "$(dirname "$0")" && pwd)
PID_FILE="$ROOT/mic.pid"
EVENTS="$ROOT/mic-events.jsonl"
ERRORS="$ROOT/mic.stderr"

owned_pid() {
  [ -f "$PID_FILE" ] || return 1
  TASK_PID=$(cat "$PID_FILE")
  case "$TASK_PID" in ''|*[!0-9]*) return 1;; esac
  [ -r "/proc/$TASK_PID/cmdline" ] || return 1
  TASK_COMMAND=$(tr '\000' ' ' < "/proc/$TASK_PID/cmdline")
  case "$TASK_COMMAND" in "$ROOT/bin/knx-kws-mic "*) kill -0 "$TASK_PID" 2>/dev/null;; *) return 1;; esac
}

case "${1:-status}" in
  start)
    if owned_pid; then echo "{\"running\":true,\"pid\":$TASK_PID,\"already_running\":true}"; exit 0; fi
    [ "$(id -u)" = 0 ] || { echo 'Direct ALSA test needs su 0' >&2; exit 3; }
    chmod 755 "$ROOT/bin/knx-kws-mic"
    CARD=${2:?missing ALSA card}; DEVICE=${3:-0}; SECONDS=${4:-900}
    mkdir -p "$ROOT/logs"
    TAG=$(date +%Y%m%d_%H%M%S)-$$
    [ ! -f "$EVENTS" ] || cp "$EVENTS" "$ROOT/logs/mic-$TAG.jsonl"
    [ ! -f "$ERRORS" ] || cp "$ERRORS" "$ROOT/logs/mic-$TAG.stderr"
    export LD_LIBRARY_PATH="$ROOT/lib"
    nohup "$ROOT/bin/knx-kws-mic" "$ROOT/models/onnx" "$CARD" "$DEVICE" "$SECONDS" > "$EVENTS" 2> "$ERRORS" < /dev/null &
    TASK_PID=$!
    echo "$TASK_PID" > "$PID_FILE"
    echo "{\"running\":true,\"pid\":$TASK_PID,\"requested_seconds\":$SECONDS}"
    ;;
  stop)
    if owned_pid; then kill -TERM "$TASK_PID"; echo "{\"stop_requested\":true,\"pid\":$TASK_PID}";
    else echo '{"running":false}'; fi
    ;;
  status)
    if owned_pid; then echo "{\"running\":true,\"pid\":$TASK_PID}";
    else echo '{"running":false}'; fi
    [ ! -f "$EVENTS" ] || tail -n 8 "$EVENTS"
    [ ! -s "$ERRORS" ] || tail -n 5 "$ERRORS" >&2
    ;;
  *) echo 'Usage: mic_control.sh start CARD DEVICE SECONDS | status | stop' >&2; exit 2;;
esac
