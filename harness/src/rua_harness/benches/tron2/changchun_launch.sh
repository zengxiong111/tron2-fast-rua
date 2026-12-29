#!/usr/bin/env bash
# Run from the prepared Isaac asset directory. Control only these two local
# sockets. The vision worker may be reused for the next episode with the same assets.
set -euo pipefail
: "${ISAAC_PYTHON:?Set ISAAC_PYTHON to the Isaac Sim Python interpreter}"
: "${TRON2_RUNTIME:?Set TRON2_RUNTIME to the prepared Mani-Sim runtime}"
export PYTHONPATH="$(dirname "$TRON2_RUNTIME")${PYTHONPATH:+:$PYTHONPATH}"
here=$(cd "$(dirname "$0")" && pwd)
server="$here/changchun_live_server.py"

stop_server() {
    local role=$1 socket=$2 pid counter
    if [[ -S $socket ]]; then
        python3 - "$socket" <<'PY'
import socket
import sys

with socket.socket(socket.AF_UNIX) as s:
    s.settimeout(360)
    s.connect(sys.argv[1])
    s.sendall(b'{"op":"stop"}\n')
    s.recv(100)
PY
    fi
    if [[ -f $role.pid ]]; then
        pid=$(cat "$role.pid")
        for counter in {1..60}; do
            if ! ps -p "$pid" -o args= | grep -q 'changchun_live_server[.]py'; then return; fi
            sleep 0.5
        done
        echo "$role did not shut down" >&2
        exit 1
    fi
}

case "${1:-start}" in
    stop)
        stop_server live isaac.sock
        stop_server vision vision.sock
        exit
        ;;
    restart) stop_server live isaac.sock ;;
    start) ;;
    *) echo "Use start, restart or stop" >&2; exit 2 ;;
esac
if [[ -e isaac.sock ]] || { [[ -s live.pid ]] && ps -p "$(cat live.pid)" -o args= | grep -q 'changchun_live_server[.]py'; }; then
    echo "A live instance already owns this directory" >&2
    exit 1
fi
archive="archive/$(date +%Y%m%dT%H%M%S)-$$"
for item in live.log live.pid live.usdc trace.jsonl commands.jsonl frames; do
    if [[ -e $item ]]; then
        mkdir -p "$archive"
        mv "$item" "$archive/"
    fi
done
mkdir -p frames
if [[ ! -S vision.sock ]]; then
    TRON2_ISAAC_GPU=${VISION_GPU:-1} TRON2_CAMERA_WORKER=1 nohup "$ISAAC_PYTHON" -u "$server" </dev/null >vision.log 2>&1 &
    echo "$!" >vision.pid
fi
unset TRON2_CAMERA_WORKER
TRON2_ISAAC_GPU=${PHYSICS_GPU:-0} nohup "$ISAAC_PYTHON" -u "$server" </dev/null >live.log 2>&1 &
echo "$!" >live.pid
for counter in {1..180}; do
    if [[ -S isaac.sock && -S vision.sock ]]; then echo READY; exit; fi
    if ! kill -0 "$(cat live.pid)" 2>/dev/null; then break; fi
    sleep 1
done
tail -n 10 vision.log live.log >&2
exit 1
