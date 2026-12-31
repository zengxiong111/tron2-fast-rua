"""JSON line client for the private Isaac process, using SSH or a local Unix socket."""

import atexit
import json
import os
import shlex
import socket
import subprocess
import sys
import threading
import time
import uuid
from contextlib import suppress

_relay = None
_epoch = None
_lock = threading.Lock()


def relay(path):
    """Run beside Isaac. Only the logged-in user can open the server socket."""
    for line in sys.stdin:
        with socket.socket(socket.AF_UNIX) as connection:
            connection.settimeout(360)
            connection.connect(path)
            connection.sendall(line.encode())
            with connection.makefile("r") as reader:
                result = reader.readline()
                if not result:
                    raise RuntimeError("Isaac disconnected")
                print(result, end="", flush=True)


def _disconnect():
    global _relay
    child, _relay = _relay, None
    if child is None:
        return
    with suppress(OSError):
        child.stdin.close()
    child.stdout.close()
    try:
        child.wait(2)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def close():
    global _epoch
    with _lock:
        _disconnect()
        _epoch = None


atexit.register(close)


def _exchange(payload):
    global _relay
    if _relay is None:
        host = os.environ.get("TRON2_ISAAC_HOST")
        folder = shlex.quote(os.environ.get("TRON2_ISAAC_DIR", "tron2-full"))
        cmd = (
            [
                "ssh",
                "-T",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                "-o",
                "ServerAliveInterval=10",
                "-o",
                "ServerAliveCountMax=3",
                host,
                f"cd {folder} && python3 isaac_rpc.py",
            ]
            if host
            else [sys.executable, __file__]
        )
        _relay = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    print(payload, file=_relay.stdin, flush=True)
    line = _relay.stdout.readline()
    if not line.endswith("\n"):
        raise ConnectionError("Incomplete Isaac reply")
    return json.loads(line)


def request(op, **kwargs):
    global _epoch
    with _lock:
        req = dict(op=op, **kwargs)
        read = op in {"state", "scan", "capture"}
        if _epoch is not None:
            req["_epoch"] = _epoch
            if not read and op != "stop":
                req["_token"] = uuid.uuid4().hex
        # Only the live server advertises replay protection. An older server
        # may have executed a motion even if its response was lost.
        attempts = 4 if read or "_token" in req else 1
        payload = json.dumps(req, allow_nan=False)
        for attempt in range(attempts):
            try:
                result = _exchange(payload)
                break
            except (OSError, json.JSONDecodeError) as exc:
                _disconnect()
                if attempt + 1 == attempts:
                    raise RuntimeError(f"Isaac transport lost during {op}. Check execution before continuing.") from exc
                print(f"Isaac reconnect during {op}, retry {attempt + 1}", file=sys.stderr, flush=True)
                time.sleep(0.5 * 2**attempt)
        if "error" in result:
            raise RuntimeError(result["error"])
        if op == "state":
            epoch = result.pop("_epoch", None)
            if _epoch is not None and epoch != _epoch:
                raise RuntimeError("Isaac scene changed")
            _epoch = epoch
        return result


if __name__ == "__main__":
    relay(os.environ.get("TRON2_ISAAC_SOCKET", "isaac.sock"))
