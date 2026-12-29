"""JSON line client for the private Isaac process, using SSH or a local Unix socket."""

import atexit
import json
import os
import shlex
import socket
import subprocess
import sys
import threading

_relay = None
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


def close():
    global _relay
    if _relay is not None:
        _relay.stdin.close()
        try:
            _relay.wait(5)
        except subprocess.TimeoutExpired:
            _relay.terminate()
        _relay = None


atexit.register(close)


def request(op, **kwargs):
    global _relay
    with _lock:
        if _relay is None:
            host = os.environ.get("TRON2_ISAAC_HOST")
            folder = shlex.quote(os.environ.get("TRON2_ISAAC_DIR", "tron2-full"))
            cmd = (
                ["ssh", "-T", "-o", "BatchMode=yes", host, f"cd {folder} && python3 isaac_rpc.py"]
                if host
                else [sys.executable, __file__]
            )
            _relay = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        print(json.dumps(dict(op=op, **kwargs), allow_nan=False), file=_relay.stdin, flush=True)
        line = _relay.stdout.readline()
        if not line:
            raise RuntimeError("Isaac transport stopped. Check the server log before starting a new trial.")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result


if __name__ == "__main__":
    relay(os.environ.get("TRON2_ISAAC_SOCKET", "isaac.sock"))
