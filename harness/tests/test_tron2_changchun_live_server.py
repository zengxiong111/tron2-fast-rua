"""Exercise sensor and plant dispatch without a GPU, real socket peers only."""

import json
import socket
import threading
import time
from pathlib import Path

import pytest

from rua_harness.benches.tron2.changchun_live_server import serve_cameras, serve_live

pytestmark = pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="requires a Unix domain socket")


class Clock:
    tick = 0

    def advance(self, steps):
        self.tick += steps

    def snapshot(self):
        return {"step_id": self.tick}

    def execute(self, op, **kwargs):
        if op != "state":
            raise ValueError("bad op")
        return self.snapshot()


def call(path, **req):
    with socket.socket(socket.AF_UNIX) as peer:
        peer.settimeout(5)
        peer.connect(path)
        peer.sendall(json.dumps(req).encode() + b"\n")
        line = peer.makefile("rb").readline()
        return json.loads(line) if line else None


def start(fn, arg, path):
    thread = threading.Thread(target=fn, args=(arg,), daemon=True)
    thread.start()
    deadline = time.monotonic() + 3
    while not Path(path).is_socket():
        if time.monotonic() >= deadline:
            pytest.fail("server failed to bind")
        time.sleep(0.01)
    return thread


def test_native_request_frozen_while_plant_advances(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plant = Clock()

    def expose(req):
        state = req["state"]
        if req["names"] == ["scanner"]:
            return dict(state, qr={"matched": True})
        if req["names"] != ["head"]:
            raise ValueError("bad camera")
        deadline = time.monotonic() + 2
        while plant.tick == state["step_id"] and time.monotonic() < deadline:
            time.sleep(0.01)
        return dict(state, frames={"head": "native"})

    camera = start(serve_cameras, expose, "vision.sock")
    server = start(serve_live, plant, "isaac.sock")
    try:
        first = call("isaac.sock", op="capture", names=["head"])
        assert first["frames"] == {"head": "native"}
        assert plant.tick > first["step_id"]
        assert call("isaac.sock", op="capture", names=["invalid"])["error"] == "bad camera"
        assert call("isaac.sock", op="scan")["qr"]["matched"]
        assert call("isaac.sock", op="bad")["error"] == "bad op"
        assert call("isaac.sock", op="state")["step_id"] > first["step_id"]
    finally:
        call("isaac.sock", op="stop")
        call("vision.sock", op="stop")
        server.join(3)
        camera.join(3)
    assert not server.is_alive() and not camera.is_alive()
    assert not Path("isaac.sock").exists()
    assert not Path("vision.sock").exists()
