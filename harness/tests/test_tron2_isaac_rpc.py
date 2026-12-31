"""Simulate a dropped relay after the plant accepts a motion."""

import json
import threading
import time

import pytest

from rua_harness.benches.tron2 import changchun_live_server as live
from rua_harness.benches.tron2 import isaac_rpc as rpc


def test_dropped_drive_reply_recovered_once(tmp_path, monkeypatch):
    class Plant:
        tick = 0
        drives = 0

        def advance(self, n):
            self.tick += n

        def execute(self, op, **kwargs):
            if op == "drive":
                self.drives += 1
                if self.drives == 1:
                    rpc._relay.kill()
                    rpc._relay.wait(1)
            return {"step_id": self.tick, "drives": self.drives}

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TRON2_ISAAC_HOST", raising=False)
    monkeypatch.delenv("TRON2_ISAAC_SOCKET", raising=False)
    monkeypatch.setenv("TRON2_IDLE_S", "6")
    rpc.close()
    plant = Plant()
    server = threading.Thread(target=live.serve_live, args=(plant,), daemon=True)
    server.start()
    try:
        for _ in range(100):
            if (tmp_path / "isaac.sock").is_socket():
                break
            time.sleep(0.01)
        assert rpc.request("state")["drives"] == 0
        assert rpc._epoch
        receipt = rpc.request("drive", n=12)
        assert receipt["drives"] == plant.drives == 1
        commands = [json.loads(row) for row in (tmp_path / "commands.jsonl").read_text().splitlines()]
        assert [row["op"] for row in commands] == ["state", "drive"]
        assert receipt["step_id"] == commands[-1]["step_id"]
        assert rpc.request("drive", n=12)["drives"] == 2
        stale = json.dumps(dict(op="drive", n=12, _epoch="previous", _token="test"))
        assert "scene changed" in rpc._exchange(stale)["error"]
        assert plant.drives == 2
    finally:
        try:
            rpc.request("stop")
        finally:
            rpc.close()
            server.join(2)
    assert not server.is_alive()


def test_legacy_motion_is_not_replayed(monkeypatch):
    calls = []

    def broken(payload):
        calls.append(payload)
        raise BrokenPipeError()

    monkeypatch.setattr(rpc, "_exchange", broken)
    monkeypatch.setattr(rpc, "_epoch", None)
    with pytest.raises(RuntimeError, match="transport lost"):
        rpc.request("drive", n=3)
    assert len(calls) == 1
