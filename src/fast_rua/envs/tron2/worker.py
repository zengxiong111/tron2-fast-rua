"""Kit worker. The parent reads RoboDojo's report after a clean Kit exit."""

from __future__ import annotations

import argparse
from multiprocessing.connection import Connection


def command(step: int, close: bool) -> dict:
    if step == 160:
        return {"gripper": "close" if close else "open"}
    if step == 800:
        return {"arm": "lift"}
    return {}


class PickupPolicy:
    """Wait briefly for one macro at reset, then keep the 25 Hz callback nonblocking."""

    def __init__(self, pipe: Connection):
        self.pipe = pipe
        self.close = None
        self.next_step = 0

    def __call__(self, obs: dict) -> dict:
        step = obs["step"]
        if step != self.next_step:
            raise RuntimeError(f"expected observation at step {self.next_step}, got {step}")
        self.next_step += 40
        if step == 0:
            self.pipe.send((obs["q"], obs["sliders_m"]))
            if not self.pipe.poll(5.0):
                raise TimeoutError("no immediate pickup action within 5 seconds")
            self.close = self.pipe.recv()
            if type(self.close) is not bool:
                raise ValueError("expected a binary gripper command")
        return command(step, self.close)


def main():
    from pathlib import Path

    from tron2_robodojo.verify_robodojo import run_pickup

    parser = argparse.ArgumentParser()
    parser.add_argument("--fd", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--robodojo", type=Path)
    parser.add_argument("--xml", type=Path)
    args = parser.parse_args()
    with Connection(args.fd) as pipe:
        run_pickup(PickupPolicy(pipe), out=args.out, robodojo=args.robodojo, xml=args.xml)


if __name__ == "__main__":
    main()
