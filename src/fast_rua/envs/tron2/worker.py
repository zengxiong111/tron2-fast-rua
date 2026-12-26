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

    def __init__(self, pipe: Connection, *, live=False):
        self.pipe = pipe
        self.close = None
        self.live = live
        self.offset = 0
        self.next_step = 0

    def __call__(self, obs: dict) -> dict:
        step = obs["step"]
        if step != self.next_step:
            raise RuntimeError(f"expected observation at step {self.next_step}, got {step}")
        self.next_step += 40
        if step == 0:
            self.pipe.send((obs["q"], obs["sliders_m"]))
        if self.close is None:
            if self.live and not self.pipe.poll(0):
                if step >= 4800:
                    raise TimeoutError("no action by the 4.8 s simulation deadline")
                return {}
            if not self.pipe.poll(5.0):
                raise TimeoutError("no immediate pickup action within 5 seconds")
            self.close = self.pipe.recv()
            if type(self.close) is not bool:
                raise ValueError("expected a binary gripper command")
            if self.live:
                self.offset = step
                self.pipe.send(step)
        return command(step - self.offset, self.close)


def main():
    from pathlib import Path

    from tron2_robodojo.verify_robodojo import run_pickup

    parser = argparse.ArgumentParser()
    parser.add_argument("--fd", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--robodojo", type=Path)
    parser.add_argument("--xml", type=Path)
    parser.add_argument("--vision", action="store_true")
    args = parser.parse_args()
    # The original non-visual RoboDojo callback has no rgbd argument.
    camera = {"rgbd": True} if args.vision else {}
    with Connection(args.fd) as pipe:
        run_pickup(PickupPolicy(pipe, live=args.vision), out=args.out, robodojo=args.robodojo, xml=args.xml, **camera)


if __name__ == "__main__":
    main()
