"""Run one live macro through Fast-RUA's native Linux simulator pipe, without Ray or an LLM."""

import argparse
import json
import pickle
from pathlib import Path

from fast_rua.agent_loop.episode import Episode
from fast_rua.sim.schemas import ServerContext

from .env import Tron2Env, check_action


def rollout(out: Path, action: dict | None, *, robodojo=None, xml=None, choose=None):
    if choose is None:
        check_action(action)
    elif action is not None:
        raise ValueError("provide either a fixed action or a visual policy")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    [process], _ = Tron2Env.setup_env(ServerContext({}, out, [], print))

    def request(payload, timeout):
        result = pickle.loads(process.call(payload, timeout))
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    episode = Episode(env_args={})
    paths = {"out": str(out / "dojo"), "robodojo": robodojo, "xml": xml}
    if choose is not None:
        paths["vision"] = True
    process.start()
    try:
        if not process.wait_ready(Tron2Env.START_TIMEOUT_S):
            raise RuntimeError(f"simulator failed to start, see {process.log_path}")
        initial = request({"op": Tron2Env.OPEN_OP, "env_args": paths}, Tron2Env.OPEN_TIMEOUT_S)
        if choose is not None:
            action = choose(initial, out / "dojo")
            check_action(action)
            initial["images"] = ["dojo/frame-0000.png"]
        result = request({"op": Tron2Env.STEP_OP, "action": action}, Tron2Env.STEP_TIMEOUT_S)
    finally:
        process.close()
        process.wait_or_kill(20)
    if process.poll() != 0:
        raise RuntimeError(f"simulator exited with {process.poll()}, see {process.log_path}")

    episode.update(result)
    record = {"open": initial, "step": result, "episode": episode.record()}
    (out / "episode.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new result directory")
    parser.add_argument("--robodojo", help="TRON2 RoboDojo checkout, defaults to the imported fork")
    parser.add_argument("--xml", help="override the DACH MJCF in $TRON2_RUNTIME")
    parser.add_argument("--open-gripper", action="store_true", help="negative control with no close command")
    args = parser.parse_args()
    action = {"left": {"close": int(not args.open_gripper), "lift": 1}}
    result = rollout(args.out, action, robodojo=args.robodojo, xml=args.xml)
    print(json.dumps(result["step"], allow_nan=False))
    if (
        result["episode"]["success"] != (not args.open_gripper)
        or not args.open_gripper
        and not result["step"]["pickup_passed"]
    ):
        raise SystemExit("unexpected pickup outcome")


if __name__ == "__main__":
    main()
