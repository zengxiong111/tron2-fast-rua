"""Check the Python pickup interfaces without starting Kit, a VM or a robot."""

import argparse
from importlib import import_module
from inspect import signature

SIM_HINT = "Put tron2-mani-sim (codex/embedded-control-runtime) first on PYTHONPATH for tron2_sim."
DOJO_HINT = "Put tron2-robodojo (tron2 branch) on PYTHONPATH for tron2_robodojo."


def check_pickup(*, vision: bool):
    # Both the original release and the Isaac Lab checkout report version 0.2.0.
    try:
        import tron2_sim as sim
    except ImportError as exc:
        raise RuntimeError(f"Cannot import tron2_sim ({exc}). {SIM_HINT}") from exc

    required = ("IsaacLabAdapter", "HostTiming", "WristLimit", "MuJoCoCollisionCheck", "PathValidator")
    missing = [name for name in required if not hasattr(sim, name)]
    if missing:
        raise RuntimeError(f"{sim.__file__} lacks {', '.join(missing)}. {SIM_HINT}")
    timing = sim.HostTiming(mode="realtime")
    if timing.dt != 0.001 or timing.observation_hz != 25:
        raise RuntimeError("RoboDojo pickup requires 1 ms physics and a 25 Hz policy callback.")

    try:
        # The launcher normally defers the gripper and DACH model imports until pickup.
        import_module("tron2_robodojo.robodojo_scissors")
        verify_robodojo = import_module("tron2_robodojo.verify_robodojo")
    except ImportError as exc:
        hint = SIM_HINT if (exc.name or "").startswith("tron2_sim") else DOJO_HINT
        raise RuntimeError(f"Cannot import RoboDojo pickup ({exc}). {hint}") from exc

    # The original single-action fork predates run_pickup(..., rgbd=True).
    kwargs = {"out": None, "robodojo": None, "xml": None}
    if vision:
        kwargs["rgbd"] = True
    try:
        signature(verify_robodojo.run_pickup).bind(None, **kwargs)
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Incompatible run_pickup in {verify_robodojo.__file__} ({exc}). {DOJO_HINT}") from exc
    return sim.__file__, verify_robodojo.__file__


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-vision", action="store_true", help="check only the original non-visual macro")
    args = parser.parse_args()
    try:
        sim, dojo = check_pickup(vision=not args.no_vision)
    except RuntimeError as exc:
        parser.error(str(exc))
    print(f"Pickup Python interfaces OK (vision={not args.no_vision})\n{sim}\n{dojo}")


if __name__ == "__main__":
    main()
