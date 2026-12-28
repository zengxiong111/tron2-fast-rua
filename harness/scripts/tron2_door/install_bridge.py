"""Install a door-specific copy of Mani-Sim's private physics, sensing and replay services."""

import argparse
from pathlib import Path

# Keep the bridge's policy allowlist unchanged. The two extra transforms travel
# only from the physics socket to the paused renderer, for the same exposure.
EDITS = {
    "isaac_full.py": (),
    "native_bridge.py": (('"jaws_m", "puck")', '"jaws_m", "puck", "leaf", "bolt")'),),
    "isaac_rgbd.py": (
        ('("puck", (7,)),', '("puck", (7,)),\n            ("leaf", (7,)),\n            ("bolt", (7,)),'),
    ),
    "isaac_replay.py": (
        (
            '    puck = "/World/Rack/Puck"',
            '    puck, leaf, bolt = ("/World/Rack/" + name for name in ("Puck", "Leaf", "Bolt"))',
        ),
        ("for link in [base, puck] +", "for link in [base, puck, leaf, bolt] +"),
        ('(puck, "puck"))', '(puck, "puck"), (leaf, "leaf"), (bolt, "bolt"))'),
    ),
}


def install(examples: Path, dest: Path):
    if dest.resolve() == examples.resolve():
        raise ValueError("use a separate run directory")
    sources = {"door_physics.py": Path(__file__).with_name("door_physics.py").read_text()}
    for filename, edits in EDITS.items():
        source = (examples / filename).read_text()
        for old, new in edits:
            if source.count(old) != 1:
                raise ValueError(f"{filename} changed in Mani-Sim, cannot locate {old!r} exactly once")
            source = source.replace(old, new)
        compile(source, filename, "exec")
        sources[filename] = source
    dest.mkdir(parents=True, exist_ok=True)
    for filename, source in sources.items():
        path = dest / filename
        if path.is_symlink():
            raise ValueError(f"refusing to write through symlink {path}")
        path.write_text(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path, help="tron2-mani-sim/examples")
    parser.add_argument("dest", type=Path, help="directory containing the generated scene")
    opt = parser.parse_args()
    install(opt.examples, opt.dest)
