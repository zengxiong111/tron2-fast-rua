import xml.etree.ElementTree as ET
from types import SimpleNamespace

import pytest

pytest.importorskip("tron2_sim.cabinet")
from rua_harness.benches.tron2.changchun import Station, score, withdraw


@pytest.mark.parametrize("shape", ["disc", "plate", "cone"])
@pytest.mark.parametrize("task", ["pack", "scan"])
def test_fixture(shape, task):
    cfg = Station(profile=shape, task=task, height=0.034 if shape == "disc" else 0.056)
    world = ET.fromstring(
        '<worldbody><geom name="table"/><geom name="blue_block"/><body><geom name="red_block"/></body></worldbody>'
    )
    body = world.find("body")
    cfg.install(world, body, body.find("geom"))
    assert sum(float(g.get("mass")) for g in body.findall("geom")) == pytest.approx(cfg.mass)
    assert (body.find('geom[@type="box"]') is not None) == (shape == "plate")
    assert (world.find('geom[@name="lens"]') is not None) == (task == "scan")
    assert (world.find('geom[@name="pad_y1"]') is not None) == (task == "pack")
    assert min(z - h / 2 for z, r, h in cfg.part()) == pytest.approx(-cfg.height / 2)
    assert max(z + h / 2 for z, r, h in cfg.part()) == pytest.approx(cfg.height / 2)


def sample(i, held):
    pos = [0.15, 0.78, 0.747 + 0.02 * held]
    return dict(
        episode_id=1,
        step_id=i * 40,
        red_block_m=pos,
        red_block_wxyz=[1, 0, 0, 0],
        left=dict(pad_forces_n=[12, 12] if held else [0, 0], opening=float(not held)),
        hand_world=dict(grasp_m=[0, 0, 0.8], tips_m=[[0, 0, 0.8]] * 2),
    )


def test_no_equipment_credit_from_placement():
    cfg = Station()
    rows = [sample(i, i <= 11) for i in range(1, 22)]
    rows[0]["red_block_m"] = cfg.center
    final = sample(21, False)
    result = score(cfg, final, rows)
    assert result["success"] and not result["device_confirmed"] and not result["pack_complete"]
    final["hand_world"]["grasp_m"] = [0.15, 0.78, 0.79]
    assert not score(cfg, final, rows)["success"]
    final = sample(21, False)
    assert not score(cfg, final, rows[1:])["success"]
    assert not score(cfg, final, rows[:3] + rows[4:])["success"]
    rows[10]["left"]["pad_forces_n"] = [0, 1]
    assert not score(cfg, final, rows)["success"]


def test_refuse_loaded_exit():
    with pytest.raises(ValueError, match="loaded"):
        withdraw(SimpleNamespace(state=lambda: SimpleNamespace(left=dict(contacts=1, opening=1))))


def test_upper_tier_exception_only_applies_to_pad_and_workpiece():
    from rua_harness.benches.tron2.changchun import ProfileBackend

    backend = object.__new__(ProfileBackend)
    backend._pads = {0}
    backend._block = 1
    names = ["pad", "red_block", "boss3", "boss3", "boss1", "wrist"]
    backend.model = SimpleNamespace(geom_bodyid=[4, 1, 1, 2, 1, 3], geom=lambda i: SimpleNamespace(name=names[i]))
    for a, b, ok in [(0, 1, True), (2, 0, True), (0, 2, True), (0, 3, False), (0, 4, False), (2, 5, False)]:
        assert backend._pad_contact(SimpleNamespace(geom=(a, b))) == ok


def test_cone_band_does_not_enable_plate_grips():
    from rua_harness.benches.tron2.changchun import ConeBandBackend, ProfileBackend

    assert ConeBandBackend.contact_surfaces - ProfileBackend.contact_surfaces == {"boss1"}
    with pytest.raises(ValueError, match="requires cone"):
        ConeBandBackend(dam_xml=None, cabinet=Station(profile="plate", height=0.056))


def test_compact_pitch_and_legacy_replay():
    def items(cfg):
        return {name: pos for name, _, pos, *_ in cfg.geometry()}

    old = items(Station.recorded({"shelf": 0.73}))
    default = items(Station())
    new = items(Station(upper_pitch=0.24))
    previous = items(Station.recorded({"shelf": 0.73, "lower_pitch": 0.24, "upper_pitch": 0.30}))
    assert default["lip2"] == previous["lip2"]
    assert default["shelf0"] == new["shelf0"]
    assert previous["lip2"][2] - new["lip2"][2] == pytest.approx(0.06)
    assert new["shelf0"][2] - previous["shelf0"][2] == pytest.approx(0.04)
    for key in ("table", "ring1_0", "sensor1", "side_top", "lens", "post0_0"):
        assert old[key] == new[key]
    for key in ("shelf0", "lip0", "vent0_1", "stop0_0", "cap0_0"):
        assert new[key][2] - old[key][2] == pytest.approx(0.08)
    for key in ("shelf2", "lip2", "vent2_2", "fastener2_1", "stop0_1", "cap0_1", "shelf3", "cap0_2"):
        assert new[key][2] - old[key][2] == pytest.approx(-0.18)
    assert new["lip2"][2] - 0.019 - 0.73 == pytest.approx(0.20)
    assert items(Station(upper_pitch=0.28))["shelf2"][2] == pytest.approx(0.997)
    with pytest.raises(ValueError):
        Station(lower_pitch=0.4)


def test_scan_precision_requires_audited_release_and_radial_tolerance():
    pytest.importorskip("mujoco")
    from rua_harness.benches.tron2.changchun_audit import scan_alignment

    cfg = Station()
    aligned = {"red_block_m": [cfg.x + 0.002, cfg.y - 0.003, 0.747]}
    off = {"red_block_m": [cfg.x + 0.004, cfg.y + 0.004, 0.747]}
    rows = [aligned] * 10
    report = scan_alignment(cfg, rows, aligned, True)
    assert report["within_5mm"]
    assert report["xy_error_mm"] == pytest.approx([2, -3])
    assert not scan_alignment(cfg, rows, aligned, False)["within_5mm"]
    assert not scan_alignment(cfg, [off] + rows[1:], aligned, True)["within_5mm"]
    assert not scan_alignment(cfg, rows, off, True)["within_5mm"]
