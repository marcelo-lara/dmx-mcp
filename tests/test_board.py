"""Calibrates simulated heads on a simulated whiteboard."""

import json
import math

import cv2
import numpy as np
import pytest

from dmx_mcp import board as b, camera
from dmx_mcp.session import Session
from test_session import lit, s  # noqa: F401

CORNERS = np.float32([[1123, 638], [1650, 668], [1641, 1093], [1137, 1015]])


@pytest.fixture
def world(s, monkeypatch):  # noqa: F811
    board, k, m = s.rig.markers["board"], 6, 80
    w, h = board["width_cm"], board["height_cm"]
    size = (round((w + 2 * m) * k), round((h + 2 * m) * k))
    flat = np.full((size[1], size[0], 3), 60, np.uint8)  # row 0 is y = -m
    flat[m * k:round((m + h) * k), m * k:round((m + w) * k)] = 190
    cv2.circle(flat, (round((113 + m) * k), round((74 + m) * k)), 4 * k, (20,) * 3, -1)  # spider
    src = np.float32([[w, h], [0, h], [0, 0], [w, 0]]) * k + m * k
    warp = cv2.getPerspectiveTransform(src, CORNERS)

    def spot_at(name):
        """A smooth, slightly bent map, with board_center 9 cm off."""
        start = s.rig.targets["board_center"]["fixtures"][name]
        meta = s.rig.heads[name].model["meta"]
        pan, tilt = ((p - q) * meta[f"{a}_range_deg"] / 65535 for p, q, a in
                     zip(s.positions[name], start.values(), ("pan", "tilt")))
        return np.array([w / 2 + 8 + 7.5 * pan + 1.5 * tilt + 0.05 * pan * tilt,
                         h / 2 - 4 - 8 * tilt + 1.2 * pan + 0.04 * tilt ** 2])

    def fake_capture(url):
        img = flat.copy()
        if on := lit(s):
            wide = on == ["head_el150"]
            spot, center = np.zeros(img.shape[:2], np.uint8), spot_at(on[0])
            pos = b.head_position(s.rig, s.rig.heads[on[0]])
            gy, gx = np.mgrid[:size[1], :size[0]]
            rays = np.dstack([gx / k - m, gy / k - m, 0 * gx]) - pos
            axis = np.array([*center, 0]) - pos
            cos = rays @ axis / np.linalg.norm(rays, axis=-1) / np.linalg.norm(axis)
            spot[cos > math.cos(math.radians((10 if wide else 2.4) / 2))] = 40 if wide else 90
            img = cv2.add(img, cv2.merge([spot] * 3))
        return cv2.warpPerspective(img, warp, (2688, 1664), flags=cv2.INTER_AREA, borderValue=(60,) * 3)
    monkeypatch.setattr(camera, "capture", fake_capture)
    return s, spot_at


def test_corners(world):
    s, _ = world  # noqa: F811
    found = b.find_corners(camera.capture(None), s.rig.markers["board"]["search_px"])
    assert np.abs(found - CORNERS).max() < 2


def test_hidden_board_is_refused(s):  # noqa: F811
    with pytest.raises(ValueError):
        b.find_corners(np.full((1664, 2688, 3), 90, np.uint8), s.rig.markers["board"]["search_px"])


@pytest.mark.parametrize("head,limit", [("head_prism_l", 1), ("head_prism_r", 1), ("head_el150", 3)])
def test_calibrate_and_save(world, head, limit):
    s, spot_at = world  # noqa: F811
    r = s.calibrate_board(head)
    assert r["failed"] == [] and lit(s) == []
    before = {t["id"] for t in json.loads((s.rig.path / "pois.json").read_text())}
    s.save_board_targets(head)
    after = {t["id"]: t for t in json.loads((s.rig.path / "pois.json").read_text())}
    points = b.grid(s.rig.markers["board"])
    assert set(after) - before == set(points) - before
    for name, point in points.items():
        s.positions[head] = tuple(after[name]["fixtures"][head].values())
        assert math.dist(spot_at(head), point) < limit
    # The room's left is low x, top is high z.
    assert after["board_top_left"]["location"]["x"] < after["board_top_right"]["location"]["x"]
    assert after["board_top_left"]["location"]["z"] > after["board_bottom_left"]["location"]["z"]
    assert set(points) <= set(s.rig.views["board"])


def test_save_needs_calibration(s):  # noqa: F811
    with pytest.raises(RuntimeError, match="run calibrate_board"):
        s.save_board_targets("head_prism_l")


def test_correct_gets_past_a_hidden_zone():
    """As with the box: near the corner a spot is only seen if it lands almost on it."""
    def spot(pose):
        x, y = pose[0] / 50, pose[1] / 50
        return x + 0.0004 * x * y, y + 0.0015 * (x - 60) * (40 - y) / 10 + 0.0006 * (y - 40) ** 2

    def measure(pose):
        x, y = spot(pose)
        return None if x > 100 and 4 < y < 38 else (x, y)
    poses = [(x * 50, y * 50) for x, y in ((60, 40), (65, 45), (55, 35), (60, 0), (118, 40), (0, 0), (60, 79))]
    aim = b.LocalAim()
    for p in poses:
        aim.add(spot(p), p)
    best = Session._correct(aim, measure, (119.5, 0), 0.5)
    assert best["error_cm"] <= 0.5
