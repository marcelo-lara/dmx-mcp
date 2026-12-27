"""Calibrates a simulated head whose real mount differs from the rig file."""

import copy
import json
import math

import cv2
import numpy as np
import pytest

from dmx_mcp import camera, vision
from dmx_mcp.geometry import AimModel
from dmx_mcp.table import TableAim, center as table_center, clear_spot, edge_distance, head_position
from test_session import lit, s  # noqa: F401

PIXELS = np.float32([[453, 1319], [625, 1492], [905, 919], [1092, 1032]])


@pytest.fixture
def world(s, monkeypatch):  # noqa: F811
    """A camera that shows the table, its markers and the spot of a slightly different rig."""
    table = s.rig.markers["table"]
    path = s.rig.path / "pois.json"  # start without the corner targets
    path.write_text(json.dumps(
        [t for t in json.loads(path.read_text()) if t["id"] not in table["targets"]], indent=2))
    for i in table["targets"]:
        s.rig.targets.pop(i, None)
    s.spot_radius = 5
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    k, m = 20, 10
    src = np.float32([[(x + m) * k, (y + m) * k] for x, y in table["centers_cm"].values()])
    h = cv2.getPerspectiveTransform(src, PIXELS)
    flat = np.full((60 * k, 110 * k, 3), 30, np.uint8)
    for i, (x, y) in table["centers_cm"].items():
        cx, cy = int((x + m) * k), int((y + m) * k)
        flat[cy - 80:cy + 80, cx - 80:cx + 80] = 255
        flat[cy - 60:cy + 60, cx - 60:cx + 60] = cv2.aruco.generateImageMarker(d, int(i), 120)[..., None]
    gy, gx = np.mgrid[:60 * k, :110 * k]
    truth = {}
    for name, head in s.rig.heads.items():
        model = copy.deepcopy(AimModel(s.rig, head))
        pos = model.head.mount["position_m"]
        pos["x"] += 0.15; pos["y"] -= 0.1; pos["z"] += 0.08
        model.pan_offset += 3; model.tilt_offset -= 2.5
        truth[name] = TableAim(model, table)

    def spot_at(name):
        """Invert the true aim: which table point does this pan/tilt hit?"""
        want, p = np.array(s.positions[name], float), np.array([44.0, 19.0])
        for _ in range(30):
            f = np.array(truth[name].aim(*p), float)
            j = np.column_stack([(np.array(truth[name].aim(*(p + e))) - f) for e in np.eye(2)])
            p = p + np.clip(np.linalg.solve(j, want - f), -40, 40)
        return p

    def fake_capture(url):
        img = flat.copy()
        if (on := lit(s)) == ["head_el150"]:  # a wide, dim cone, cut off by the table
            pos = head_position(s.rig, truth["head_el150"].model.head, table)
            axis = np.array([*spot_at(on[0]), 0]) - pos
            rays = np.dstack([gx / k - m, gy / k - m, 0 * gx]) - pos
            cos = rays @ axis / np.linalg.norm(rays, axis=-1) / np.linalg.norm(axis)
            img[cos > math.cos(math.radians(11.3 / 2))] += 50
        elif on:
            x, y = spot_at(on[0])
            cv2.circle(img, (int((x + m) * k), int((y + m) * k)), s.spot_radius * k, (250,) * 3, -1)
        return cv2.warpPerspective(img, h, (2688, 1664), flags=cv2.INTER_AREA)
    monkeypatch.setattr(camera, "capture", fake_capture)
    return s, spot_at


@pytest.mark.parametrize("head", ["head_prism_l", "head_prism_r"])
def test_calibrate_and_save_corners(world, head):
    s, spot_at = world  # noqa: F811
    # A saved position known to land on the table.
    center = {"head_prism_l": (60, 12), "head_prism_r": (30, 25)}[head]
    pose = _true_pose(s, spot_at, head, center)
    s.rig.targets["table_center"]["fixtures"][head] = {"pan": pose[0], "tilt": pose[1]}
    r = s.calibrate_table(head)
    assert r["spots_measured"] >= 5 and all(c["error_cm"] < 1 for c in r["checks"])
    # The spot is 10 cm on the table. Seen at an angle, it is shortened in one direction.
    table = s.rig.markers["table"]
    pos = head_position(s.rig, s.rig.heads[head], table)
    short = pos[2] / math.dist(pos, (*table_center(table), 0))
    assert lit(s) == [] and 10 * short - 0.4 < r["beam"]["width_cm"] < 10 * math.sqrt(short) + 0.3
    before = json.loads((s.rig.path / "pois.json").read_text())
    s.save_table_targets(head)
    after = json.loads((s.rig.path / "pois.json").read_text())
    assert after[:len(before)] == before and len(after) == len(before) + 4
    table = s.rig.markers["table"]
    for t in after[-4:]:
        s.positions[head] = tuple(t["fixtures"][head].values())
        assert math.dist(spot_at(head), table["centers_cm"][table["targets"][t["id"]]]) < 1.5
    back_right = next(t for t in after if t["id"] == "table_back_right")
    assert back_right["name"] == "Table Back Right"
    assert back_right["location"] == pytest.approx(
        {"x": 0.6557, "y": 0.2601, "z": 0.15}, abs=0.001)


def test_wide_beam_is_measured_by_its_edge(world):
    s, spot_at = world  # noqa: F811
    head = "head_el150"
    pose = _true_pose(s, spot_at, head, (70, 12))
    s.rig.targets["table_center"]["fixtures"][head] = {"pan": pose[0], "tilt": pose[1]}
    r = s.calibrate_table(head)
    assert r["beam"]["beam_deg"] == pytest.approx(11.3, abs=0.5)
    s.save_table_targets(head)
    table = s.rig.markers["table"]
    for i, m in table["targets"].items():
        s.positions[head] = tuple(s.rig.targets[i]["fixtures"][head].values())
        assert math.dist(spot_at(head), table["centers_cm"][m]) < 3


def _true_pose(s, spot_at, head, point):  # noqa: F811
    """Search for the pan/tilt that really hits a table point."""
    pose = np.array(AimModel(s.rig, s.rig.heads[head]).estimate(0.49, 0.52, 0.15), float)
    for _ in range(15):
        def at(p):
            s.positions[head] = tuple(int(round(v)) for v in p)
            return spot_at(head)
        f = at(pose)
        j = np.column_stack([(at(pose + e) - f) / 200 for e in np.eye(2) * 200])
        pose = pose + np.linalg.solve(j, np.array(point) - f)
    return tuple(int(round(v)) for v in pose)


def test_wide_beam_is_refused(world):
    s, spot_at = world  # noqa: F811
    s.spot_radius = 40
    with pytest.raises(RuntimeError, match="could not find the beam"):
        s.calibrate_table("head_prism_l")
    assert lit(s) == []
    with pytest.raises(RuntimeError, match="run calibrate_table"):
        s.save_table_targets("head_prism_l")


def test_second_head_keeps_the_first(s):  # noqa: F811
    loc = {"x": 0.5, "y": 0.4, "z": 0.15}
    s.rig.save_targets("head_prism_l", {"table_x": {"pan": 1, "tilt": 2, "location": loc}})
    r = s.rig.save_targets("head_prism_r", {"table_x": {"pan": 3, "tilt": 4, "location": loc}})
    assert r["table_x"]["old"] is None
    assert s.rig.targets["table_x"]["fixtures"] == {"head_prism_l": {"pan": 1, "tilt": 2},
                                                    "head_prism_r": {"pan": 3, "tilt": 4}}
    with pytest.raises(ValueError):
        s.rig.save_targets("head_prism_l", {"ref_0_0_0": {"pan": 1, "tilt": 2, "location": loc}})


def test_edge_distance(s):  # noqa: F811
    table = s.rig.markers["table"]
    assert edge_distance(table, 44.25, 19.25) == 22.5
    assert edge_distance(table, 0, 0) == 3.25 and edge_distance(table, -4, 0) < 0


def test_markers_without_a_white_border(s):  # noqa: F811
    """Cut to the black square, they have no outline on a black table."""
    table, k, m = s.rig.markers["table"], 20, 10
    ids = [*table["centers_cm"], "4", "5"]
    centers = table["centers_cm"] | {"4": [72, 18.5], "5": [42.4, 19.4]}
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    flat = np.full((60 * k, 110 * k), 45, np.uint8)
    for i in ids:
        cx, cy = (int((c + m) * k) for c in centers[i])
        flat[cy - 60:cy + 60, cx - 60:cx + 60] = np.maximum(
            45, cv2.aruco.generateImageMarker(d, int(i), 120))
        flat[cy + 65:cy + 105, cx - 60:cx + 60] = 230  # the printed label
    src = np.float32([[(x + m) * k, (y + m) * k] for x, y in table["centers_cm"].values()])
    h = cv2.getPerspectiveTransform(src, np.float32([[1018, 863], [1117, 1078], [1554, 660], [1693, 833]]))
    image = cv2.GaussianBlur(cv2.warpPerspective(flat, h, (2688, 1664), flags=cv2.INTER_AREA,
                                                 borderValue=45), (0, 0), 0.8)
    assert not set(map(int, ids)) <= set(vision.detect_markers(image))
    markers = vision.detect_markers(image, expected=ids, region=table["search_px"])
    assert set(markers) == {0, 1, 2, 3, 4, 5}
    plane = vision.TablePlane(markers, table["centers_cm"])
    for i in ("4", "5"):
        assert math.dist(plane.to_cm(*markers[int(i)].mean(0)), centers[i]) < 0.5


def test_clear_spot_avoids_marks(s):  # noqa: F811
    table = s.rig.markers["table"]
    assert min(math.dist(clear_spot(table), m) for m in table["marks_cm"].values()) > 12
    assert clear_spot({k: v for k, v in table.items() if k != "marks_cm"}) == (44.25, 19.25)
