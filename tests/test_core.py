import json
import shutil
import socket
from pathlib import Path

import cv2
import numpy as np
import pytest

from dmx_mcp.artnet import ArtNetSender, artdmx_packet
from dmx_mcp.config import ArtNetConfig
from dmx_mcp.geometry import AimModel, clamp, deg_to_raw, raw_to_deg
from dmx_mcp.rig import Rig
from dmx_mcp.vision import TablePlane, detect_markers

RIG = Path(__file__).parents[1] / "rigs" / "darkblue-office"


@pytest.fixture
def rig(tmp_path):
    return Rig(shutil.copytree(RIG, tmp_path / "rig"))


def test_load(rig):
    assert set(rig.heads) == {"head_prism_l", "head_prism_r", "head_el150"}
    assert rig.heads["head_prism_l"].channel("dim") == 19
    assert rig.heads["head_el150"].channel("shutter") == 7


def test_patch_overlap_is_rejected(rig):
    path = rig.path / "dmx_patch.json"
    patch = json.loads(path.read_text())
    patch[1]["start_address"] = patch[0]["start_address"] + 5
    path.write_text(json.dumps(patch))
    with pytest.raises(ValueError, match="share DMX address"):
        Rig(rig.path)


def test_save_changes_only_the_position(rig):
    path = rig.path / "pois.json"
    before = path.read_text().splitlines()
    result = rig.save_position("head_prism_l", "mic", 46000, 11000)
    assert result == {"old": {"pan": 46396, "tilt": 11393}, "new": {"pan": 46000, "tilt": 11000}}
    after = path.read_text().splitlines()
    assert len(before) == len(after)
    assert sum(a != b for a, b in zip(before, after)) == 2
    assert Rig(rig.path).targets["mic"]["fixtures"]["head_prism_l"] == result["new"]


@pytest.mark.parametrize("target", ["floor_back_left", "ref_0_0_0"])
def test_corner_is_saved_in_both_files(rig, target):
    rig.save_position("head_el150", target, 1, 2)
    for r in (rig, Rig(rig.path)):
        for i in ("floor_back_left", "ref_0_0_0"):
            assert r.targets[i]["fixtures"]["head_el150"] == {"pan": 1, "tilt": 2}


@pytest.mark.parametrize("args", [("head_prism_l", "mic", -1, 0), ("head_prism_l", "mic", 0, 65536),
                                  ("nope", "mic", 0, 0), ("head_prism_l", "nope", 0, 0)])
def test_bad_save_writes_nothing(rig, args):
    before = (rig.path / "pois.json").read_text()
    with pytest.raises((ValueError, KeyError)):
        rig.save_position(*args)
    assert (rig.path / "pois.json").read_text() == before


def test_conversion():
    assert deg_to_raw(540, 540) == 65535
    assert raw_to_deg(deg_to_raw(123.4, 540), 540) == pytest.approx(123.4, abs=0.005)
    assert clamp(-5) == (0, True) and clamp(70000) == (65535, True) and clamp(9) == (9, False)


def test_aim_estimate_is_roughly_right(rig):
    for head in rig.heads.values():
        model = AimModel(rig, head)
        # Loose: room.json and the mounts are not surveyed. Tighten once they are measured.
        assert model.pan_error_deg < 15 and model.tilt_error_deg < 6
        target = rig.targets["table_center"]
        pan, tilt = model.estimate(**target["location"])
        saved = target["fixtures"][head.id]
        assert abs(raw_to_deg(pan - saved["pan"], 540)) < 20
        assert abs(raw_to_deg(tilt - saved["tilt"], 180)) < 20


def test_config(tmp_path, monkeypatch):
    for name in ("HOST", "PORT", "UNIVERSE"):
        monkeypatch.setenv(f"ARTNET_{name}", "")  # restored after the test
        monkeypatch.delenv(f"ARTNET_{name}")
    env = tmp_path / ".env"
    env.write_text("")
    with pytest.raises(ValueError, match="ARTNET_HOST"):
        ArtNetConfig.load(str(env))
    env.write_text("ARTNET_HOST=10.0.0.1\nARTNET_PORT=7000\nARTNET_UNIVERSE=3\n")
    monkeypatch.setenv("ARTNET_PORT", "7001")
    assert ArtNetConfig.load(str(env)) == ArtNetConfig("10.0.0.1", 7001, 3)


def test_packet():
    p = artdmx_packet(0x123, 7, bytes(512))
    assert p[:18] == b"Art-Net\0\x00\x50\x00\x0e\x07\x00\x23\x01\x02\x00" and len(p) == 530


def test_sender_ends_on_final_values():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as rx:
        rx.bind(("127.0.0.1", 0))
        rx.settimeout(2)
        s = ArtNetSender("127.0.0.1", rx.getsockname()[1], fps=100)
        s.update({1: 10, 512: 255})
        s.start()
        first = rx.recv(1024)
        s.stop({512: 0})
        assert not s.running
        s.update({512: 99})  # too late: ignored
        assert s._data[511] == 0
        assert (first[18], first[-1]) == (10, 255)
        rx.settimeout(0.1)
        last = first
        while True:
            try:
                last = rx.recv(1024)
            except TimeoutError:
                break
        assert (last[18], last[-1]) == (10, 0)
        with pytest.raises(ValueError):
            s.update({1: 1, 2: 256})


def test_markers_to_cm(rig):
    """Render the table in perspective, like the camera sees it, and measure it."""
    table = rig.markers["table"]
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    k, m = 20, 10  # px per cm, margin in cm
    flat = np.full((60 * k, 110 * k), 30, np.uint8)
    for i, (x, y) in table["centers_cm"].items():
        cx, cy = int((x + m) * k), int((y + m) * k)
        flat[cy - 80:cy + 80, cx - 80:cx + 80] = 255
        flat[cy - 60:cy + 60, cx - 60:cx + 60] = cv2.aruco.generateImageMarker(d, int(i), 120)
    src = np.float32([[(x + m) * k, (y + m) * k] for x, y in table["centers_cm"].values()])
    # Marker centres as found in the real camera frame.
    h = cv2.getPerspectiveTransform(src, np.float32([[453, 1319], [625, 1492], [905, 919], [1092, 1032]]))
    image = cv2.GaussianBlur(
        cv2.warpPerspective(flat, h, (2688, 1664), flags=cv2.INTER_AREA), (3, 3), 0.8)
    markers = detect_markers(image)
    assert set(markers) == {0, 1, 2, 3}
    plane = TablePlane(markers, table["centers_cm"])
    want = (44.25, 19.25)
    px = cv2.perspectiveTransform(np.float32([[[(want[0] + m) * k, (want[1] + m) * k]]]), h)[0, 0]
    assert plane.to_cm(*px) == pytest.approx(want, abs=0.3)
    assert plane.to_pixel(*want) == pytest.approx(px, abs=2)
    del markers[2]
    with pytest.raises(ValueError, match="not found: 2"):
        TablePlane(markers, table["centers_cm"])
