import shutil
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from dmx_mcp import camera, session as session_module
from dmx_mcp.artnet import ArtNetSender
from dmx_mcp.rig import Rig
from dmx_mcp.session import Session
from dmx_mcp.vision import find_beam

RIG = Path(__file__).parents[1] / "rigs" / "darkblue-office"


class FakeSender(ArtNetSender):
    """Records every buffer instead of sending it."""

    def __init__(self):
        super().__init__("127.0.0.1")
        self.history, self.on = [], False

    running = property(lambda self: self.on)

    def update(self, channels):
        super().update(channels)
        self.history.append(bytes(self._data))

    def start(self):
        self.on = True

    def stop(self, final=None):
        self.update(final or {})
        self.on = False


@pytest.fixture
def s(tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "SETTLE_MARGIN_S", 0)
    monkeypatch.setattr(Session, "_travel", lambda self, head: 0)
    rig = Rig(shutil.copytree(RIG, tmp_path / "rig"))
    rig.camera["delay_s"] = 0
    session = Session(rig, FakeSender())
    session.start()
    yield session
    session.stop()


def ch(s, head, name, frame=-1):
    return s.sender.history[frame][s.rig.heads[head].channel(name) - 1]


def lit(s, frame=-1):
    return [h for h in s.rig.heads if ch(s, h, "dim", frame)]


def test_start_is_dark_and_centred(s):
    assert lit(s) == [] and ch(s, "head_el150", "shutter") == 0
    assert (ch(s, "head_prism_l", "pan_msb"), ch(s, "head_prism_l", "pan_lsb")) == (128, 0)


def test_only_one_head_lit(s):
    s.set_beam("head_prism_l", True, color="red")
    assert lit(s) == ["head_prism_l"] and ch(s, "head_prism_l", "color") == 15
    s.set_beam("head_el150", True, 100)
    assert lit(s) == ["head_el150"]
    assert ch(s, "head_el150", "shutter") == 255 and ch(s, "head_el150", "dim") == 255
    s.set_beam("head_prism_l", False)  # not the lit one
    assert lit(s) == ["head_el150"]
    s.set_beam("head_el150", False)
    assert lit(s) == [] and ch(s, "head_el150", "shutter") == 0


@pytest.mark.parametrize("kw", [{"color": "Forward rotation"}, {"gobo": "Shake"},
                                {"dim_percent": 0}, {"dim_percent": 101}])
def test_bad_beam_changes_nothing(s, kw):
    with pytest.raises(ValueError):
        s.set_beam("head_prism_l", True, **kw)
    assert lit(s) == []


def test_large_moves_are_dark_and_nudges_lit(s):
    s.set_beam("head_prism_l", True)
    n = len(s.sender.history)
    r = s.move_to_target("head_prism_l", "mic")
    assert (r["pan"], r["tilt"], r["clamped"]) == (46396, 11393, False)
    assert lit(s, n) == [] and ch(s, "head_prism_l", "pan_msb", n) == 46396 >> 8
    assert lit(s) == ["head_prism_l"]
    n = len(s.sender.history)
    r = s.nudge("head_prism_l", 1, -1)
    assert (r["pan"], r["tilt"]) == (46396 + 121, 11393 - 364)
    assert lit(s, n) == ["head_prism_l"]


def test_limits(s):
    s.move("head_prism_l", 0, 0)
    assert s.nudge("head_prism_l", -5, 0)["clamped"]
    with pytest.raises(ValueError):
        s.nudge("head_prism_l", 10.1, 0)
    with pytest.raises(ValueError):
        s.aim_at("head_prism_l", 0.5, 0.5, 1.2)
    assert s.aim_at("head_prism_l", 0.5, 0.5, 0.1)["estimate"]


def test_reserved_and_other_channels_stay_zero(s):
    for h in s.rig.heads:
        s.set_beam(h, True, 100, gobo=None)
        s.move(h, 65535, 65535)
    allowed = {h.channel(c) for h in s.rig.heads.values() for c in h.model["channels"]
               if not c.startswith("r_") and c not in ("speed", "prism")}
    for frame in s.sender.history:
        assert {i + 1 for i, v in enumerate(frame) if v} <= allowed


def test_save(s):
    with pytest.raises(ValueError, match="not been moved"):
        s.save("head_prism_l", "mic")
    s.move("head_prism_l", 100, 200)
    assert s.state()["heads"][0]["unsaved"]
    assert s.save("head_prism_l", "mic")["new"] == {"pan": 100, "tilt": 200}
    assert not s.state()["heads"][0]["unsaved"]
    assert Rig(s.rig.path).targets["mic"]["fixtures"]["head_prism_l"] == {"pan": 100, "tilt": 200}


def test_idle_turns_beam_off(s):
    s.idle_timeout = 0.1
    s.set_beam("head_prism_l", True)
    assert lit(s) == ["head_prism_l"]
    time.sleep(0.4)
    assert lit(s) == [] and s.state()["beam"] is None


def test_stop_interrupts_a_waiting_tool(s):
    s.set_beam("head_prism_l", True)
    s.rig.camera["delay_s"] = 30
    errors = []

    def run():
        try:
            s.measure_beam("head_prism_l")
        except RuntimeError as e:
            errors.append(str(e))
    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.2)
    begin = time.monotonic()
    s.stop()
    t.join(2)
    assert errors == ["the session was stopped"] and time.monotonic() - begin < 1
    assert lit(s) == [] and not s.sender.running


def test_measure_beam(s, monkeypatch):
    def fake_capture(url):
        image = np.full((800, 1200, 3), 60, np.uint8)
        if lit(s):
            yy, xx = np.mgrid[:800, :1200]
            image[(xx - 700) ** 2 + (yy - 300) ** 2 < 40 ** 2] = 240
        return image
    monkeypatch.setattr(camera, "capture", fake_capture)
    with pytest.raises(ValueError, match="turn on"):
        s.measure_beam("head_prism_l")
    s.set_beam("head_prism_l", True)
    result, _ = s.measure_beam("head_prism_l")
    assert result["found"] and result["pixel"] == [700, 300]
    assert result["table_cm"] is None and "not found" in result["note"]
    assert lit(s) == ["head_prism_l"]


def test_no_beam_in_image():
    image = np.full((100, 100, 3), 60, np.uint8)
    assert find_beam(image, image) is None
