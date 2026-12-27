"""Camera control against a fake ONVIF camera."""

import re
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from test_session import RIG, FakeSender

from dmx_mcp import camera, session as session_module
from dmx_mcp.config import OnvifConfig
from dmx_mcp.ptz import PtzCamera
from dmx_mcp.rig import Rig
from dmx_mcp.session import Session, _shift


class FakeCamera(ThreadingHTTPServer):
    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.calls, self.presets, self.filter, self.broken = [], {"1": "table"}, "AUTO", set()

    def names(self):
        return [c for c, _ in self.calls if not c.startswith("Get")]

    def answer(self, action, body):
        if action == "GetProfiles":
            return ('<Profiles token="P0"><t:VideoSourceConfiguration><t:SourceToken>V0'
                    "</t:SourceToken></t:VideoSourceConfiguration></Profiles>")
        if action == "GetPresets":
            return "".join(f'<Preset token="{k}"><t:Name>{v}</t:Name></Preset>'
                           for k, v in self.presets.items())
        if action == "SetPreset":
            token = re.search("PresetToken>(.*?)<", body)
            token = token[1] if token else str(len(self.presets) + 1)
            self.presets[token] = re.search("PresetName>(.*?)<", body)[1]
        if action == "GetImagingSettings":
            return f"<ImagingSettings><t:IrCutFilter>{self.filter}</t:IrCutFilter></ImagingSettings>"
        if action == "SetImagingSettings":
            self.filter = re.search("IrCutFilter>(.*?)<", body)[1]
        return ""


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        text = self.rfile.read(int(self.headers["Content-Length"])).decode()
        action, ns = re.search(r'<s:Body><(\w+) xmlns="([^"]+)"', text).groups()
        assert ("PasswordDigest" in text) == (action != "GetSystemDateAndTime")
        assert "secret" not in text
        self.server.calls.append((action, text))
        bad = action in self.server.broken
        inner = ("<s:Fault><s:Reason><s:Text>not implemented</s:Text></s:Reason></s:Fault>" if bad
                 else f'<{action}Response xmlns="{ns}">{self.server.answer(action, text)}'
                      f"</{action}Response>")
        out = ('<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope" '
               'xmlns:t="http://www.onvif.org/ver10/schema">'
               f"<s:Body>{inner}</s:Body></s:Envelope>").encode()
        self.send_response(400 if bad else 200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *_):
        pass


@pytest.fixture
def cam():
    with FakeCamera() as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield server
        server.shutdown()


def ptz(cam):
    return PtzCamera(OnvifConfig(f"127.0.0.1:{cam.server_port}", "admin", "secret"), timeout=2)


NOISE = np.random.default_rng(1).integers(0, 255, (100, 160, 3), np.uint8).repeat(8, 0).repeat(8, 1)


@pytest.fixture
def s(cam, tmp_path, monkeypatch):
    monkeypatch.setattr(session_module, "SETTLE_MARGIN_S", 0)
    monkeypatch.setattr(Session, "_travel", lambda self, head: 0)
    monkeypatch.setattr(camera, "capture", lambda url: NOISE)
    rig = Rig(shutil.copytree(RIG, tmp_path / "rig"))
    rig.camera["delay_s"] = 0
    session = Session(rig, FakeSender(), ptz=ptz(cam))
    session.start()
    yield session
    session.stop()


def test_day_mode_only_during_session(cam, s):
    assert cam.filter == "OFF" and s.state()["camera_control"] == "ready"
    s.stop()
    assert cam.filter == "AUTO"
    assert "GotoPreset" not in cam.names()  # never moved, so it stays


def test_look_at_and_return(cam, s):
    cam.presets["2"] = "sofa"
    result, _ = s.look_at("sofa")
    assert result == {"view": "sofa", "markers": {}}
    assert "PresetToken>2<" in cam.calls[-1][1]
    s.stop()
    gone = [t for a, t in cam.calls if a == "GotoPreset"]
    assert len(gone) == 2 and "PresetToken>1<" in gone[-1]


def test_unknown_view_does_not_move(cam, s):
    with pytest.raises(ValueError, match="views: table"):
        s.look_at("moon")
    assert "GotoPreset" not in cam.names()


def test_nudge_always_stops(cam, s):
    s.nudge_camera("left", 0.1)
    assert cam.names()[-2:] == ["ContinuousMove", "Stop"]
    assert 'x="-0.3"' in next(t for a, t in cam.calls if a == "ContinuousMove")
    cam.broken.add("ContinuousMove")  # it may have started all the same
    with pytest.raises(RuntimeError, match="not implemented"):
        s.nudge_camera("up", 0.1)
    assert cam.names()[-1] == "Stop"


@pytest.mark.parametrize("args", [("forward", 0.3), ("left", 0), ("left", 1.1), ("left", float("nan"))])
def test_bad_nudge(cam, s, args):
    with pytest.raises(ValueError):
        s.nudge_camera(*args)
    assert "ContinuousMove" not in cam.names()


def test_closing_ends_a_nudge(cam):
    p = ptz(cam)
    p.open()
    t = threading.Thread(target=p.nudge, args=("left", 1))
    t.start()
    while "ContinuousMove" not in cam.names():
        time.sleep(0.01)
    start = time.monotonic()
    p.close()
    t.join()
    assert time.monotonic() - start < 0.8
    assert cam.names()[-3:] == ["Stop", "GotoPreset", "SetImagingSettings"]
    with pytest.raises(RuntimeError):
        p.nudge("left", 0.1)


def test_save_view(cam, s):
    assert s.save_view("sofa")["views"] == ["table", "sofa"]
    with pytest.raises(ValueError, match="overwrite"):
        s.save_view("table")
    s.save_view("table", overwrite=True)
    assert cam.presets == {"1": "table", "2": "sofa"}
    with pytest.raises(ValueError):
        s.save_view("<x>")


def test_lights_work_without_camera(cam, tmp_path, monkeypatch):
    monkeypatch.setattr(Session, "_travel", lambda self, head: 0)
    cam.broken.add("GetProfiles")
    rig = Rig(shutil.copytree(RIG, tmp_path / "rig"))
    for control in (ptz(cam), None):
        s = Session(rig, FakeSender(), ptz=control)
        s.start()
        s.set_beam("head_prism_l", True)
        with pytest.raises(RuntimeError, match="cannot be turned"):
            s.look_at("table")
        s.stop()


def test_waits_until_the_picture_rests(s, monkeypatch):
    frames = [np.roll(NOISE, v, 1) for v in (0, 40, 60, 60)]
    last = frames[-1]
    monkeypatch.setattr(camera, "capture", lambda url: frames.pop(0) if frames else last)
    s.look_at("table")
    assert frames == []


def test_shift():
    assert _shift(NOISE, NOISE) < 0.1
    assert _shift(NOISE, np.roll(NOISE, 12, 1)) == pytest.approx(12, abs=1)


def test_password_is_not_in_repr():
    assert "secret" not in repr(OnvifConfig("h", "u", "secret"))


def test_look_at_a_target(cam, s):
    cam.presets["2"] = "piano"
    s.rig.save_view("piano", ["piano_left"])
    assert s.look_at("piano_left")[0]["view"] == "piano"
    assert "PresetToken>2<" in cam.calls[-1][1]
    moves = cam.names().count("GotoPreset")
    with pytest.raises(ValueError, match="no view shows 'mic'"):
        s.look_at("mic")
    del cam.presets["2"]
    with pytest.raises(ValueError, match="unknown view 'piano'"):
        s.look_at("piano_left")
    assert cam.names().count("GotoPreset") == moves


def test_save_view_with_targets(cam, s):
    with pytest.raises(ValueError, match="unknown targets: moon"):
        s.save_view("piano", targets=["mic", "moon"])
    assert "SetPreset" not in cam.names()
    assert s.save_view("piano", targets=["mic", "table_left"])["targets"] == ["mic", "table_left"]
    assert s.save_view("piano", overwrite=True)["targets"] == ["mic", "table_left"]
    views = Rig(s.rig.path).views
    assert views == s.rig.views and views["piano"] == ["mic", "table_left"]
    assert "table_left" not in views["table"] and "table_center" in views["table"]


def test_stream_url_is_required_and_never_shown(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="RTSP_URL is not set"):
        camera.capture(None)
    url = "rtsp://admin:secret@127.0.0.1:1/x"
    fake = tmp_path / "ffmpeg"
    fake.write_text(f"#!/bin/sh\necho '{url}: refused' >&2\nexit 1\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    with pytest.raises(RuntimeError, match="refused") as e:
        camera.capture(url)
    assert "secret" not in str(e.value)
