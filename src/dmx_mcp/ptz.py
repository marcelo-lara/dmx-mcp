"""Turn the camera over ONVIF, using presets as named views.

The office camera advertises exact positions but refuses them, and always reports the same
position. Only timed moves and presets work, so nothing here relies on positions.
"""

import base64
import hashlib
import logging
import os
import re
import threading
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from xml.sax.saxutils import escape, quoteattr

from .config import OnvifConfig

log = logging.getLogger(__name__)

HOME_VIEW = "table"
DAY_MODE = "OFF"  # reversed on this camera: ON, the standard day mode, gives infrared night mode
SPEED = 0.3
MAX_NUDGE_S = 1.0
DIRECTIONS = {"left": (-1, 0), "right": (1, 0), "up": (0, 1), "down": (0, -1)}

_WSS = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-"
_NS = {"s": "http://www.w3.org/2003/05/soap-envelope", "t": "http://www.onvif.org/ver10/schema",
       "device": "http://www.onvif.org/ver10/device/wsdl",
       "media": "http://www.onvif.org/ver10/media/wsdl",
       "ptz": "http://www.onvif.org/ver20/ptz/wsdl",
       "imaging": "http://www.onvif.org/ver20/imaging/wsdl"}


class PtzCamera:
    def __init__(self, config: OnvifConfig, timeout: float = 5):
        self.config, self.timeout = config, timeout
        self._clock_offset = timedelta(0)
        self._profile = self._source = ""
        self._restore_filter: str | None = None
        self._moved = False
        self._closed = threading.Event()
        self._lock = threading.RLock()  # one move at a time

    # -- lifecycle

    def open(self) -> None:
        """Connect, and lock day mode so that a dark room cannot change the picture."""
        with self._lock:
            now = self._call("device", "GetSystemDateAndTime", auth=False).find(".//t:UTCDateTime", _NS)
            if now is not None:  # the login is refused if the clocks differ too much
                parts = [int(now.findtext(f".//t:{k}", "0", _NS))
                         for k in ("Year", "Month", "Day", "Hour", "Minute", "Second")]
                self._clock_offset = (datetime(*parts, tzinfo=timezone.utc)
                                      - datetime.now(timezone.utc))
            profile = self._call("media", "GetProfiles").find("media:Profiles", _NS)
            if profile is None:
                raise RuntimeError("the camera has no media profile")
            self._profile = profile.get("token")
            self._source = profile.findtext("t:VideoSourceConfiguration/t:SourceToken", "", _NS)
            before = self._filter()
            if before and before != DAY_MODE:
                self._restore_filter = before
                self._set_filter(DAY_MODE)

    def close(self) -> None:
        """Stop any movement, go back to the home view and restore the night mode setting."""
        self._closed.set()  # ends a running nudge
        with self._lock:
            self.timeout = min(self.timeout, 2)  # do not hold up quitting
            for step in (self._go_home, self._restore):
                try:
                    step()
                except (RuntimeError, OSError) as e:
                    log.warning("camera: %s", e)

    def _go_home(self) -> None:
        if self._moved:
            self._stop()
            if token := self._presets().get(HOME_VIEW):
                self._goto(token)

    def _restore(self) -> None:
        if self._restore_filter:
            self._set_filter(self._restore_filter)

    # -- moving

    def views(self) -> list[str]:
        return list(self._presets())

    def go_to(self, view: str) -> None:
        with self._lock:
            presets = self._presets()
            if view not in presets:
                raise ValueError(f"unknown view {view!r}; views: {', '.join(presets) or 'none'}")
            self._check_open()
            self._moved = True
            self._goto(presets[view])

    def nudge(self, direction: str, seconds: float) -> None:
        if direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of: {', '.join(DIRECTIONS)}")
        if not 0.1 <= seconds <= MAX_NUDGE_S:
            raise ValueError(f"seconds must be from 0.1 to {MAX_NUDGE_S:g}")
        x, y = (SPEED * v for v in DIRECTIONS[direction])
        with self._lock:
            self._check_open()
            self._moved = True
            try:
                self._ptz("ContinuousMove", f'<Velocity><t:PanTilt x="{x}" y="{y}"/></Velocity>')
                self._closed.wait(seconds)
            finally:
                self._stop()

    def save_view(self, name: str, overwrite: bool = False) -> None:
        """Store where the camera points now as a preset in the camera."""
        if not re.fullmatch(r"[a-z0-9_]{1,24}", name):
            raise ValueError("a view name has 1 to 24 of: a-z, 0-9, _")
        with self._lock:
            self._check_open()
            token = self._presets().get(name)
            if token and not overwrite:
                raise ValueError(f"view {name!r} exists; pass overwrite to replace it")
            self._ptz("SetPreset", f"<PresetName>{name}</PresetName>"
                      + (f"<PresetToken>{escape(token)}</PresetToken>" if token else ""))
            if name not in self._presets():
                raise RuntimeError(f"the camera did not store view {name!r}")

    def _check_open(self) -> None:
        if self._closed.is_set():
            raise RuntimeError("the session was stopped")

    def _stop(self) -> None:
        self._ptz("Stop", "<PanTilt>true</PanTilt><Zoom>true</Zoom>")

    def _goto(self, token: str) -> None:
        self._ptz("GotoPreset", f"<PresetToken>{escape(token)}</PresetToken>")

    def _presets(self) -> dict[str, str]:
        return {p.findtext("t:Name", "", _NS) or p.get("token"): p.get("token")
                for p in self._ptz("GetPresets").findall("ptz:Preset", _NS)}

    # -- day and night mode

    def _filter(self) -> str | None:
        return self._imaging("GetImagingSettings").findtext(".//t:IrCutFilter", None, _NS)

    def _set_filter(self, mode: str) -> None:
        self._imaging("SetImagingSettings", "<ImagingSettings>"
                      f"<t:IrCutFilter>{escape(mode)}</t:IrCutFilter></ImagingSettings>")

    # -- SOAP

    def _ptz(self, action: str, body: str = "") -> ET.Element:
        return self._call("ptz", action, f"<ProfileToken>{escape(self._profile)}</ProfileToken>{body}")

    def _imaging(self, action: str, body: str = "") -> ET.Element:
        return self._call("imaging", action,
                          f"<VideoSourceToken>{escape(self._source)}</VideoSourceToken>{body}")

    def _call(self, service: str, action: str, body: str = "", auth: bool = True) -> ET.Element:
        envelope = (f'<s:Envelope xmlns:s="{_NS["s"]}" xmlns:t="{_NS["t"]}">'
                    f"{self._login() if auth else ''}<s:Body>"
                    f'<{action} xmlns="{_NS[service]}">{body}</{action}></s:Body></s:Envelope>')
        request = urllib.request.Request(
            f"http://{self.config.host}/onvif/{service}_service", envelope.encode(),
            {"Content-Type": "application/soap+xml"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as r:
                data = r.read()
        except urllib.error.HTTPError as e:
            data = e.read()  # faults come with an error status
        except OSError as e:
            raise RuntimeError(f"the camera does not answer: {e}") from None
        try:
            root = ET.fromstring(data)
        except ET.ParseError:
            raise RuntimeError(f"{action}: the camera's answer is not valid XML") from None
        answer = root.find(f"s:Body/{service}:{action}Response", _NS)
        if answer is None:
            reason = root.findtext(".//s:Reason/s:Text", "unexpected answer", _NS)
            raise RuntimeError(f"the camera refused {action}: {reason}")
        return answer

    def _login(self) -> str:
        nonce = os.urandom(16)
        created = (datetime.now(timezone.utc) + self._clock_offset).strftime("%Y-%m-%dT%H:%M:%SZ")
        digest = hashlib.sha1(nonce + created.encode() + self.config.password.encode()).digest()
        return (f'<s:Header><o:Security xmlns:o="{_WSS}wssecurity-secext-1.0.xsd"><o:UsernameToken>'
                f"<o:Username>{escape(self.config.user)}</o:Username>"
                f"<o:Password Type={quoteattr(_WSS + 'username-token-profile-1.0#PasswordDigest')}>"
                f"{base64.b64encode(digest).decode()}</o:Password>"
                f"<o:Nonce EncodingType={quoteattr(_WSS + 'soap-message-security-1.0#Base64Binary')}>"
                f"{base64.b64encode(nonce).decode()}</o:Nonce>"
                f'<u:Created xmlns:u="{_WSS}wssecurity-utility-1.0.xsd">{created}</u:Created>'
                "</o:UsernameToken></o:Security></s:Header>")
