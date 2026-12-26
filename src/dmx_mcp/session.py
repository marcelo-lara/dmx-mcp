"""One calibration session: which head is lit, where it points, and the safety rules."""

import logging
import math
import threading
import time

import numpy as np

from . import camera, table as table_module, vision
from .artnet import ArtNetSender
from .geometry import AimModel, clamp, deg_to_raw, raw_to_deg
from .rig import Rig
from .table import TableAim

log = logging.getLogger(__name__)

START_POSITION = 32768
MAX_NUDGE_DEG = 10
IDLE_TIMEOUT_S = 300
SETTLE_MARGIN_S = 0.5


class Session:
    def __init__(self, rig: Rig, sender: ArtNetSender, idle_timeout: float = IDLE_TIMEOUT_S):
        self.rig, self.sender, self.idle_timeout = rig, sender, idle_timeout
        self.positions = {h: (START_POSITION, START_POSITION) for h in rig.heads}
        self.moved: set[str] = set()
        self.unsaved: set[str] = set()
        self.active: str | None = None
        self.beam: dict | None = None  # None: every beam is off
        self._aim: dict[str, AimModel] = {}
        self._table: dict[str, TableAim] = {}  # heads calibrated on the table
        self._lock = threading.RLock()
        self._stopped = threading.Event()
        self._changed_at = 0.0  # when the light last changed
        self._idle: threading.Timer | None = None

    # -- lifecycle

    def start(self) -> dict:
        with self._lock:
            self._output()
            self.sender.start()
            self._wait(max(self._travel(h) for h in self.rig.heads))
            self._touch()
            return self.state()

    def stop(self) -> None:
        """Turn every beam off and stop sending. Never waits for a running tool."""
        self._stopped.set()
        if self._idle:
            self._idle.cancel()
        self.sender.stop(self._dark())

    def _touch(self) -> None:
        if self._idle:
            self._idle.cancel()
        if not self._stopped.is_set():
            self._idle = threading.Timer(self.idle_timeout, self._go_dark)
            self._idle.daemon = True
            self._idle.start()

    def _go_dark(self) -> None:
        with self._lock:
            log.info("idle: beam off")
            self.beam = None
            self._output()

    # -- output

    def _dark(self) -> dict[int, int]:
        """Channel values that turn off every beam without moving anything."""
        return {h.channel(c): 0 for h in self.rig.heads.values()
                for c in ("dim", "shutter") if c in h.model["channels"]}

    def _output(self, lit: bool = True) -> None:
        """Send the current state. Channels not listed here always stay at 0."""
        out = self._dark()
        for head_id, (pan, tilt) in self.positions.items():
            h = self.rig.heads[head_id]
            for axis, value in (("pan", pan), ("tilt", tilt)):
                out[h.channel(f"{axis}_msb")] = value >> 8
                out[h.channel(f"{axis}_lsb")] = value & 0xFF
            out[h.channel("color")] = out[h.channel("gobo")] = 0
        if lit and self.beam:
            h = self.rig.heads[self.active]
            for name, value in h.model.get("arm", {}).items():
                out[h.channel(name)] = value
            for name in ("dim", "color", "gobo"):
                out[h.channel(name)] = self.beam[name]
        self.sender.update(out)
        self._changed_at = time.monotonic()

    def _wait(self, seconds: float) -> None:
        if self._stopped.wait(max(0, seconds)):
            raise RuntimeError("the session was stopped")

    def _travel(self, head_id: str) -> float:
        return max(self.rig.heads[head_id].model["meta"]["travel_time_ms"].values()) / 1000

    # -- queries

    def _head(self, head_id: str):
        if self._stopped.is_set():
            raise RuntimeError("the session was stopped")
        if head_id not in self.rig.heads:
            raise ValueError(f"unknown head {head_id!r}; heads: {', '.join(self.rig.heads)}")
        self._touch()
        return self.rig.heads[head_id]

    def _target(self, target_id: str) -> dict:
        if target_id not in self.rig.targets:
            raise ValueError(f"unknown target {target_id!r}; targets: {', '.join(self.rig.targets)}")
        return self.rig.targets[target_id]

    def position(self, head_id: str) -> dict:
        pan, tilt = self.positions[head_id]
        meta = self.rig.heads[head_id].model["meta"]
        return {"head": head_id, "pan": pan, "tilt": tilt,
                "pan_deg": round(raw_to_deg(pan, meta["pan_range_deg"]), 2),
                "tilt_deg": round(raw_to_deg(tilt, meta["tilt_range_deg"]), 2)}

    def state(self) -> dict:
        with self._lock:
            return {"sending": self.sender.running, "send_error": self.sender.error,
                    "active_head": self.active, "beam": self.beam,
                    "heads": [self.position(h) | {"unsaved": h in self.unsaved}
                              for h in self.rig.heads]}

    # -- control

    def set_beam(self, head_id: str, on: bool, dim_percent: float = 30,
                 color: str | None = None, gobo: str | None = None) -> dict:
        with self._lock:
            head = self._head(head_id)
            if on:
                if not 1 <= dim_percent <= 100:
                    raise ValueError("dim_percent must be from 1 to 100")
                self.beam = {"dim": round(dim_percent * 2.55),
                             "color": self._wheel(head, "color", color),
                             "gobo": self._wheel(head, "gobo", gobo)}
                self.active = head_id
            elif self.active == head_id:
                self.beam = None
            self._output()
            return self.state()

    @staticmethod
    def _wheel(head, wheel: str, label: str | None) -> int:
        """Look up a fixed wheel slot by label. Rotating and shaking slots are left out."""
        key = "color" if wheel == "color" else "image"
        slots = {v["label"].lower(): int(k)
                 for k, v in head.model["meta"]["value_mappings"][wheel].items() if key in v}
        if label is None:
            return 0
        if label.lower() not in slots:
            raise ValueError(f"unknown {wheel} {label!r}; choose from: {', '.join(slots)}")
        return slots[label.lower()]

    def move(self, head_id: str, pan: int, tilt: int, keep_lit: bool = False) -> dict:
        """Move and wait for arrival. The beam is off on the way, unless keep_lit."""
        with self._lock:
            self._head(head_id)
            (pan, a), (tilt, b) = clamp(pan), clamp(tilt)
            self.positions[head_id] = (pan, tilt)
            self.moved.add(head_id)
            self.unsaved.add(head_id)
            self._output(lit=keep_lit or self.active != head_id)
            self._wait(SETTLE_MARGIN_S + (0 if keep_lit else self._travel(head_id)))
            self._output()
            return self.position(head_id) | {"clamped": a or b}

    def nudge(self, head_id: str, pan_deg: float, tilt_deg: float) -> dict:
        if max(abs(pan_deg), abs(tilt_deg)) > MAX_NUDGE_DEG:
            raise ValueError(f"nudge at most {MAX_NUDGE_DEG} degrees per axis")
        with self._lock:
            meta = self._head(head_id).model["meta"]
            pan, tilt = self.positions[head_id]
            return self.move(head_id, pan + deg_to_raw(pan_deg, meta["pan_range_deg"]),
                             tilt + deg_to_raw(tilt_deg, meta["tilt_range_deg"]), keep_lit=True)

    def move_to_target(self, head_id: str, target_id: str) -> dict:
        with self._lock:
            self._head(head_id)
            saved = self._target(target_id)["fixtures"].get(head_id)
            if saved is None:
                raise ValueError(f"{target_id} has no saved position for {head_id}; use aim_at")
            result = self.move(head_id, saved["pan"], saved["tilt"])
            self.unsaved.discard(head_id)
            return result | {"target": target_id}

    def _aim_model(self, head) -> AimModel:
        if head.id not in self._aim:
            self._aim[head.id] = AimModel(self.rig, head)
        return self._aim[head.id]

    def aim_at(self, head_id: str, x: float, y: float, z: float) -> dict:
        if not all(0 <= v <= 1 for v in (x, y, z)):
            raise ValueError("x, y and z must be from 0 to 1")
        with self._lock:
            head = self._head(head_id)
            model = self._aim_model(head)
            return self.move(head_id, *model.estimate(x, y, z)) | {
                "estimate": True, "typical_error_deg": {"pan": round(model.pan_error_deg, 1),
                                                        "tilt": round(model.tilt_error_deg, 1)}}

    def save(self, head_id: str, target_id: str) -> dict:
        with self._lock:
            self._head(head_id)
            self._target(target_id)
            if head_id not in self.moved:
                raise ValueError(f"{head_id} has not been moved in this session")
            result = self.rig.save_position(head_id, target_id, *self.positions[head_id])
            self.unsaved.discard(head_id)
            self._aim.pop(head_id, None)
            return {"head": head_id, "target": target_id} | result

    # -- camera

    def capture(self):
        """Return a frame that is certain to show the current light."""
        with self._lock:
            self._touch()
            cam = self.rig.camera
            self._wait(self._changed_at + cam["delay_s"] - time.monotonic())
            image = camera.capture(cam["rtsp_url"])
            self._touch()
            return image

    def measure_beam(self, head_id: str):
        """Find the spot from a dark and a lit frame. Returns (result, lit frame)."""
        with self._lock:
            self._head(head_id)
            if not self.beam or self.active != head_id:
                raise ValueError(f"turn on the beam of {head_id} first")
            try:
                self._output(lit=False)
                dark = self.capture()
            finally:
                if not self._stopped.is_set():
                    self._output()
            lit = self.capture()
        spot = vision.find_beam(dark, lit)
        if spot is None:
            return {"found": False}, lit
        result = {"found": True, "pixel": [round(v) for v in spot["pixel"]],
                  "box": list(spot["box"]), "brightness_gain": spot["brightness_gain"]}
        table = self.rig.markers["table"]
        try:
            plane = vision.TablePlane(
                vision.detect_markers(dark, self.rig.markers["dictionary"]), table["centers_cm"])
        except ValueError as e:
            return result | {"table_cm": None, "note": str(e)}, lit
        x, y = plane.to_cm(*spot["pixel"])
        cx, cy = (sum(c[i] for c in table["centers_cm"].values()) / 4 for i in (0, 1))
        on_table = (abs(x - cx) <= table["length_cm"] / 2 and abs(y - cy) <= table["width_cm"] / 2)
        return result | {
            "on_table": on_table,
            "table_cm": [round(x, 1), round(y, 1)] if on_table else None,
            "offset_from_markers_cm": {i: [round(x - mx, 1), round(y - my, 1)]
                                       for i, (mx, my) in table["centers_cm"].items()}
            if on_table else None}, lit

    # -- tabletop

    def calibrate_table(self, head_id: str, dim_percent: float = 30) -> dict:
        """Measure spots all over the table and learn how to aim anywhere on it."""
        table = self.rig.markers["table"]
        with self._lock:
            aim = TableAim(self._aim_model(self._head(head_id)), table)
            self._table.pop(head_id, None)
            self.beam = None
            self._output()
            dark = self.capture()
            plane = vision.TablePlane(
                vision.detect_markers(dark, self.rig.markers["dictionary"]), table["centers_cm"])
            self.set_beam(head_id, True, dim_percent)
            try:
                fit, checks = table_module.inner_points(table)
                self._find_table(head_id, aim, dark, plane)
                retry = [p for p in fit if not self._add_spot(head_id, aim, p, dark, plane)]
                failed = [p for p in retry if not self._add_spot(head_id, aim, p, dark, plane)]
                if len(failed) > 1:
                    raise RuntimeError(f"no clean spot at {len(failed)} of {len(fit)} places on "
                                       "the table; the beam may be too wide or blocked")
                errors = []
                for p in checks:
                    spot = self._table_spot(head_id, aim.aim(*p), dark, plane)
                    if spot is None:
                        raise RuntimeError("the check spot was not found; calibration discarded")
                    errors.append({"aimed_cm": _round(p), "measured_cm": _round(spot),
                                   "error_cm": round(math.dist(p, spot), 1)})
            finally:
                if not self._stopped.is_set():
                    self.beam = None
                    self._output()
            self._table[head_id] = aim
            return {"head": head_id, "spots_measured": len(aim.spots), "checks": errors,
                    "proposed_targets": self._table_targets(head_id, None)}

    def _find_table(self, head_id: str, aim: TableAim, dark, plane) -> None:
        """Get a first spot on the table, from the saved positions or the estimate."""
        starts = [t["fixtures"][head_id] for i in ("table_center", "table_left", "table_right")
                  if head_id in (t := self.rig.targets.get(i, {"fixtures": {}}))["fixtures"]]
        poses = [(p["pan"], p["tilt"]) for p in starts]
        for pose in [*poses, aim.aim(*table_module.center(aim.table))]:
            if spot := self._table_spot(head_id, pose, dark, plane):
                aim.add(*spot, *pose)
                return
        raise RuntimeError("could not find the beam on the table: aim it there with nudge and "
                           "save table_center first")

    def _add_spot(self, head_id: str, aim: TableAim, point, dark, plane) -> bool:
        pose = aim.aim(*point)
        spot = self._table_spot(head_id, pose, dark, plane)
        if spot:
            aim.add(*spot, *pose)
        return spot is not None

    def _table_spot(self, head_id: str, pose, dark, plane) -> tuple[float, float] | None:
        """Move there and measure the spot. None if it is missing or cut off by the edge."""
        if self.move(head_id, *pose)["clamped"]:
            return None
        table = self.rig.markers["table"]
        (cx, cy), l, w = table_module.center(table), table["length_cm"] / 2, table["width_cm"] / 2
        region = np.array([plane.to_pixel(cx + a * l, cy + b * w)
                           for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        spot = vision.find_beam(dark, self.capture(), region=region)
        if spot is None:
            return None
        outline = [plane.to_cm(*map(float, p)) for p in spot["outline"]]
        if min(table_module.edge_distance(table, *p) for p in outline) < 0.7:
            return None
        return plane.to_cm(*spot["pixel"])

    def _calibrated(self, head_id: str) -> TableAim:
        self._head(head_id)
        if head_id not in self._table:
            raise RuntimeError(f"run calibrate_table for {head_id} first")
        return self._table[head_id]

    def _table_targets(self, head_id: str, points: dict | None) -> dict[str, dict]:
        aim = self._calibrated(head_id)
        table = aim.table
        if points is None:
            points = {i: table["centers_cm"][m] for i, m in table["targets"].items()}
        out = {}
        for i, (x, y) in points.items():
            if table_module.edge_distance(table, x, y) < 0:
                raise ValueError(f"{i}: ({x}, {y}) cm is not on the table")
            pan, tilt = aim.aim(x, y)
            out[i] = {"pan": pan, "tilt": tilt, "location": aim.location(x, y)}
        return out

    def aim_at_table(self, head_id: str, x_cm: float, y_cm: float) -> dict:
        with self._lock:
            point = self._table_targets(head_id, {"point": [x_cm, y_cm]})["point"]
            return self.move(head_id, point["pan"], point["tilt"])

    def save_table_targets(self, head_id: str, points: dict | None = None) -> dict:
        with self._lock:
            result = self.rig.save_targets(head_id, self._table_targets(head_id, points))
            self._aim.pop(head_id, None)
            return {"head": head_id, "saved": result}


def _round(point) -> list[float]:
    return [round(float(v), 1) for v in point]
