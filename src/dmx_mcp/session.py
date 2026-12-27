"""One calibration session: which head is lit, where it points, and the safety rules."""

import logging
import math
import threading
import time

import cv2
import numpy as np

from . import board as board_module, camera, table as table_module, vision
from .artnet import ArtNetSender
from .geometry import AimModel, clamp, deg_to_raw, raw_to_deg
from .ptz import PtzCamera
from .rig import Rig
from .table import TableAim

log = logging.getLogger(__name__)

START_POSITION = 32768
MAX_NUDGE_DEG = 10
IDLE_TIMEOUT_S = 300
SETTLE_MARGIN_S = 0.5
WIDE_BEAM_DEG = 5  # wider beams spill over the table: use their edge, not their middle
MAX_EDGE_ERROR_DEG = 0.25
NARROW_BOARD_DIM = 0.8  # percent, DMX value 2: brighter overexposes the board, 1 gives no light
MAX_BOARD_SWING_DEG = (45, 20)  # pan, tilt from the saved board_center: stops wild corrections
STILL_PX = 2  # smaller shifts between two frames mean that the camera stands still


class Session:
    def __init__(self, rig: Rig, sender: ArtNetSender, idle_timeout: float = IDLE_TIMEOUT_S,
                 ptz: PtzCamera | None = None, rtsp_url: str | None = None):
        self.rtsp_url = rtsp_url
        self.ptz, self.ptz_error = ptz, None if ptz else "ONVIF_HOST is not set"
        self.rig, self.sender, self.idle_timeout = rig, sender, idle_timeout
        self.positions = {h: (START_POSITION, START_POSITION) for h in rig.heads}
        self.moved: set[str] = set()
        self.unsaved: set[str] = set()
        self.active: str | None = None
        self.beam: dict | None = None  # None: every beam is off
        self._aim: dict[str, AimModel] = {}
        self._beam_deg: float | None = None  # while calibrating a wide beam
        self._seen: list[dict] = []  # the beam edges measured so far
        self._table: dict[str, TableAim | table_module.HeadPose] = {}  # heads calibrated on the table
        self._board: dict[str, dict[str, dict]] = {}  # measured board targets by head
        self._lock = threading.RLock()
        self._stopped = threading.Event()
        self._changed_at = 0.0  # when the light last changed
        self._idle: threading.Timer | None = None

    # -- lifecycle

    def start(self) -> dict:
        with self._lock:
            self._output()
            self.sender.start()
            if self.ptz:
                try:
                    self.ptz.open()
                    self._changed_at = time.monotonic()  # day mode changes the picture
                except RuntimeError as e:  # the lights work without it
                    self.ptz_error = str(e)
            self._wait(max(self._travel(h) for h in self.rig.heads))
            self._touch()
            return self.state()

    def stop(self) -> None:
        """Turn every beam off and stop sending. Never waits for a running tool."""
        self._stopped.set()
        if self._idle:
            self._idle.cancel()
        self.sender.stop(self._dark())  # lights first: the camera may be slow to answer
        if self.ptz:
            self.ptz.close()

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
                    "camera_control": self.ptz_error or "ready",
                    "heads": [self.position(h) | {"unsaved": h in self.unsaved}
                              for h in self.rig.heads]}

    # -- control

    def set_beam(self, head_id: str, on: bool, dim_percent: float = 30,
                 color: str | None = None, gobo: str | None = None) -> dict:
        with self._lock:
            head = self._head(head_id)
            if on:
                if not 0.4 <= dim_percent <= 100:  # 0.4 is DMX value 1
                    raise ValueError("dim_percent must be from 0.4 to 100")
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
            self._wait(self._changed_at + self.rig.camera["delay_s"] - time.monotonic())
            image = camera.capture(self.rtsp_url)
            self._touch()
            return image

    def _camera(self) -> PtzCamera:
        if self._stopped.is_set():
            raise RuntimeError("the session was stopped")
        if self.ptz_error:
            raise RuntimeError(f"the camera cannot be turned: {self.ptz_error}")
        self._touch()
        return self.ptz

    def look_at(self, view: str):
        """Turn the camera to a view, or to the view that shows a target. Returns (result, frame)."""
        with self._lock:
            ptz = self._camera()
            if view in self.rig.targets and view not in self.rig.views:
                target, view = view, self.rig.view_of(view)
                if view is None:
                    raise ValueError(f"no view shows {target!r}; add it with save_view")
            ptz.go_to(view)
            return self._settled({"view": view})

    def nudge_camera(self, direction: str, seconds: float):
        with self._lock:
            self._camera().nudge(direction, seconds)
            return self._settled({"direction": direction, "seconds": seconds})

    def save_view(self, name: str, overwrite: bool = False,
                  targets: list[str] | None = None) -> dict:
        with self._lock:
            ptz = self._camera()
            self.rig.check_targets(targets or [])  # before the camera changes
            ptz.save_view(name, overwrite)
            return {"saved": name, "targets": self.rig.save_view(name, targets),
                    "views": ptz.views()}

    def _markers(self, image) -> dict:
        return vision.detect_markers(image, self.rig.markers["dictionary"],
                                     [*self.rig.markers["table"]["centers_cm"], *self.rig.markers["table"].get("other_ids", [])],
                                     self.rig.markers["table"].get("search_px"))

    def _settled(self, result: dict):
        """Wait until two frames in a row match: the camera does not say when it has arrived."""
        self._changed_at = time.monotonic()
        before = self.capture()
        for _ in range(5):
            image = self.capture()
            if _shift(before, image) < STILL_PX:
                markers = {}  # noise can hide a marker in one of the frames
                for frame in (before, image):
                    markers |= self._markers(frame)
                return result | {"markers": {i: [round(float(v)) for v in c.mean(0)]
                                             for i, c in sorted(markers.items())}}, image
            before = image
        raise RuntimeError("the camera picture does not come to rest")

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
        table, plane, note = self.rig.markers["table"], None, None
        try:
            plane = vision.TablePlane(
                self._markers(dark), table["centers_cm"])
        except ValueError as e:
            note = str(e)
        # Look on the table first: elsewhere, a larger area may have become brighter.
        spot = plane and vision.find_beam(dark, lit, 60, _table_region(plane, table))
        spot = spot or vision.find_beam(dark, lit)
        if spot is None:
            return {"found": False}, lit
        result = {"found": True, "pixel": [round(v) for v in spot["pixel"]],
                  "box": list(spot["box"]), "brightness_gain": spot["brightness_gain"]}
        if plane is None:
            return result | {"table_cm": None, "note": note}, lit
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

    def calibrate_table(self, head_id: str, dim_percent: float | None = None) -> dict:
        """Measure spots all over the table and learn how to aim anywhere on it."""
        table = self.rig.markers["table"]
        with self._lock:
            aim = TableAim(self._aim_model(self._head(head_id)), table)
            wide = self._is_wide(head_id)
            self._beam_deg, self._seen = None, []
            self._table.pop(head_id, None)
            self.beam = None
            self._output()
            for left in (2, 1, 0):  # a bad frame or a passer-by can hide the markers
                dark = self.capture()
                markers = self._markers(dark)
                try:
                    plane = vision.TablePlane(markers, table["centers_cm"])
                    break
                except ValueError:
                    if not left:
                        raise
            self.set_beam(head_id, True, dim_percent or (100 if wide else 2))  # less glare on a shiny table
            try:
                fit, checks = table_module.inner_points(table)
                self._find_table(head_id, aim, dark, plane)
                if wide:  # in the middle hardly any edge shows
                    fit = fit[:4]
                retry = [p for p in fit if not self._add_spot(head_id, aim, p, dark, plane)]
                failed = [p for p in retry if not self._add_spot(head_id, aim, p, dark, plane)]
                if len(failed) > 1:
                    raise RuntimeError(f"no clean spot at {len(failed)} of {len(fit)} places on "
                                       "the table; the beam may be too wide or blocked")
                if wide:
                    aim_result, size = self._solve_wide(head_id, table)
                else:
                    aim_result, count = self._refine(head_id, aim, dark, plane)
                errors = []
                for p in checks:
                    spot = (self._check_wide(head_id, aim_result, size["beam_deg"], p, dark, plane)
                            if wide else self._table_spot(head_id, aim_result.aim(*p), dark, plane))
                    if spot is None:
                        raise RuntimeError("the check spot was not found; calibration discarded")
                    errors.append({"aimed_cm": _round(p), "measured_cm": _round(spot),
                                   "error_cm": round(math.dist(p, spot), 1)})
                if not wide:
                    size = self._beam_size(head_id, aim_result, dark, plane)
            finally:
                if not self._stopped.is_set():
                    self.beam = None
                    self._output()
            self._table[head_id] = aim_result
            return {"head": head_id, "spots_measured": len(self._seen) if wide else count, "checks": errors,
                    "beam": {k: round(v, 2) for k, v in size.items() if k != "center"},
                    "proposed_targets": self._table_targets(head_id, None)}

    def _is_wide(self, head_id: str) -> bool:
        return self.rig.heads[head_id].model["meta"]["beam_angle_deg"] > WIDE_BEAM_DEG

    def _solve_wide(self, head_id: str, table: dict) -> tuple[table_module.HeadPose, dict]:
        """Work out aim and beam size of a wide beam from all the edges seen so far."""
        head, angle, error = table_module.solve_head(
            self._aim_model(self.rig.heads[head_id]), table, self._seen)
        if error > MAX_EDGE_ERROR_DEG:
            raise RuntimeError(f"the beam's edges do not fit together (error {error:.2f} deg)")
        distance = math.dist(head.position, (*table_module.center(table), 0))
        return head, {"beam_deg": angle, "error_deg": error,
                      "width_cm": 2 * distance * math.tan(math.radians(angle / 2))}

    def _check_wide(self, head_id: str, head, beam_deg: float, point, dark, plane):
        """Aim at a point and measure where the middle of a wide spot really is."""
        table = self.rig.markers["table"]
        self.move(head_id, *head.aim(*point))
        seen = vision.beam_edge(dark, self.capture(), plane, table)
        if seen is None or len(seen["edge"]) < 60:
            return None
        return table_module.fit_beam(seen["edge"], seen["inside"], head.position, beam_deg)["center"]

    def _fit_edge(self, head_id: str, dark, plane, beam_deg: float | None, at=None) -> dict | None:
        table = self.rig.markers["table"]
        # A narrow beam glares on the table, so only its bright core counts. A wide one is even.
        cut = 0.5 if self._is_wide(head_id) else 0.8
        seen = vision.beam_edge(dark, self.capture(), plane, table, cut)
        if seen is None or len(seen["edge"]) < 60:
            return None
        if at is None:
            at = table_module.head_position(self.rig, self.rig.heads[head_id], table)
        fit = table_module.fit_beam(seen["edge"], seen["inside"], at, beam_deg)
        if fit["error_deg"] > MAX_EDGE_ERROR_DEG:
            return None
        self._seen.append(seen | {"pose": self.positions[head_id]})
        return fit

    def _refine(self, head_id: str, aim: TableAim, dark, plane) -> tuple[table_module.HeadPose, int]:
        """Measure well-placed spots and solve the head from them alone.

        The first spots are aimed blindly, so some lie near the rim, where they are less exact.
        """
        head = table_module.solve_spots(aim.model, aim.table, [s[:2] for s in aim.spots], aim.poses)
        poses = [head.aim(*p) for p in table_module.refine_points(aim.table)]
        found = [(spot, pose) for pose in poses
                 if (spot := self._table_spot(head_id, pose, dark, plane))]
        if len(found) < 6:
            raise RuntimeError(f"only {len(found)} of {len(poses)} spots were clean; "
                               "the beam may be too wide or blocked")
        return table_module.solve_spots(aim.model, aim.table, *zip(*found)), len(found)

    def _beam_size(self, head_id: str, head: table_module.HeadPose, dark, plane) -> dict:
        """Beam angle, and spot width across the beam, near the middle of the table."""
        self.move(head_id, *head.aim(*table_module.clear_spot(self.rig.markers["table"])))
        if (fit := self._fit_edge(head_id, dark, plane, None, head.position)) is None:
            raise RuntimeError("the edge of the beam is not clear enough to measure its size")
        return fit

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
        if self._is_wide(head_id):
            fit = self._fit_edge(head_id, dark, plane, self._beam_deg)
            if fit and self._beam_deg is None:
                self._beam_deg = fit["beam_deg"]  # rough, until more spots are seen
            return fit and fit["center"]
        table = self.rig.markers["table"]
        spot = vision.find_beam(dark, self.capture(), region=_table_region(plane, table))
        if spot is None:
            return None
        outline = [plane.to_cm(*map(float, p)) for p in spot["outline"]]
        if min(table_module.edge_distance(table, *p) for p in outline) < 0.7:
            return None
        return plane.to_cm(*spot["pixel"])

    def _calibrated(self, head_id: str) -> "TableAim | table_module.HeadPose":
        self._head(head_id)
        if head_id not in self._table:
            raise RuntimeError(f"run calibrate_table for {head_id} first")
        return self._table[head_id]

    def _table_targets(self, head_id: str, points: dict | None) -> dict[str, dict]:
        aim, table = self._calibrated(head_id), self.rig.markers["table"]
        if points is None:
            points = {i: table["centers_cm"][m] for i, m in table["targets"].items()}
        out = {}
        for i, (x, y) in points.items():
            if table_module.edge_distance(table, x, y) < 0:
                raise ValueError(f"{i}: ({x}, {y}) cm is not on the table")
            pan, tilt = aim.aim(x, y)
            out[i] = {"pan": pan, "tilt": tilt, "location": table_module.location(self.rig, table, x, y)}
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

    # -- whiteboard

    def calibrate_board(self, head_id: str, dim_percent: float | None = None) -> dict:
        """Learn from measured spots how to hit the board's corners, edge midpoints and centre."""
        with self._lock:
            head, board = self._head(head_id), self.rig.markers["board"]
            saved = self.rig.targets["board_center"]["fixtures"].get(head_id)
            if saved is None:
                raise ValueError(f"save board_center for {head_id} first")
            self._board.pop(head_id, None)
            self.beam = None
            self._output()
            if self.ptz:
                self.look_at("board")
            dark = self.capture()
            plane, wide = board_module.BoardPlane(dark, board), self._is_wide(head_id)
            angle, at = None, board_module.head_position(self.rig, head)
            meta, axes = head.model["meta"], ("pan", "tilt")
            limit = [deg_to_raw(d, meta[f"{a}_range_deg"]) for d, a in zip(MAX_BOARD_SWING_DEG, axes)]
            edge = board_module.wide_edge if wide else board_module.narrow_edge
            start = (saved["pan"], saved["tilt"])

            def show(pose):
                if (any(abs(p - q) > m for p, q, m in zip(pose, start, limit))
                        or self.move(head_id, *pose)["clamped"]):
                    return None
                return self.capture()

            def look(pose):
                image = show(pose)
                return None if image is None else edge(dark, image, plane, board)

            def middle(seen):
                fit = seen and table_module.fit_beam(seen["edge"], seen["inside"], at, angle)
                return fit["center"] if fit and fit["error_deg"] <= MAX_EDGE_ERROR_DEG else None

            self.set_beam(head_id, True, dim_percent or (100 if wide else NARROW_BOARD_DIM))
            try:
                step = [deg_to_raw(2, meta[f"{a}_range_deg"]) for a in axes]
                probes = [(start[0] + a * step[0], start[1] + b * step[1])
                          for a, b in ((0, 0), (1, 1), (-1, 1), (1, -1), (-1, -1))]
                seen = [(p, look(p)) for p in probes]
                if edges := [e for _, e in seen if e]:
                    angle = board_module.beam_angle(edges, at)
                # The saved sides show how the head moves far from the middle.
                sides = [(p["pan"], p["tilt"]) for t in ("board_left", "board_right")
                         if (p := self.rig.targets.get(t, {"fixtures": {}})["fixtures"].get(head_id))]
                aim = board_module.LocalAim()
                for pose, e in seen + [(p, look(p)) for p in sides]:
                    if spot := middle(e):
                        aim.add(spot, pose)
                if len(aim.spots) < 3:
                    raise RuntimeError(f"only {len(aim.spots)} spots were found near "
                                       "board_center: correct it with nudge and save it first")
                points = board_module.grid(board)
                results = {n: self._correct(aim, lambda q: middle(look(q)), p, 1 if wide else 0.5)
                           for n, p in points.items()}
            finally:
                if not self._stopped.is_set():
                    self.beam = None
                    self._output()
            self._board[head_id] = {n: r for n, r in results.items() if r}
            return {"head": head_id, "targets": results, "spots_measured": len(aim.spots),
                    "beam_deg": angle and round(angle, 2),
                    "failed": [n for n, r in results.items() if r is None]}

    @staticmethod
    def _correct(aim, measure, point, good_cm: float, tries: int = 8) -> dict | None:
        """Aim at a point, measure and correct until the spot is there. Returns the best try."""
        best, missed = None, 0
        for _ in range(tries):
            goal = np.array(point, float)
            if missed % 2:  # hidden, or too far at once: go half way
                goal = (goal + min(aim.spots, key=lambda s: math.dist(s, goal))) / 2
            # Things on the board can hide the spot on the way: come from another side then.
            if (spot := measure(pose := aim.aim(goal, 0 if missed % 2 else missed // 2))) is None:
                missed += 1
                continue
            missed += missed % 2
            aim.add(spot, pose)
            error = math.dist(spot, point)
            if best is None or error < best["error_cm"]:
                best = {"pan": pose[0], "tilt": pose[1], "measured_cm": _round(spot),
                        "error_cm": round(error, 1)}
            if error <= good_cm:
                break
        return best

    def save_board_targets(self, head_id: str, targets: list[str] | None = None) -> dict:
        with self._lock:
            self._head(head_id)
            found = self._board.get(head_id)
            if not found:
                raise RuntimeError(f"run calibrate_board for {head_id} first")
            if missing := [t for t in targets or [] if t not in found]:
                raise ValueError(f"not measured: {', '.join(missing)}")
            points = board_module.grid(self.rig.markers["board"])
            result = self.rig.save_targets(head_id, {
                t: {"pan": found[t]["pan"], "tilt": found[t]["tilt"],
                    "location": board_module.location(self.rig, *points[t])}
                for t in targets or found})
            self._aim.pop(head_id, None)
            if "board" in self.rig.views:
                self.rig.save_view("board", [*self.rig.views["board"], *result])
            return {"head": head_id, "saved": result}


def _shift(a: np.ndarray, b: np.ndarray) -> float:
    """How far the scene moved between two frames, in pixels."""
    scale = 4
    small = [np.float32(cv2.cvtColor(cv2.resize(i, None, fx=1 / scale, fy=1 / scale,
                                                interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
             for i in (a, b)]
    window = cv2.createHanningWindow(small[0].shape[::-1], cv2.CV_32F)
    return scale * math.hypot(*cv2.phaseCorrelate(*small, window)[0])


def _table_region(plane, table: dict) -> np.ndarray:
    """The tabletop outline, in pixels."""
    (cx, cy), l, w = table_module.center(table), table["length_cm"] / 2, table["width_cm"] / 2
    return np.array([plane.to_pixel(cx + a * l, cy + b * w)
                     for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def _round(point) -> list[float]:
    return [round(float(v), 1) for v in point]
