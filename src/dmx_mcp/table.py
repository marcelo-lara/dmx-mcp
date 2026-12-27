"""Learn where a head points on the tabletop, from measured beam spots."""

import numpy as np

from .geometry import AimModel, deg_to_raw, raw_to_deg


class TableAim:
    """Table centimetres -> pan/tilt for one head.

    The mount geometry gives the shape; measured spots correct it. With 3 or more
    spots the correction may vary linearly over the table, before that it is constant.
    """

    def __init__(self, model: AimModel, table: dict):
        self.model, self.table = model, table
        self.spots: list[tuple[float, float, float, float]] = []  # x, y, pan error, tilt error
        self.poses: list[tuple[int, int]] = []
        self._fit = np.zeros((3, 2))

    def _base(self, x: float, y: float) -> np.ndarray:
        cx, cy = center(self.table)
        rx, ry, rz = self.table["center_m"]
        room = self.model.rig.room
        return np.array(self.model.estimate_deg(
            (rx - (y - cy) / 100) / room["width_m"],
            (ry + (x - cx) / 100) / room["depth_m"], rz / room["height_m"]))

    def add(self, x: float, y: float, pan: int, tilt: int) -> None:
        """Record that this pan/tilt put the spot at x, y."""
        actual = np.array([raw_to_deg(pan, self.model.pan_range),
                           raw_to_deg(tilt, self.model.tilt_range)])
        self.poses.append((pan, tilt))
        self.spots.append((x, y, *(actual - self._base(x, y))))
        s = np.array(self.spots)
        self._fit = np.zeros((3, 2))
        if len(s) < 3:
            self._fit[0] = s[:, 2:].mean(0)
        else:
            a = np.column_stack([np.ones(len(s)), s[:, :2] / 100])
            self._fit = np.linalg.lstsq(a, s[:, 2:], rcond=None)[0]

    def aim(self, x: float, y: float) -> tuple[int, int]:
        pan, tilt = self._base(x, y) + np.array([1, x / 100, y / 100]) @ self._fit
        return deg_to_raw(pan, self.model.pan_range), deg_to_raw(tilt, self.model.tilt_range)


def location(rig, table: dict, x: float, y: float) -> dict[str, float]:
    """Normalized room location. Table x runs along room +y, table y along room -x."""
    (cx, cy), (rx, ry, rz), room = center(table), table["center_m"], rig.room
    return {"x": round((rx - (y - cy) / 100) / room["width_m"], 3),
            "y": round((ry + (x - cx) / 100) / room["depth_m"], 3),
            "z": round(rz / room["height_m"], 3)}


def center(table: dict) -> tuple[float, float]:
    points = np.array(list(table["centers_cm"].values()), float)
    return tuple(points.mean(0))


def edge_distance(table: dict, x: float, y: float) -> float:
    """Distance in cm from a point to the nearest table edge; negative when outside."""
    cx, cy = center(table)
    return min(table["length_cm"] / 2 - abs(x - cx), table["width_cm"] / 2 - abs(y - cy))


def clear_spot(table: dict) -> tuple[float, float]:
    """A point near the middle of the table, as far as possible from the marks on it."""
    cx, cy = center(table)
    marks = [np.array(m) for m in table.get("marks_cm", {}).values()]
    if not marks:
        return cx, cy
    def room(dx):
        return min(10 ** 3, *(np.linalg.norm(m - (cx + dx, cy)) for m in marks))
    return cx + max(sorted(range(-20, 21), key=abs), key=room), cy


def inner_points(table: dict, inset: float = 11) -> tuple[list, list]:
    """Spots to measure, and other spots to check the result with."""
    cx, cy = center(table)
    dx, dy = table["length_cm"] / 2 - inset, table["width_cm"] / 2 - inset
    fit = [(cx - dx, cy - dy), (cx + dx, cy + dy), (cx + dx, cy - dy), (cx - dx, cy + dy),
           clear_spot(table)]
    return fit, [(cx - dx / 2, cy + dy / 2), (cx + dx / 2, cy - dy / 2)]


def refine_points(table: dict) -> list:
    """Spots that cover the table up to its long edges, for when the aim is roughly known."""
    cx, cy = center(table)
    dx, dy, high = table["length_cm"] / 2 - 11, table["width_cm"] / 2 - 11, table["width_cm"] / 2 - 7.75
    middle, _ = clear_spot(table)
    return [*((cx + a * dx, cy + b * dy) for a, b in ((-1, -1), (1, 1), (1, -1), (-1, 1))),
            *((x, cy + b * high) for x in (cx - 15, middle) for b in (-1, 1)), (middle, cy)]


def head_position(rig, head, table: dict) -> np.ndarray:
    """Mounting position in table centimetres, with z measured up from the tabletop."""
    pos, (rx, ry, rz) = head.mount["position_m"], table["center_m"]
    cx, cy = center(table)
    return np.array([cx + (pos["y"] - ry) * 100, cy - (pos["x"] - rx) * 100, (pos["z"] - rz) * 100])


def _angles(points: np.ndarray, axis_point, head: np.ndarray) -> np.ndarray:
    """Angle in degrees, seen from the head, between tabletop points and one other point."""
    rays = np.column_stack([points, np.zeros(len(points))]) - head
    axis = np.array([*axis_point, 0]) - head
    cos = rays @ axis / np.linalg.norm(rays, axis=1) / np.linalg.norm(axis)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def fit_beam(edge: np.ndarray, start, head: np.ndarray, beam_deg: float | None = None) -> dict:
    """Fit a round beam to the parts of its edge that are visible on the table.

    edge is an Nx2 array in table cm, start a point inside the spot. With beam_deg given, only
    the centre is fitted, which works even if a small part of the edge is visible.
    """
    if beam_deg is None:  # try angles, coarse to fine: more reliable than fitting all at once
        guess = max(1.0, 2 * float(np.median(_angles(edge, start, head))))
        angles, step = np.geomspace(guess / 2, guess * 2.5, 25), None
        for _ in range(4):
            fits = [fit_beam(edge, start, head, a) for a in angles]
            best = min(fits, key=lambda f: f["error_deg"])["beam_deg"]
            step = guess * 0.12 if step is None else step / 4
            angles = [a for a in np.linspace(best - step, best + step, 9) if a > 0.2]
        return min(fits, key=lambda f: f["error_deg"])
    p, weight, e = np.array(start, float), np.ones(len(edge)), np.eye(2) * 0.01
    for _ in range(40):
        r = _angles(edge, p, head) - beam_deg / 2
        weight = 1 / np.maximum(1, np.abs(r) / max(np.median(np.abs(r)) * 3, 0.02))
        j = np.column_stack([(_angles(edge, p + d, head) - beam_deg / 2 - r) / 0.01 for d in e])
        step = np.linalg.lstsq(j * weight[:, None], -r * weight, rcond=None)[0]
        p += np.clip(step, -15, 15)
        if np.abs(step).max() < 1e-3:
            break
    distance = float(np.linalg.norm(np.array([*p, 0]) - head))
    errors = np.sort(np.abs(_angles(edge, p, head) - beam_deg / 2))
    return {"center": (float(p[0]), float(p[1])), "beam_deg": float(beam_deg),
            "width_cm": float(2 * distance * np.tan(np.radians(beam_deg / 2))),
            "error_deg": float(errors[:max(1, int(len(errors) * 0.8))].mean())}  # skip outliers


class HeadPose:
    """Where a head really is and how it is turned, solved from what its beam does.

    Does not rely on the recorded mounting position, which can be far off.
    """

    def __init__(self, model: AimModel, params: np.ndarray, sign: int):
        self.model, self.params, self.sign = model, np.array(params, float), sign

    @property
    def position(self) -> np.ndarray:
        return self.params[:3]

    def _axes(self) -> tuple[str, int]:
        direction, axis = self.model.head.mount["pan_axis"]
        return axis, 1 if direction == "+" else -1

    def _pan_tilt(self, x: float, y: float) -> np.ndarray:
        """Degrees, before the offsets are added."""
        axis, s = self._axes()
        d = np.array([x, y, 0]) - self.position
        along, side = (-d[1], d[0]) if axis == "x" else (d[0], -d[1])
        return np.array([self.sign * np.degrees(np.arctan2(side, -d[2])),
                         np.degrees(np.arctan2(s * along, np.hypot(side, d[2])))])

    def set_offsets(self, x: float, y: float, pan_deg: float, tilt_deg: float) -> "HeadPose":
        self.params[3:5] = np.array([pan_deg, tilt_deg]) - self._pan_tilt(x, y)
        return self

    def direction(self, pan_deg: float, tilt_deg: float) -> np.ndarray:
        """Unit vector of the beam in table axes."""
        axis, s = self._axes()
        az = self.sign * np.radians(pan_deg - self.params[3])
        el = np.radians(tilt_deg - self.params[4])
        along, side = s * np.sin(el), np.cos(el) * np.sin(az)
        x, y = (side, -along) if axis == "x" else (along, -side)
        return np.array([x, y, -np.cos(el) * np.cos(az)])

    def aim(self, x: float, y: float) -> tuple[int, int]:
        pan, tilt = self._pan_tilt(x, y) + self.params[3:5]
        pan = min((pan + 360 * k for k in range(-3, 4)),
                  key=lambda v: abs(v - self.model.usual_pan))
        return deg_to_raw(pan, self.model.pan_range), deg_to_raw(tilt, self.model.tilt_range)


def solve_head(model: AimModel, table: dict, seen: list[dict]) -> tuple[HeadPose, float, float]:
    """Solve head position, offsets and beam angle from beam edges seen at several pan/tilts.

    Each item of seen has edge (Nx2, cm), inside (a point in the spot) and pose (raw pan/tilt).
    Returns the head, the beam angle and the typical error, both in degrees.
    """
    data = [(s["edge"][::max(1, len(s["edge"]) // 80)],
             raw_to_deg(s["pose"][0], model.pan_range), raw_to_deg(s["pose"][1], model.tilt_range))
            for s in seen]
    first = max(range(len(seen)), key=lambda i: len(seen[i]["edge"]))
    recorded, scale = head_position(model.rig, model.head, table), np.array([10, 10, 10, 1, 1, 1.0])
    side = recorded[1] - center(table)[1]

    def residuals(p, sign):
        head, out = HeadPose(model, p[:5], sign), []
        for edge, pan, tilt in data:
            rays = np.column_stack([edge, np.zeros(len(edge))]) - p[:3]
            cos = rays @ head.direction(pan, tilt) / np.linalg.norm(rays, axis=1)
            e = np.degrees(np.arccos(np.clip(cos, -1, 1))) - p[5] / 2
            # Grows slowly for large errors, so stray edge points matter little.
            out.append(np.sign(e) * 0.3 * np.sqrt(2 * (np.sqrt(1 + (e / 0.3) ** 2) - 1)))
        return np.concatenate(out)

    best = None
    for sign in (1, -1):
        for near in (0.35, 0.7, 1.0):  # the recorded position may be too far away
            guess = center(table)[1] + side * near
            head = HeadPose(model, [recorded[0] * near, guess, recorded[2], 0, 0], sign)
            head.set_offsets(*seen[first]["inside"], *data[first][1:])
            p = np.append(head.params, model.head.model["meta"]["beam_angle_deg"])
            p, r = _least_squares(lambda q: residuals(q, sign), p, scale)
            if p[2] > 50 and p[5] > 0 and (best is None or r @ r < best[1] @ best[1]):
                best = p, r, sign
    if best is None:
        raise RuntimeError("could not work out where the head is from the beam's edges")
    p, r, sign = best
    return HeadPose(model, p[:5], sign), float(p[5]), float(np.sqrt(np.mean(r ** 2)))


def solve_spots(model: AimModel, table: dict, spots: list, poses: list) -> HeadPose:
    """Solve a head from spot centres (cm) and the raw pan/tilts that made them."""
    degs = [(raw_to_deg(p, model.pan_range), raw_to_deg(t, model.tilt_range)) for p, t in poses]
    recorded, best = head_position(model.rig, model.head, table), None

    def residuals(p, sign):
        head, out = HeadPose(model, p, sign), []
        for (x, y), pose in zip(spots, degs):
            d = head.direction(*pose)
            hit = (p[:3] - d * p[2] / d[2])[:2] if d[2] < -0.05 else np.array([1e3, 1e3])
            out.append(np.clip(hit - (x, y), -300, 300))
        return np.concatenate(out)
    for sign in (1, -1):
        for near in (0.35, 0.7, 1.0):
            y = center(table)[1] + (recorded[1] - center(table)[1]) * near
            head = HeadPose(model, [recorded[0] * near, y, recorded[2], 0, 0], sign)
            head.set_offsets(*spots[0], *degs[0])
            p, r = _least_squares(lambda q: residuals(q, sign), head.params,
                                  np.array([10, 10, 10, 1, 1.0]))
            if p[2] > 50 and (best is None or r @ r < best[1] @ best[1]):
                best = p, r, sign
    if best is None:
        raise RuntimeError("could not work out where the head is from its spots")
    return HeadPose(model, best[0], best[2])


def _least_squares(fn, p: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Levenberg-Marquardt with a numerical Jacobian."""
    damping, r = 1e-2, fn(p)
    for _ in range(80):
        j = np.column_stack([(fn(p + d) - r) / 1e-3 for d in np.diag(scale) * 1e-3])
        a = j.T @ j
        step = np.linalg.solve(a + damping * np.diag(np.diag(a) + 1e-9), -(j.T @ r)) * scale
        trial = fn(p + step)
        if trial @ trial < r @ r:
            done = r @ r - trial @ trial < 1e-9 * (r @ r)
            p, r, damping = p + step, trial, damping / 4
            if done:
                break
        else:
            damping *= 5
            if damping > 1e8:
                break
    return p, r
