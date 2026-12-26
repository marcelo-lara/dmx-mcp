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
        self._fit = np.zeros((3, 2))

    def location(self, x: float, y: float) -> dict[str, float]:
        """Normalized room location. Table x runs along room +y, table y along room -x."""
        cx, cy = center(self.table)
        rx, ry, rz = self.table["center_m"]
        room = self.model.rig.room
        return {"x": round((rx - (y - cy) / 100) / room["width_m"], 3),
                "y": round((ry + (x - cx) / 100) / room["depth_m"], 3),
                "z": round(rz / room["height_m"], 3)}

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


def center(table: dict) -> tuple[float, float]:
    points = np.array(list(table["centers_cm"].values()), float)
    return tuple(points.mean(0))


def edge_distance(table: dict, x: float, y: float) -> float:
    """Distance in cm from a point to the nearest table edge; negative when outside."""
    cx, cy = center(table)
    return min(table["length_cm"] / 2 - abs(x - cx), table["width_cm"] / 2 - abs(y - cy))


def inner_points(table: dict, inset: float = 11) -> tuple[list, list]:
    """Spots to measure, and other spots to check the result with."""
    cx, cy = center(table)
    dx, dy = table["length_cm"] / 2 - inset, table["width_cm"] / 2 - inset
    fit = [(cx - dx, cy - dy), (cx + dx, cy + dy), (cx + dx, cy - dy), (cx - dx, cy + dy), (cx, cy)]
    return fit, [(cx - dx / 2, cy + dy / 2), (cx + dx / 2, cy - dy / 2)]
