"""Pan/tilt conversion, and a rough aim estimate from room coordinates."""

import math
from statistics import median

from .rig import POSITION_MAX, Head, Rig


def deg_to_raw(deg: float, range_deg: float) -> int:
    return round(deg / range_deg * POSITION_MAX)


def raw_to_deg(raw: int, range_deg: float) -> float:
    return raw * range_deg / POSITION_MAX


def clamp(raw: int) -> tuple[int, bool]:
    """Return the value limited to the 16-bit range, and whether it was changed."""
    limited = max(0, min(POSITION_MAX, raw))
    return limited, limited != raw


def _wrap(deg: float) -> float:
    return (deg + 180) % 360 - 180


class AimModel:
    """Estimates pan/tilt from the mount, with offsets fitted to saved positions.

    Expect errors of several degrees, and far more near the ceiling.
    """

    def __init__(self, rig: Rig, head: Head):
        self.rig, self.head = rig, head
        self.pan_range = head.model["meta"]["pan_range_deg"]
        self.tilt_range = head.model["meta"]["tilt_range_deg"]
        rows = []
        for t in {tuple(t["location"].values()): t for t in rig.targets.values()}.values():
            if saved := t["fixtures"].get(head.id):
                az, el = self._direction(**t["location"])
                rows.append((az, el, raw_to_deg(saved["pan"], self.pan_range),
                             raw_to_deg(saved["tilt"], self.tilt_range)))
        if len(rows) < 3:
            raise ValueError(f"{head.id}: need at least 3 saved positions to estimate aim")
        self.usual_pan = median(r[2] for r in rows)
        fits = []
        for sign in (1, -1):
            off = [math.radians(pan - sign * az) for az, _, pan, _ in rows]
            mean = math.degrees(math.atan2(sum(map(math.sin, off)), sum(map(math.cos, off))))
            error = median(abs(_wrap(math.degrees(o) - mean)) for o in off)
            fits.append((error, sign, mean))
        self.pan_error_deg, self.pan_sign, self.pan_offset = min(fits)
        self.tilt_offset = median(tilt - el for _, el, _, tilt in rows)
        self.tilt_error_deg = median(abs(tilt - el - self.tilt_offset) for _, el, _, tilt in rows)

    def _direction(self, x: float, y: float, z: float) -> tuple[float, float]:
        """Angle around the pan axis and angle along it, in degrees."""
        pos = self.head.mount["position_m"]
        target = self.rig.to_metres(x, y, z)
        d = {k: t - pos[k] for k, t in zip("xyz", target)}
        direction, axis = self.head.mount["pan_axis"]
        side = "y" if axis == "x" else "x"
        along = d[axis] if direction == "+" else -d[axis]
        return (math.degrees(math.atan2(d[side], -d["z"])),
                math.degrees(math.atan2(along, math.hypot(d[side], d["z"]))))

    def estimate_deg(self, x: float, y: float, z: float) -> tuple[float, float]:
        """Pan/tilt in degrees for normalized room coordinates. May be out of range."""
        az, el = self._direction(x, y, z)
        pan = self.pan_sign * az + self.pan_offset
        # The same direction can be reached a full turn apart: stay near the usual range.
        turns = [p for k in range(-2, 3) if 0 <= (p := pan + 360 * k) <= self.pan_range]
        pan = min(turns, key=lambda p: abs(p - self.usual_pan))
        return pan, el + self.tilt_offset

    def estimate(self, x: float, y: float, z: float) -> tuple[int, int]:
        """Raw pan/tilt for normalized room coordinates. May need clamping."""
        pan, tilt = self.estimate_deg(x, y, z)
        return deg_to_raw(pan, self.pan_range), deg_to_raw(tilt, self.tilt_range)
