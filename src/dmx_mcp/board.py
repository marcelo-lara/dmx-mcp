"""Aim heads at the corners, edge midpoints and centre of the whiteboard, from measured spots.

Board cm: x from the left edge (desks) to the right (door), y up from the bottom edge.
"""

import cv2
import numpy as np

from . import table as table_module
from .vision import TablePlane

ROWS, COLUMNS = {"top": 1, "mid": 0.5, "bottom": 0}, {"left": 0, "center": 0.5, "right": 1}
WHITE_RUN = 12  # white pixels in a row that count as the board, not as something stuck on it


def grid(board: dict) -> dict[str, tuple[float, float]]:
    """Corners, edge midpoints and centre of the white surface, by target id."""
    points = {f"board_{r}_{c}": (board["width_cm"] * x, board["height_cm"] * y)
              for r, y in ROWS.items() for c, x in COLUMNS.items()}
    # From the middle outwards, so that each point is close to one that was already measured.
    return dict(sorted(points.items(), key=lambda p: -("center" in p[0]) - ("mid" in p[0])))


def location(rig, x: float, y: float) -> dict[str, float]:
    """Normalized room location, from the recorded location of board_center."""
    board, mid = rig.markers["board"], rig.targets["board_center"]["location"]
    return {"x": round(mid["x"] + (x - board["width_cm"] / 2) / 100 / rig.room["width_m"], 3),
            "y": mid["y"],
            "z": round(mid["z"] + (y - board["height_cm"] / 2) / 100 / rig.room["height_m"], 3)}


def head_position(rig, head) -> np.ndarray:
    """Mounting position in board cm, with z measured from the board into the room."""
    board, pos = rig.markers["board"], head.mount["position_m"]
    x, y, z = rig.to_metres(**rig.targets["board_center"]["location"])
    return np.array([board["width_cm"] / 2 + (pos["x"] - x) * 100,
                     board["height_cm"] / 2 + (pos["z"] - z) * 100, (y - pos["y"]) * 100])


class BoardPlane(TablePlane):
    """Pixel <-> board cm, from the four corners of the white surface."""

    def __init__(self, image: np.ndarray, board: dict):
        self.corners = find_corners(image, board["search_px"])
        w, h = board["width_cm"], board["height_cm"]
        # The camera faces the board, so the left of the image is the right of the room.
        self._to_cm = cv2.getPerspectiveTransform(
            np.float32(self.corners), np.float32([[w, h], [0, h], [0, 0], [w, 0]]))


def find_corners(image: np.ndarray, region) -> np.ndarray:
    """Corner pixels in image order: top left, top right, bottom right, bottom left."""
    x0, y0, w, h = region
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[y0:y0 + h, x0:x0 + w]
    if gray.shape != (h, w):
        raise ValueError("the board's search_px lies outside the image")
    gray = cv2.GaussianBlur(gray, (0, 0), 1.5)
    low, high = np.percentile(gray, (10, 75)).astype(float)
    if high - low < 40:
        raise ValueError("the board does not stand out from the wall; is the room light on?")
    white = (gray > (low + high) / 2).astype(np.uint8)

    def side(rows: np.ndarray) -> list[tuple[int, int]]:
        """(line, first white pixel) for lines away from the corners."""
        n, out = len(rows), []
        for i in range(n // 4, n * 3 // 4, 3):
            runs = np.convolve(rows[i], np.ones(WHITE_RUN), "valid") == WHITE_RUN
            if runs.any():
                out.append((i, int(np.argmax(runs))))
        return out
    left = _line([(x, y) for y, x in side(white)])
    right = _line([(w - 1 - x, y) for y, x in side(white[:, ::-1])])
    top = _line([(x, y) for x, y in side(white.T)])
    bottom = _line([(x, h - 1 - y) for x, y in side(white.T[:, ::-1])])
    corners = [np.cross(a, b) for a, b in ((top, left), (top, right), (bottom, right), (bottom, left))]
    corners = np.array([c[:2] / c[2] for c in corners])
    if (corners < 0).any() or (corners > (w, h)).any() or cv2.contourArea(np.float32(corners)) < w * h * 0.3:
        raise ValueError("the board's corners were not found; is something in front of it?")
    return corners + [x0, y0]


def _line(points) -> np.ndarray:
    """A straight line through most of the points, in homogeneous form."""
    p = np.float32(points)
    for _ in range(4):
        if len(p) < 20:
            raise ValueError("an edge of the board is hidden")
        dx, dy, x, y = cv2.fitLine(p, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        away = np.abs((p[:, 0] - x) * dy - (p[:, 1] - y) * dx)
        p = p[away <= max(1.5, 2 * np.median(away))]
    if np.median(away) > 1.5:
        raise ValueError("an edge of the board is not straight; is something in front of it?")
    return np.cross([x, y, 1], [x + dx, y + dy, 1])


def _largest(mask: np.ndarray) -> np.ndarray | None:
    """Contour pixels of the largest area."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best = max(contours, key=cv2.contourArea, default=None)
    return None if best is None or cv2.contourArea(best) < 50 else best


def _to_cm(plane, pixels: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.float64(pixels).reshape(-1, 1, 2), plane._to_cm).reshape(-1, 2)


def narrow_edge(dark: np.ndarray, lit: np.ndarray, plane, board: dict) -> dict | None:
    """Edge of a small, dim spot in cm, on the board or the wall next to it.

    The wall gains far more brightness than the almost white board, so each has its own limit.
    Edges of the frame and of things on the board are left out: they are not the beam's.
    """
    before, after = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in (dark, lit))
    gain = cv2.GaussianBlur(cv2.subtract(after, before), (0, 0), 1)
    white, near = np.zeros_like(gain), np.zeros_like(gain)
    cv2.fillPoly(white, [np.round(plane.corners).astype(np.int32)], 255)
    w, h, m = board["width_cm"], board["height_cm"], 20
    around = [plane.to_pixel(*p) for p in ((-m, -m), (w + m, -m), (w + m, h + m), (-m, h + m))]
    cv2.fillPoly(near, [np.round(around).astype(np.int32)], 255)
    gain[near == 0] = 0
    off_board = gain[(white == 0) & (gain > 20)]
    wall = max(20, 0.5 * float(np.percentile(off_board, 90))) if len(off_board) > 50 else 20
    area = np.where(white > 0, gain > 18, gain > wall).astype(np.uint8)
    area = cv2.morphologyEx(area, cv2.MORPH_OPEN, np.ones((3, 3)))
    contour = _largest(cv2.morphologyEx(area, cv2.MORPH_CLOSE, np.ones((15, 15))))
    if contour is None:
        return None
    points = _to_cm(plane, contour)
    spread = np.ptp(points, axis=0)
    if not (spread.max() > 6 and spread.max() < 40):
        return None  # not a spot, or glare
    x, y = points.T
    keep = np.min([np.abs(x + 1), np.abs(x - w - 1), np.abs(y + 1), np.abs(y - h - 1)], axis=0) > 2
    for mark in board.get("marks_cm", {}).values():
        keep &= np.hypot(x - mark[0], y - mark[1]) > 7
    # Only the outside of the spot: things on the board cut dents into it.
    hull = np.float32(cv2.convexHull(np.float32(points)))
    keep &= np.array([cv2.pointPolygonTest(hull, tuple(map(float, p)), True) for p in points]) < 0.4
    return {"edge": points[keep], "inside": points.mean(0)} if keep.sum() >= 40 else None


def wide_edge(dark: np.ndarray, lit: np.ndarray, plane, board: dict) -> dict | None:
    """Edge of a wide spot in cm, on the board and on the free wall above and to the left of it."""
    before, after = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in (dark, lit))
    gain = cv2.GaussianBlur(cv2.subtract(after, before), (0, 0), 1.5)
    contour = _largest(cv2.morphologyEx((gain > 20).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25))))
    if contour is None:
        return None
    points = _to_cm(plane, contour)
    (x, y), w, h = points.T, board["width_cm"], board["height_cm"]
    on_board = (x > 3) & (x < w - 3) & (y > 3) & (y < h - 3)
    # The frame, the shelf below and the door side are left out.
    on_wall = ((x < -5) | (y > h + 5)) & (x > -60) & (x < w + 5) & (y > -8) & (y < h + 22)
    keep = on_board | on_wall
    for mark in board.get("marks_cm", {}).values():
        keep &= np.hypot(x - mark[0], y - mark[1]) > 10
    if keep.sum() < 150:
        return None
    return {"edge": points[keep][::3], "inside": points.mean(0)}


def beam_angle(edges: list[dict], head: np.ndarray) -> float:
    """Beam angle as seen from the recorded mounting position, from spots near the middle."""
    return float(np.median([table_module.fit_beam(e["edge"], e["inside"], head)["beam_deg"] for e in edges]))


class LocalAim:
    """Board cm -> raw pan/tilt, fitted to the spots measured so far."""

    def __init__(self, spots=(), poses=()):
        self.spots, self.poses = [tuple(p) for p in spots], [tuple(p) for p in poses]

    def add(self, spot, pose) -> None:
        self.spots.append(tuple(spot))
        self.poses.append(tuple(pose))

    def aim(self, point, start: int = 0) -> tuple[int, int]:
        """Start from the nearest measured spot and add the difference, fitted mostly to near spots.

        start picks another spot to start from: 1 is the next nearest that is at least 10 cm away.
        """
        spots = np.array(self.spots, float)
        away = np.hypot(*(spots - point).T)
        terms, weight = np.column_stack([np.ones(len(spots)), spots / 100]), 1 / (away ** 2 + 15 ** 2)
        fit = np.linalg.lstsq(terms * weight[:, None], np.array(self.poses) * weight[:, None], rcond=None)[0]
        starts: list[int] = []
        for i in np.argsort(away):
            if all(np.hypot(*(spots[i] - spots[j])) >= 10 for j in starts):
                starts.append(int(i))
        near = starts[start % len(starts)]
        change = (np.array(point) - spots[near]) / 100 @ fit[1:]
        return tuple(int(v) for v in np.round(self.poses[near] + change))
