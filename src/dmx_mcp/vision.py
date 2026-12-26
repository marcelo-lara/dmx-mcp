"""Find ArUco markers and convert image pixels to tabletop centimetres."""

import cv2
import numpy as np


def detect_markers(image: np.ndarray, dictionary: str = "DICT_4X4_50") -> dict[int, np.ndarray]:
    """Return {id: 4x2 corner pixels}. Several passes help with small markers."""
    aruco = cv2.aruco
    params = aruco.DetectorParameters()
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    params.minMarkerPerimeterRate = 0.01
    params.adaptiveThreshWinSizeMax = 53
    detector = aruco.ArucoDetector(
        aruco.getPredefinedDictionary(getattr(aruco, dictionary)), params)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    contrast = cv2.createCLAHE(3, (8, 8)).apply(gray)
    hits: dict[int, list[np.ndarray]] = {}
    for scale in (1, 2, 3):
        for source in (gray, contrast):
            scaled = cv2.resize(source, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            corners, ids, _ = detector.detectMarkers(scaled)
            for i, c in zip([] if ids is None else ids.ravel(), corners):
                # Map pixel centres back to the original image.
                hits.setdefault(int(i), []).append((c[0] + 0.5) / scale - 0.5)
    return {i: np.median(found, axis=0) for i, found in hits.items()}


def _project(h: np.ndarray, points) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(points, float).reshape(-1, 1, 2), h).reshape(-1, 2)


class TablePlane:
    """Pixel <-> table mapping. Only valid for points on the tabletop."""

    def __init__(self, markers: dict[int, np.ndarray], centers_cm: dict[str, list[float]]):
        missing = [i for i in centers_cm if int(i) not in markers]
        if missing:
            raise ValueError(f"table markers not found: {', '.join(missing)}")
        # Where the diagonals cross is the true centre, even in perspective.
        pixels = np.float32([_project(cv2.getPerspectiveTransform(
            np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), np.float32(markers[int(i)])),
            [[0.5, 0.5]])[0] for i in centers_cm])
        self._to_cm = cv2.getPerspectiveTransform(pixels, np.float32(list(centers_cm.values())))

    def to_cm(self, x: float, y: float) -> tuple[float, float]:
        return tuple(map(float, _project(self._to_cm, [[x, y]])[0]))

    def to_pixel(self, x: float, y: float) -> tuple[float, float]:
        return tuple(map(float, _project(np.linalg.inv(self._to_cm), [[x, y]])[0]))


def find_beam(dark: np.ndarray, lit: np.ndarray, min_change: int = 25,
              region: np.ndarray | None = None) -> dict | None:
    """Locate the light spot by comparing a frame without the beam to one with it.

    region is an optional polygon (pixels) to search in.
    """
    diff = cv2.subtract(cv2.cvtColor(lit, cv2.COLOR_BGR2GRAY), cv2.cvtColor(dark, cv2.COLOR_BGR2GRAY))
    diff = cv2.GaussianBlur(diff, (0, 0), 4)
    if region is not None:
        mask = np.zeros_like(diff)
        cv2.fillPoly(mask, [np.round(region).astype(np.int32)], 255)
        diff[mask == 0] = 0
    peak = float(diff.max())
    if peak < min_change:
        return None
    count, labels, stats, _ = cv2.connectedComponentsWithStats((diff > peak / 2).astype(np.uint8))
    # The spot is the region that gained the most light.
    gained = np.bincount(labels.ravel(), weights=diff.ravel(), minlength=count)
    best = 1 + int(np.argmax(gained[1:]))
    ys, xs = np.nonzero(labels == best)
    w = diff[ys, xs].astype(float)
    x, y, width, height = (int(v) for v in stats[best, :4])
    outline = cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32))[:, 0]
    return {"outline": outline, "pixel": (float(np.average(xs, weights=w)), float(np.average(ys, weights=w))),
            "box": (x, y, width, height), "brightness_gain": round(peak)}
