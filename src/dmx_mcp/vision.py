"""Find ArUco markers and convert image pixels to tabletop centimetres."""

import cv2
import numpy as np


def detect_markers(image: np.ndarray, dictionary: str = "DICT_4X4_50",
                   expected=(), region=None) -> dict[int, np.ndarray]:
    """Return {id: 4x2 corner pixels}. Several passes help with small markers.

    expected lists ids that should be there. If one is missing, they are searched again by their
    white cells inside region ([x, y, width, height] in pixels), because a marker cut out without
    its white border has no outline on a black table.
    """
    aruco = cv2.aruco
    params = aruco.DetectorParameters()
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    params.minMarkerPerimeterRate = 0.01
    params.adaptiveThreshWinSizeMax = 53
    # Small markers have blurred cell borders: sample finely and ignore the borders.
    params.perspectiveRemovePixelPerCell = 8
    params.perspectiveRemoveIgnoredMarginPerCell = 0.25
    detector = aruco.ArucoDetector(
        aruco.getPredefinedDictionary(getattr(aruco, dictionary)), params)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    smooth = cv2.GaussianBlur(gray, (0, 0), 1)
    hits: dict[int, list[np.ndarray]] = {}
    for scale in (1, 1.5, 2, 3):
        for source in (gray, smooth):
            scaled = cv2.resize(source, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            corners, ids, _ = detector.detectMarkers(scaled)
            for i, c in zip([] if ids is None else ids.ravel(), corners):
                # Map pixel centres back to the original image.
                hits.setdefault(int(i), []).append((c[0] + 0.5) / scale - 0.5)
    markers = {i: np.median(found, axis=0) for i, found in hits.items()}
    expected = [int(i) for i in expected]
    if region and any(i not in markers for i in expected):
        x, y, w, h = region
        # The first search can mistake something else for a marker: trust only expected ids.
        found: dict[int, tuple[float, np.ndarray]] = {}
        part = gray[y:y + h, x:x + w]
        for bright in (150, 165, 180, 195, 210) if part.size else ():  # cells run together at some of these levels
            for i, hit in _borderless_markers(part, dictionary, expected,
                                              bright).items():
                found[i] = max(found.get(i, hit), hit, key=lambda s: s[0])
        markers = {i: c + [x, y] for i, (_, c) in found.items()} | {i: c for i, c in markers.items() if i in expected}
    return markers


def _borderless_markers(gray: np.ndarray, dictionary: str, ids: list[int],
                        bright: int, dark: int = 110) -> dict[int, tuple[float, np.ndarray]]:
    """Match markers about 20 to 50 pixels wide by their white cells: {id: (score, corners)}."""
    source = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    size = source.markerSize + 2
    cells = {i: (cv2.aruco.generateImageMarker(source, i, size) > 0).astype(float) for i in ids}
    count, labels, stats, centres = cv2.connectedComponentsWithStats(
        (gray > bright).astype(np.uint8), connectivity=4)
    parts = [j for j in range(1, count) if 6 < stats[j, 4] < 600 and stats[j, 2:4].max() < 40]
    # The printed label next to a marker is one long solid bar.
    solid = set()
    for j in parts:
        x, y, w, h = stats[j, :4]
        ys, xs = np.nonzero(labels[y:y + h, x:x + w] == j)
        a, b = sorted(np.array(cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))[1]) + 1)
        if b > 18 and b > 2 * a:
            solid.add(j)
    best: dict[int, tuple[float, np.ndarray]] = {}
    tried, r = set(), 30
    for seed in parts:
        near = [j for j in parts if j not in solid and np.hypot(*(centres[j] - centres[seed])) < 24]
        for reach in (12, 16, 24):
            middle = centres[near].mean(0) if near else centres[seed]
            group = frozenset(j for j in near if np.hypot(*(centres[j] - middle)) < reach)
            area = stats[list(group), 4].sum() if group else 0
            if group in tried or not 60 < area < 1000:
                continue
            tried.add(group)
            x0, y0 = (np.round(centres[list(group)].mean(0)).astype(int) - r)
            if min(x0, y0) < 0 or x0 + 2 * r > gray.shape[1] or y0 + 2 * r > gray.shape[0]:
                continue
            patch = gray[y0:y0 + 2 * r, x0:x0 + 2 * r].astype(float)
            # A marker without a border only blends in on a dark table, with little else around.
            if np.mean(patch[12:-12, 12:-12] > dark) > 0.6:
                continue
            mask = np.isin(labels[y0:y0 + 2 * r, x0:x0 + 2 * r], list(group))
            patch = np.clip(patch, 40, 220)
            rough = sorted(((*_fit_cells(patch, mask, c), i) for i, c in cells.items()),
                           key=lambda s: -s[0])
            if rough[0][0] < 0.55:  # far off: not worth refining
                continue
            scores = sorted(((*_fit_cells(patch, mask, cells[s[3]], s[1:3]), s[3])
                             for s in rough[:3]), key=lambda s: -s[0])
            if scores[0][0] < 0.85 or (len(scores) > 1 and scores[0][0] - scores[1][0] < 0.08):
                continue
            score, a, o, i = scores[0]
            if i not in best or score > best[i][0]:
                corners = np.array([[0, 0], [size, 0], [size, size], [0, size]], float)
                best[i] = score, corners @ a.T + o + [x0, y0]
    return best


def _fit_cells(patch: np.ndarray, mask: np.ndarray, cells: np.ndarray, start=None):
    """Fit a marker's cells to a picture. Returns (correlation, matrix, offset): cells -> pixels.

    Without start, this is a quick, rough search on every second pixel. With it, a fine one.
    """
    n, zoom = len(cells), 8
    big = np.kron(cells, np.ones((zoom, zoom)))
    soft = cv2.GaussianBlur(big, (0, 0), zoom / 5).astype(np.float32)
    ys, xs = np.mgrid[:patch.shape[0], :patch.shape[1]].astype(np.float32)
    if start is None:
        patch, ys, xs = patch[::2, ::2], ys[::2, ::2], xs[::2, ::2]
    middle = np.array([n / 2, n / 2])

    def score(a, o):
        if np.linalg.det(a) < 4:
            return -1.0
        m = np.linalg.inv(a)
        u = m[0, 0] * (xs - o[0]) + m[0, 1] * (ys - o[1])
        v = m[1, 0] * (xs - o[0]) + m[1, 1] * (ys - o[1])
        inside = (u > 0) & (u < n) & (v > 0) & (v < n)
        if inside.sum() < (25 if start is None else 100):
            return -1.0
        want = cv2.remap(soft, (u[inside] * zoom - 0.5).astype(np.float32),
                         (v[inside] * zoom - 0.5).astype(np.float32), cv2.INTER_LINEAR).ravel()
        got = patch[inside]
        return float(np.corrcoef(got, want)[0, 1]) if got.std() and want.std() else -1.0

    def root(c, power):
        w, e = np.linalg.eigh(c)
        return e @ np.diag(np.maximum(w, 0.05) ** power) @ e.T

    if start is None:
        # Position, size and slant follow from the spread of the white area; the turn is tried out.
        py, px = np.nonzero(mask)
        ty, tx = np.nonzero(big)
        seen, true = np.column_stack([px, py]).astype(float), (np.column_stack([tx, ty]) + 0.5) / zoom
        grow, shrink = root(np.cov(seen.T), 0.5), root(np.cov(true.T), -0.5)
        best = (-1.0, np.eye(2), np.zeros(2))
        for turn in np.radians(np.arange(0, 360, 15)):
            c, s = np.cos(turn), np.sin(turn)
            a = grow @ np.array([[c, -s], [s, c]]) @ shrink
            o = seen.mean(0) - a @ true.mean(0)
            best = max(best, (score(a, o), a, o), key=lambda b: b[0])
        return best
    best = (score(*start), *start)
    step = 0.4
    while step > 0.02:
        better = False
        for k in range(6):
            for move in (step, -step):
                a, o = best[1].copy(), best[2].copy()
                if k < 4:  # change the shape around the middle
                    a.flat[k] += move / n * 2
                    o = o + (best[1] - a) @ middle
                else:
                    o[k - 4] += move
                if (new := score(a, o)) > best[0] + 1e-6:
                    best, better = (new, a, o), True
        if not better:
            step /= 2
    return best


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
    count, labels, stats, _ = cv2.connectedComponentsWithStats((diff > peak * 0.8).astype(np.uint8))  # high: leaves out glare on a shiny table
    # The spot is the region that gained the most light.
    gained = np.bincount(labels.ravel(), weights=diff.ravel(), minlength=count)
    best = 1 + int(np.argmax(gained[1:]))
    ys, xs = np.nonzero(labels == best)
    w = diff[ys, xs].astype(float)
    x, y, width, height = (int(v) for v in stats[best, :4])
    outline = cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32))[:, 0]
    return {"outline": outline, "pixel": (float(np.average(xs, weights=w)), float(np.average(ys, weights=w))),
            "box": (x, y, width, height), "brightness_gain": round(peak)}


def beam_edge(dark: np.ndarray, lit: np.ndarray, plane: TablePlane, table: dict,
              cut: float = 0.5, min_change: int = 12) -> dict | None:
    """Find where the edge of the lit area runs across the tabletop, in cm.

    cut is the share of the full brightness that counts as lit. Edge points at the rim of the table or next to a marker are left out: there the light is
    cut off, or its brightness jumps because of the paper.
    """
    k, margin, card = 6, 1.5, 11  # px per cm; cm kept free at the rim and around marker centres
    centers = np.array(list(table["centers_cm"].values()), float)
    low = centers.mean(0) - [table["length_cm"] / 2, table["width_cm"] / 2]
    size = (round(table["length_cm"] * k), round(table["width_cm"] * k))
    corners = [(0, 0), (size[0], 0), size, (0, size[1])]
    h = cv2.getPerspectiveTransform(
        np.float32([plane.to_pixel(*(low + np.array(c) / k)) for c in corners]), np.float32(corners))
    flat = [cv2.warpPerspective(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), h, size) for i in (dark, lit)]
    diff = cv2.GaussianBlur(cv2.subtract(flat[1], flat[0]), (0, 0), 0.4 * k)
    ys, xs = np.mgrid[:size[1], :size[0]]
    cm = np.stack([xs, ys], -1) / k + low
    paper = np.min([np.linalg.norm(cm - c, axis=-1) for c in centers], axis=0) < card
    for mark in table.get("marks_cm", {}).values():
        paper |= np.linalg.norm(cm - np.array(mark), axis=-1) < 8
    level = float(np.percentile(diff[~paper], 99))
    if level < min_change:
        return None
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        ((diff > level * cut) & ~paper).astype(np.uint8))
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    spot = cv2.morphologyEx((labels == best).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k)))
    contours, _ = cv2.findContours(spot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    edge = max(contours, key=len)[:, 0]
    rim = np.minimum(edge, np.array(size) - 1 - edge).min(1) < margin * k
    near_paper = cv2.dilate(paper.astype(np.uint8), np.ones((2 * k, 2 * k)))[edge[:, 1], edge[:, 0]]
    keep = ~rim & (near_paper == 0)
    return {"edge": edge[keep] / k + low, "inside": cm[spot > 0].mean(0), "level": round(level),
            "complete": bool(keep.all())}
