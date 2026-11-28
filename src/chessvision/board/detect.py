"""Automatic board detection (start-up) and refinement of its corners (live). No clicks.

Detection, on one undistorted frame:
    1. X-corners: saddle points of the image (negative Hessian determinant) kept only if they
       pass a ring test: around a corner of the 8x8 grid the grey level shows 4 alternating
       sectors (the same after a 180 deg turn, the opposite after 90 deg). Piece contours,
       straight edges and blobs fail it.
    2. Lattice: starting from the most regular X-corner, the points are grown into a grid with
       integer coordinates (i, j) and a homography H lattice -> image is fitted (RANSAC).
       Pieces hide some grid corners: H only needs a part of the grid.
    3. 8x8 window: which lattice lines are the border of the board. Every window that fits in
       the frame and has all the X-corners strictly inside (the border has none: it meets the
       frame in T-junctions) is scored by how much its 64 cells alternate light/dark, sampled
       near the corners of each cell (pieces stand in the middle). The best one is the board.
    4. Names: a1 and h8 are the dark corners and a1 -> h1 -> h8 -> a8 runs counterclockwise on
       the image (camera above the board, image not mirrored). Two options remain, 180 deg
       apart: White's side is decided by the CNN (white pieces on the low ranks), otherwise by
       the previously saved corners.

Refinement, when the camera or the board moves a little during the game:
    the 49 inner grid corners are predicted with the current corners and matched with the
    X-corners found within BOARD_REFINE_MAX_SHIFT squares; an affine transform old -> new image
    (RANSAC) moves the 4 corners. It is anchored to the real grid every time, so it does not drift.

Convention (same as board/corners.py): {"a1", "h1", "h8", "a8"} -> (x, y) in the UNDISTORTED frame.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from chessvision import config
from chessvision.board.geometry import CORNER_ORDER

_BOARD = np.float64([[0, 0], [8, 0], [8, 8], [0, 8]])                      # a1, h1, h8, a8
_INNER = np.float64([[i, j] for j in range(1, 8) for i in range(1, 8)])   # 49 inner grid corners
_STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass
class Detection:
    corners: np.ndarray     # (4, 2) a1, h1, h8, a8 for one of the 2 options (the other: np.roll(.., -2, 0))
    points: np.ndarray      # (N, 2) grid corners found (image), for drawing
    n_inner: int            # of them, inside the board (max 49)
    contrast: float         # light/dark alternation of the 64 squares (grey levels)


@dataclass
class Refinement:
    corners: dict           # refined corners
    transform: np.ndarray   # 3x3: old image -> new image (to move reference frames)
    shift: float            # px: largest corner displacement
    points: int             # grid corners used
    rms: float              # px: residual of the fit


# --- Helpers ----------------------------------------------------------------------------
def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _project(H: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def _affine(A: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ A[:, :2].T + A[:, 2]


def _signed_area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def corners_array(corners: dict) -> np.ndarray:
    return np.float64([corners[k] for k in CORNER_ORDER])


def corners_dict(pts) -> dict:
    return {k: (float(x), float(y)) for k, (x, y) in zip(CORNER_ORDER, pts)}


def square_size(corners: dict) -> float:
    """Mean side of a square in px."""
    p = corners_array(corners)
    return float(np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1).mean() / 8)


def _subpix(gray: np.ndarray, pts: np.ndarray, half: int) -> tuple[np.ndarray, np.ndarray]:
    """cornerSubPix -> (points, ok). Not ok = it ran away (no clean corner there, e.g. a piece next to it)."""
    if len(pts) == 0:
        return pts, np.zeros(0, bool)
    p = pts.reshape(-1, 1, 2).astype(np.float32).copy()
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    cv2.cornerSubPix(gray, p, (half, half), (-1, -1), crit)
    p = p.reshape(-1, 2)
    return p, np.linalg.norm(p - pts, axis=1) < 0.5 * half


# --- 1. X-corners ---------------------------------------------------------------------
def ring_score(gray_f: np.ndarray, pts: np.ndarray, radius: float,
               min_contrast: float = config.XCORNER_MIN_CONTRAST, n: int = 32) -> np.ndarray:
    """X-corner score of each point in [-1, 1]: 1 = grid corner, straight edge = -0.5, flat = -1."""
    if len(pts) == 0:
        return np.zeros(0, np.float32)
    a = np.arange(n) * (2 * np.pi / n)
    mx = (pts[:, :1] + radius * np.cos(a)).astype(np.float32)
    my = (pts[:, 1:2] + radius * np.sin(a)).astype(np.float32)
    v = cv2.remap(gray_f, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    v = v - v.mean(axis=1, keepdims=True)
    var = (v * v).mean(axis=1) + 1e-6
    c180 = (v * np.roll(v, n // 2, axis=1)).mean(axis=1) / var      # +1: point-symmetric
    c90 = (v * np.roll(v, n // 4, axis=1)).mean(axis=1) / var       # -1: sectors alternate
    score = 0.5 * (c180 - c90)
    score[np.sqrt(var) < min_contrast] = -1.0
    return score


def find_x_corners(gray: np.ndarray, radii: tuple[float, ...] = (5.0, 8.0),
                   min_score: float = config.XCORNER_MIN_SCORE, nms_radius: int = 6,
                   max_points: int = 800) -> np.ndarray:
    """Candidate corners of the checkerboard grid: (N, 2) float32 (integer pixel positions)."""
    g = gray.astype(np.float32)
    b = cv2.GaussianBlur(g, (0, 0), config.XCORNER_SIGMA)
    dxx = cv2.Sobel(b, cv2.CV_32F, 2, 0, ksize=3)
    dyy = cv2.Sobel(b, cv2.CV_32F, 0, 2, ksize=3)
    dxy = cv2.Sobel(b, cv2.CV_32F, 1, 1, ksize=3)
    resp = dxy * dxy - dxx * dyy                                     # -det(Hessian): > 0 at saddles
    k = 2 * int(nms_radius) + 1
    peak = (resp >= cv2.dilate(resp, np.ones((k, k), np.uint8))) & (resp > max(5.0, 0.01 * float(resp.max())))
    ys, xs = np.nonzero(peak)
    if len(xs) == 0:
        return np.zeros((0, 2), np.float32)
    order = np.argsort(-resp[ys, xs])[:max_points]
    pts = np.stack([xs[order], ys[order]], axis=1).astype(np.float32)
    ring = cv2.GaussianBlur(g, (0, 0), 1.0)
    score = np.min([ring_score(ring, pts, r) for r in radii], axis=0)
    return pts[score >= min_score]


# --- 2. Lattice -------------------------------------------------------------------------
def _spacing_modes(pts: np.ndarray, max_modes: int = 3) -> list[float]:
    """Typical nearest-neighbour distances (px), most common first. Several when there is more
    than one checker pattern in view (e.g. the calibration sheet next to the board)."""
    d1 = cKDTree(pts).query(pts, k=2)[0][:, 1]
    edges = np.arange(np.log(6.0), np.log(400.0), 0.05)
    hist = np.convolve(np.histogram(np.log(d1), edges)[0], [1, 2, 3, 2, 1], mode="same")
    modes: list[float] = []
    for b in np.argsort(-hist):
        if hist[b] == 0 or len(modes) == max_modes:
            break
        s = float(np.exp(0.5 * (edges[b] + edges[b + 1])))
        n = np.count_nonzero((d1 > 0.8 * s) & (d1 < 1.25 * s))
        if n >= config.BOARD_MIN_GRID_POINTS and all(abs(np.log(s / m)) > 0.25 for m in modes):
            modes.append(s)
    return modes


def _basis(pts: np.ndarray, s_hint: float):
    """Grid spacing s and the two grid steps u, v (px) from the nearest-neighbour vectors."""
    k = min(9, len(pts))
    d, idx = cKDTree(pts).query(pts, k=k)
    sel = (d[:, 1] > 0.75 * s_hint) & (d[:, 1] < 1.33 * s_hint)
    if sel.sum() < config.BOARD_MIN_GRID_POINTS:
        return None
    s = float(np.median(d[sel, 1]))
    vec = (pts[idx[sel, 1:]] - pts[sel, None, :]).reshape(-1, 2)
    length = np.linalg.norm(vec, axis=1)
    vec = vec[(length > 0.7 * s) & (length < 1.3 * s)]
    if len(vec) < 8:
        return None
    ang = np.degrees(np.arctan2(vec[:, 1], vec[:, 0])) % 180.0
    hist = np.bincount(np.round(ang).astype(int) % 180, minlength=180).astype(np.float64)
    kern = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)
    hist = np.convolve(np.concatenate([hist[-6:], hist, hist[:6]]), kern, mode="valid")   # circular
    t1 = int(np.argmax(hist))
    t2 = max(((t1 + 90 + o) % 180 for o in range(-30, 31)), key=lambda t: hist[t])

    def step(t: int) -> np.ndarray:
        dvec = np.array([np.cos(np.radians(t)), np.sin(np.radians(t))])
        dot = vec @ dvec
        sel = np.abs(dot) > np.cos(np.radians(12)) * np.linalg.norm(vec, axis=1)
        return (vec[sel] * np.sign(dot[sel])[:, None]).mean(axis=0) if sel.any() else dvec * s

    return step(t1), step(t2), s


def _seeds(pts: np.ndarray, tree: cKDTree, u, v, tol: float) -> list[int]:
    """Points ordered by how many of their 4 grid neighbours exist (then by centrality)."""
    cnt = np.zeros(len(pts), int)
    for d in (u, -u, v, -v):
        dist, _ = tree.query(pts + d, distance_upper_bound=tol)
        cnt += np.isfinite(dist)
    centre = np.median(pts[cnt == cnt.max()], axis=0)
    order = np.lexsort((np.linalg.norm(pts - centre, axis=1), -cnt))
    return [int(k) for k in order if cnt[k] >= 3]


def _grow(pts: np.ndarray, tree: cKDTree, seed: int, u, v, tol: float) -> dict:
    """{(i, j): point index}: breadth-first growth of the grid from the seed."""
    coords, used, queue = {(0, 0): seed}, {seed}, deque([(0, 0)])
    while queue:
        i, j = queue.popleft()
        p = pts[coords[(i, j)]]
        for di, dj in _STEPS:
            back = coords.get((i - di, j - dj))
            step = p - pts[back] if back is not None else di * u + dj * v   # local step follows perspective
            for n, r in ((1, tol), (2, 1.5 * tol)):                          # 2 = jump over a hidden corner
                key = (i + n * di, j + n * dj)
                if key in coords:
                    break
                dist, k = tree.query(p + n * step, distance_upper_bound=r)
                if np.isfinite(dist) and int(k) not in used:
                    coords[key] = int(k)
                    used.add(int(k))
                    queue.append(key)
                    break
    return coords


def _fit_lattice(pts: np.ndarray, tree: cKDTree, coords: dict, s: float):
    """Homography lattice -> image, extending the grid to every X-corner that fits it."""
    def fit(cs: dict, thr: float):
        src = np.float64(list(cs))
        dst = pts[list(cs.values())].astype(np.float64)
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, thr)
        if H is None:
            return None, {}
        return H, {key: k for (key, k), ok in zip(cs.items(), inl.ravel()) if ok}

    H, coords = fit(coords, max(1.5, 0.1 * s))
    for _ in range(6):
        if H is None or len(coords) < config.BOARD_MIN_GRID_POINTS:
            return None
        ks = np.array(list(coords))
        (i0, j0), (i1, j1) = ks.min(axis=0) - 1, ks.max(axis=0) + 1
        grid = np.array([(i, j) for j in range(j0, j1 + 1) for i in range(i0, i1 + 1)])
        dist, idx = tree.query(_project(H, grid), distance_upper_bound=0.25 * s)
        best: dict[int, tuple[float, tuple[int, int]]] = {}        # point -> closest grid node
        for g, dd, k in zip(grid, dist, idx):
            if np.isfinite(dd) and (k not in best or dd < best[k][0]):
                best[int(k)] = (dd, (int(g[0]), int(g[1])))
        new = {key: k for k, (_, key) in best.items()}
        if len(new) < config.BOARD_MIN_GRID_POINTS:
            return None
        H, new = fit(new, max(1.0, 0.03 * s))
        done = new.keys() == coords.keys()
        coords = new
        if done:
            break
    if H is None or len(coords) < config.BOARD_MIN_GRID_POINTS:
        return None
    H, ok = _trimmed_homography(np.float64(list(coords)), pts[list(coords.values())].astype(np.float64))
    if H is None:
        return None
    coords = {key: k for (key, k), good in zip(coords.items(), ok) if good}
    return (H, coords) if len(coords) >= config.BOARD_MIN_GRID_POINTS else None


def _trimmed_homography(src: np.ndarray, dst: np.ndarray):
    """Least-squares homography without the corners a piece pulls aside: (H, kept mask).

    Those are off by a few px only (inside any RANSAC threshold) but they bend the
    extrapolation from the grid corners to the border of the board.
    """
    ok = np.ones(len(src), bool)
    for _ in range(4):
        if ok.sum() < 4:
            return None, ok
        H, _ = cv2.findHomography(src[ok], dst[ok], 0)
        if H is None:
            return None, ok
        res = np.linalg.norm(_project(H, src) - dst, axis=1)
        new = res <= max(1.0, 3.5 * 1.4826 * float(np.median(res[ok])))
        if (new == ok).all():
            return H, ok
        ok = new
    if ok.sum() < 4:
        return None, ok
    return cv2.findHomography(src[ok], dst[ok], 0)[0], ok


# --- 3. 8x8 window ----------------------------------------------------------------------
_OFF = np.array([0.1, 0.15, 0.2, 0.8, 0.85, 0.9])        # 4 patches of 3x3 samples near the cell corners
_OX, _OY = (a.ravel() for a in np.meshgrid(_OFF, _OFF))


def _cell_values(gray_f: np.ndarray, H: np.ndarray, a0: int, a1: int, b0: int, b1: int) -> np.ndarray:
    """Mean grey level near the 4 corners of each lattice cell: [a - a0, b - b0] (NaN = off the frame)."""
    A, B = np.meshgrid(np.arange(a0, a1 + 1), np.arange(b0, b1 + 1), indexing="ij")
    lat = np.stack([A[..., None] + _OX, B[..., None] + _OY], axis=-1).reshape(-1, 2)
    img = _project(H, lat).astype(np.float32)
    h, w = gray_f.shape
    inside = (img[:, 0] >= 0) & (img[:, 0] <= w - 1) & (img[:, 1] >= 0) & (img[:, 1] <= h - 1)
    n = len(_OX)
    vals = cv2.remap(gray_f, img[:, 0].reshape(-1, n), img[:, 1].reshape(-1, n), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE).ravel()
    vals = np.where(inside, vals, np.nan)
    return vals.reshape(A.shape + (n,)).mean(axis=-1)


def _best_window(gray_f: np.ndarray, H: np.ndarray, coords: dict):
    """(score, contrast, i0, j0, outside): the 8x8 window [i0, i0 + 8] x [j0, j0 + 8] of the board."""
    ks = np.array(list(coords))
    (imin, jmin), (imax, jmax) = ks.min(axis=0), ks.max(axis=0)
    a0, a1, b0, b1 = imin - 7, imax + 6, jmin - 7, jmax + 6      # cells of every window considered
    g = _cell_values(gray_f, H, a0, a1, b0, b1)
    A, B = np.meshgrid(np.arange(a0, a1 + 1), np.arange(b0, b1 + 1), indexing="ij")
    sign = np.where((A + B) % 2 == 0, 1.0, -1.0)
    h, w = gray_f.shape
    allowed = max(1, len(ks) // 10)                               # stray X-corners outside the board
    best = None
    for i0 in range(imin - 7, imax):
        for j0 in range(jmin - 7, jmax):
            out = int(np.count_nonzero((ks[:, 0] <= i0) | (ks[:, 0] >= i0 + 8) |
                                       (ks[:, 1] <= j0) | (ks[:, 1] >= j0 + 8)))
            if out > allowed:
                continue
            quad = _project(H, _BOARD + (i0, j0))
            if quad.min() < -2 or (quad[:, 0] > w + 1).any() or (quad[:, 1] > h + 1).any():
                continue                                          # the whole board must be in the frame
            G = g[i0 - a0:i0 - a0 + 8, j0 - b0:j0 - b0 + 8]
            if np.isnan(G).any():
                continue
            c = float(((G - G.mean()) * sign[i0 - a0:i0 - a0 + 8, j0 - b0:j0 - b0 + 8]).mean())
            score = abs(c) * (1 - out / len(ks))
            if best is None or score > best[0]:
                best = (score, c, i0, j0, out)
    return best


# --- Detection --------------------------------------------------------------------------
def _boards_at_scale(gray: np.ndarray, ring: np.ndarray, cand: np.ndarray, s_hint: float) -> list:
    """Board candidates (quality, H, points, contrast, i0, j0, n_inner) for grids of spacing ~s_hint."""
    basis = _basis(cand, s_hint)
    if basis is None:
        return []
    u, v, s = basis
    # Second ring test at the scale of the grid: rejects small X-like details on the pieces
    r1, r2 = max(3.0, 0.12 * s), max(4.0, 0.22 * s)
    pts = cand[np.minimum(ring_score(ring, cand, r1), ring_score(ring, cand, r2)) >= config.XCORNER_MIN_SCORE]
    pts, ok = _subpix(gray, pts, int(np.clip(round(0.12 * s), 3, 10)))
    pts = pts[ok]
    if len(pts) < config.BOARD_MIN_GRID_POINTS:
        return []
    tree = cKDTree(pts)
    tol = 0.3 * s

    out, used, tried = [], set(), 0
    for seed in _seeds(pts, tree, u, v, tol):
        if seed in used:
            continue
        coords = _grow(pts, tree, seed, u, v, tol)
        used |= set(coords.values())
        if len(coords) < config.BOARD_MIN_GRID_POINTS:
            continue
        tried += 1
        fit = _fit_lattice(pts, tree, coords, s)
        if fit is not None:
            H, coords = fit
            win = _best_window(ring, H, coords)
            if win is not None:
                score, c, i0, j0, n_out = win
                n_inner = len(coords) - n_out
                out.append((score * n_inner, H, pts[list(coords.values())], c, i0, j0, n_inner))
        if tried >= 3:                                            # a few separate grids at most
            break
    return out


def detect_board(frame: np.ndarray) -> Detection | None:
    """Board on an undistorted frame, or None. Pieces may be on it (e.g. the initial position)."""
    gray = _gray(frame)
    cand = find_x_corners(gray)
    if len(cand) < config.BOARD_MIN_GRID_POINTS:
        return None
    ring = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
    boards = [b for s in _spacing_modes(cand) for b in _boards_at_scale(gray, ring, cand, s)]
    if not boards:
        return None
    _, H, points, c, i0, j0, n_inner = max(boards, key=lambda b: b[0])
    if abs(c) < config.BOARD_MIN_CONTRAST:
        return None

    # Corners of the window and the colour of the square at each one (light: sign * c > 0)
    K = np.array([[i0, j0], [i0 + 8, j0], [i0 + 8, j0 + 8], [i0, j0 + 8]])
    quad = _project(H, K)
    cell = np.minimum(K, [i0 + 7, j0 + 7])
    dark = np.where(cell.sum(axis=1) % 2 == 0, 1.0, -1.0) * c < 0
    order = [0, 1, 2, 3] if _signed_area(quad) < 0 else [0, 3, 2, 1]   # a1 -> h1 -> h8 -> a8 direction
    quad, dark = quad[order], dark[order]
    quad = np.roll(quad, 0 if dark[0] else -1, axis=0)                  # a dark corner first
    if quad[2, 1] > quad[0, 1]:                                         # same option in every frame
        quad = np.roll(quad, -2, axis=0)
    return Detection(quad, points, n_inner, abs(c))


# --- 4. Names a1, h1, h8, a8 --------------------------------------------------------------
def flip(corners: dict) -> dict:
    """The same board turned 180 deg (a1 <-> h8, h1 <-> a8)."""
    return corners_dict(np.roll(corners_array(corners), -2, axis=0))


def white_side_score(probs: dict[str, np.ndarray], classes: list[str]) -> float:
    """> 0 when the white pieces are on the low ranks and the black ones on the high ranks."""
    w = np.array([c.startswith("white") for c in classes])
    b = np.array([c.startswith("black") for c in classes])
    return float(sum((p[b].sum() - p[w].sum()) * (int(sq[1]) - 4.5) for sq, p in probs.items()))


def match_names(det_corners: np.ndarray, old: dict) -> dict:
    """Of the 2 options, the one closest to the previous corners (re-detection: keep the names)."""
    ref = corners_array(old)
    options = [det_corners, np.roll(det_corners, -2, axis=0)]
    k = int(np.argmin([np.linalg.norm(o - ref, axis=1).sum() for o in options]))
    return corners_dict(options[k])


def name_corners(det_corners: np.ndarray, frame: np.ndarray | None = None, classifier=None,
                 prior: dict | None = None) -> tuple[dict, str, bool]:
    """(corners, how White's side was decided, whether it is reliable). classifier = PieceClassifier."""
    corners = corners_dict(det_corners)
    if classifier is not None and frame is not None:
        score = white_side_score(classifier.board_probs(frame, corners), classifier.classes)
        if abs(score) >= config.BOARD_SIDE_MIN_SCORE:
            return (corners if score > 0 else flip(corners)), f"CNN, white pieces (score {abs(score):.0f})", True
    if prior is not None:
        return match_names(det_corners, prior), "same as the saved corners", True
    return corners, "UNKNOWN - check a1", False


# --- Refinement ---------------------------------------------------------------------------
def refine_corners(frame: np.ndarray, corners: dict,
                   max_shift: float = config.BOARD_REFINE_MAX_SHIFT,
                   min_points: int = config.BOARD_REFINE_MIN_POINTS) -> Refinement | None:
    """Corners re-measured on the grid of this frame, or None if the grid is not found well enough.

    Valid for movements up to `max_shift` squares. Returns the refinement even if the shift is ~0:
    the caller decides (Refinement.shift) whether it is worth applying.
    """
    gray = _gray(frame)
    h, w = gray.shape
    old = corners_array(corners)
    H = cv2.getPerspectiveTransform(_BOARD.astype(np.float32), old.astype(np.float32)).astype(np.float64)
    s = square_size(corners)
    pred = _project(H, _INNER)

    # X-corners in the board area only (+ margin and search radius)
    area = _project(H, [[-0.5, -0.5], [8.5, -0.5], [8.5, 8.5], [-0.5, 8.5]])
    m = max_shift * s
    x0, y0 = (int(max(0, v)) for v in area.min(axis=0) - m)
    x1, y1 = int(min(w, area[:, 0].max() + m)), int(min(h, area[:, 1].max() + m))
    if x1 - x0 < 4 * s or y1 - y0 < 4 * s:
        return None
    cand = find_x_corners(gray[y0:y1, x0:x1], radii=(max(3.0, 0.12 * s), max(4.0, 0.22 * s)),
                          nms_radius=max(3, int(0.2 * s)))
    if len(cand) < min_points:
        return None
    cand = cand + np.float32([x0, y0])
    tree = cKDTree(cand)

    A = None
    for radius in (m, 0.15 * s):                         # coarse match, then tight match after the first fit
        guess = pred if A is None else _affine(A, pred)
        dist, idx = tree.query(guess, distance_upper_bound=radius)
        ok = np.isfinite(dist)
        if ok.sum() < min_points:
            return None
        A, inl = cv2.estimateAffine2D(pred[ok], cand[idx[ok]], method=cv2.RANSAC,
                                      ransacReprojThreshold=max(1.0, 0.05 * s))
        if A is None:
            return None
    keep = ok.copy()
    keep[ok] = inl.ravel().astype(bool)
    dst, clean = _subpix(gray, cand[idx[keep]], int(np.clip(round(0.12 * s), 3, 10)))
    keep[keep] = clean
    src, dst = pred[keep], dst[clean]
    if len(src) < min_points:
        return None
    A, inl = cv2.estimateAffine2D(src, dst, method=cv2.LMEDS)
    if A is None:
        return None
    inl = inl.ravel().astype(bool)
    ij, dst = _INNER[keep][inl], dst[inl]
    n_i, n_j = len(np.unique(ij[:, 0])), len(np.unique(ij[:, 1]))
    if len(ij) < min_points or n_i < 3 or n_j < 3:
        return None
    if n_i >= 4 and n_j >= 4:
        # Enough of the grid: absolute homography board -> image (also follows a tilt of the camera)
        Hn, ok = _trimmed_homography(ij, dst)
        if Hn is None or ok.sum() < min_points:
            return None
        res = _project(Hn, ij[ok]) - dst[ok]
        new = _project(Hn, _BOARD)
        T = Hn @ np.linalg.inv(H)
    else:
        # Only a band of the grid (pieces everywhere else): small affine change of the old corners
        res = _affine(A, _project(H, ij)) - dst
        new = _affine(A, old)
        T = np.vstack([A, [0.0, 0.0, 1.0]])
    rms = float(np.sqrt((res ** 2).sum(axis=1).mean()))
    if rms > max(1.0, 0.04 * s):                         # the points do not move together: not the grid
        return None
    if not _window_holds(gray, new):                     # one square off (periodic grid): not trusted
        return None
    shift = float(np.linalg.norm(new - old, axis=1).max())
    return Refinement(corners_dict(new), T / T[2, 2], shift, len(res), rms)


def _window_holds(gray: np.ndarray, corners: np.ndarray) -> bool:
    """False if the 8x8 window one square away alternates light/dark better than this one.

    The grid is periodic: a board moved ~1 square would match the neighbouring grid corners
    and the refinement would land one square off. The border of the board tells them apart.
    """
    H = cv2.getPerspectiveTransform(_BOARD.astype(np.float32), corners.astype(np.float32)).astype(np.float64)
    g = _cell_values(cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0), H, -1, 8, -1, 8)
    A, B = np.meshgrid(np.arange(-1, 9), np.arange(-1, 9), indexing="ij")
    sign = np.where((A + B) % 2 == 0, 1.0, -1.0)

    def score(di: int, dj: int) -> float:
        G = g[1 + di:9 + di, 1 + dj:9 + dj]
        return abs(float(((G - G.mean()) * sign[1 + di:9 + di, 1 + dj:9 + dj]).mean()))

    here = score(0, 0)
    others = [score(di, dj) for di, dj in _STEPS
              if not np.isnan(g[1 + di:9 + di, 1 + dj:9 + dj]).any()]
    return not np.isnan(here) and all(here > o for o in others)
