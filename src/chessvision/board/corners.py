"""Board corners in the live app: detected automatically at start-up, saved, and helpers.

At start-up the board is detected on the live camera without clicks (board/detect.py) and the
grid is shown for a moment to check it. If it is not found, the 4 outer corners of the playing
area can still be clicked in the order a1, h1, h8, a8. During the game main.py refines them when
the camera or the board moves a little (detect.refine_corners).

Convention (same as board/geometry.py): {"a1", "h1", "h8", "a8"} -> (x, y) in the UNDISTORTED frame.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from chessvision import config
from chessvision.board import detect
from chessvision.board.geometry import CORNER_ORDER, FILES

INITIAL_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
SYMBOL_TO_CLASS = {"P": "white_pawn", "N": "white_knight", "B": "white_bishop",
                   "R": "white_rook", "Q": "white_queen", "K": "white_king",
                   "p": "black_pawn", "n": "black_knight", "b": "black_bishop",
                   "r": "black_rook", "q": "black_queen", "k": "black_king"}


# --- Geometry ------------------------------------------------------------------
def board_to_image_homography(corners: dict) -> np.ndarray:
    """H that maps board coordinates (file, rank) in [0, 8]^2 to image pixels.

    (0, 0) = outer corner of a1, (8, 8) = outer corner of h8. The centre of e4 is (4.5, 3.5).
    """
    src = np.float32([[0, 0], [8, 0], [8, 8], [0, 8]])          # a1, h1, h8, a8
    dst = np.float32([corners[k] for k in CORNER_ORDER])
    return cv2.getPerspectiveTransform(src, dst)


def square_center(corners: dict, square: str, H: np.ndarray | None = None) -> tuple[int, int]:
    """Pixel position of the centre of a square (e.g. for arrows on the real image)."""
    H = board_to_image_homography(corners) if H is None else H
    f, r = FILES.index(square[0]) + 0.5, int(square[1]) - 0.5
    x, y = cv2.perspectiveTransform(np.float32([[[f, r]]]), H)[0, 0]
    return int(round(x)), int(round(y))


def square_polygon(corners: dict, square: str, H: np.ndarray | None = None) -> np.ndarray:
    """Image polygon (4x2 int32) of a square: mask of the square in the frame."""
    H = board_to_image_homography(corners) if H is None else H
    f, r = FILES.index(square[0]), int(square[1]) - 1
    pts = np.float32([[[f, r], [f + 1, r], [f + 1, r + 1], [f, r + 1]]])
    return np.int32(np.round(cv2.perspectiveTransform(pts, H)[0]))


def board_mask(corners: dict, shape: tuple[int, ...], margin: float = 0.0) -> np.ndarray:
    """Binary mask (uint8 0/255) of the board in the frame, optionally enlarged by `margin` squares."""
    H = board_to_image_homography(corners)
    m = margin
    pts = np.float32([[[-m, -m], [8 + m, -m], [8 + m, 8 + m], [-m, 8 + m]]])
    poly = np.int32(np.round(cv2.perspectiveTransform(pts, H)[0]))
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, poly, 255)
    return mask


def draw_grid(img: np.ndarray, corners: dict, color=(0, 255, 0), labels: bool = True) -> np.ndarray:
    """Draws the 8x8 grid and the corner names on a copy of the image."""
    out = img.copy()
    H = board_to_image_homography(corners)
    for i in range(9):
        for a, b in (((i, 0), (i, 8)), ((0, i), (8, i))):
            p = cv2.perspectiveTransform(np.float32([[a, b]]), H)[0]
            cv2.line(out, tuple(np.int32(p[0])), tuple(np.int32(p[1])), color, 1, cv2.LINE_AA)
    if labels:
        for sq in ("a1", "h1", "h8", "a8"):
            x, y = square_center(corners, sq, H)
            cv2.putText(out, sq, (x - 12, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(out, sq, (x - 12, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    return out


# --- Known positions ------------------------------------------------------------
def fen_to_classes(fen: str) -> dict[str, str]:
    """FEN (placement field is enough) -> {square: class name}."""
    out = {}
    for r, row in enumerate(fen.split()[0].split("/")):
        c = 0
        for ch in row:
            if ch.isdigit():
                for _ in range(int(ch)):
                    out[f"{FILES[c]}{8 - r}"] = "empty"
                    c += 1
            else:
                out[f"{FILES[c]}{8 - r}"] = SYMBOL_TO_CLASS[ch]
                c += 1
    return out


# --- Persistence -----------------------------------------------------------------
def save_corners(corners: dict, frame_size: tuple[int, int], path: Path = config.BOARD_CORNERS_FILE) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"frame_size": list(frame_size), "corners": {k: list(corners[k]) for k in CORNER_ORDER}}
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_corners(path: Path = config.BOARD_CORNERS_FILE,
                 frame_size: tuple[int, int] | None = None) -> dict | None:
    """Saved corners, or None if there are none (or they were taken at another resolution)."""
    path = Path(path)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if frame_size is not None and tuple(data["frame_size"]) != tuple(frame_size):
        print(f"[board] Saved corners are for {data['frame_size']}, frame is {list(frame_size)}: ignored.")
        return None
    return {k: tuple(v) for k, v in data["corners"].items()}


# --- Interactive selection on the live camera -------------------------------------
def select_corners(cap, undistort, window: str = "Board setup") -> dict | None:
    """Live window to click the 4 board corners in the order a1, h1, h8, a8.

    Keys: click = next corner | BACKSPACE = undo last | R = restart | ENTER = accept | ESC = cancel.
    Once the 4 corners are in, the 8x8 grid is drawn to check it before accepting.
    Returns the corners (undistorted frame) or None if cancelled.
    """
    pts: list[tuple[int, int]] = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, on_mouse)
    while True:
        ok, raw = cap.read()
        if not ok:
            print("[board] No frames from the camera.")
            cv2.destroyWindow(window)
            return None
        frame = undistort(raw)

        if len(pts) == 4:
            corners = {k: (float(x), float(y)) for k, (x, y) in zip(CORNER_ORDER, pts)}
            view = draw_grid(frame, corners)
            hint = "Check the grid  |  ENTER = save  |  BACKSPACE = undo  |  R = restart"
        else:
            view = frame.copy()
            for name, p in zip(CORNER_ORDER, pts):
                cv2.circle(view, p, 5, (0, 0, 255), -1)
                cv2.putText(view, name, (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if len(pts) > 1:
                cv2.polylines(view, [np.int32(pts)], False, (0, 255, 0), 1)
            hint = f"Click {CORNER_ORDER[len(pts)]}  (order a1, h1, h8, a8)  |  BACKSPACE = undo  |  ESC = cancel"
        cv2.putText(view, hint, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(view, hint, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        cv2.imshow(window, view)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            cv2.destroyWindow(window)
            return None
        if key in (ord("r"), ord("R")):
            pts.clear()
        elif key == 8 and pts:                          # backspace
            pts.pop()
        elif key in (13, 10) and len(pts) == 4:
            cv2.destroyWindow(window)
            return {k: (float(x), float(y)) for k, (x, y) in zip(CORNER_ORDER, pts)}


# --- Automatic detection on the live camera --------------------------------------------
def _put(img, text, org, color=(0, 255, 255), scale=0.6):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1)


def _same_board(ref: np.ndarray, new: np.ndarray) -> np.ndarray | None:
    """`new` in the same corner order as `ref` (a detection has 2 options), or None if it moved."""
    for c in (new, np.roll(new, -2, axis=0)):
        if np.linalg.norm(c - ref, axis=1).max() <= config.BOARD_DETECT_STABLE_PX:
            return c
    return None


def _confirm(cap, undistort, corners: dict, how: str, sure: bool, window: str):
    """Shows the detected grid. Returns the corners, "retry", "manual" or None (cancelled).

    Accepted on its own after BOARD_CONFIRM_SECONDS, unless White's side is not sure or a key
    was pressed: then it waits for ENTER.
    """
    deadline = time.monotonic() + config.BOARD_CONFIRM_SECONDS
    wait = not sure
    while True:
        ok, raw = cap.read()
        if not ok:
            return None
        view = draw_grid(undistort(raw), corners)
        _put(view, f"Board found  |  a1 / White's side: {how}", (10, 28), (0, 255, 0) if sure else (0, 165, 255))
        hint = "ENTER = accept  |  F = flip 180  |  R = detect again  |  M = click the corners  |  ESC = cancel"
        if not wait:
            hint += f"   (accepting in {max(0.0, deadline - time.monotonic()):.1f} s)"
        _put(view, hint, (10, 56))
        cv2.imshow(window, view)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            return None
        if key in (13, 10):
            return corners
        if key in (ord("f"), ord("F")):
            corners, how, sure, wait = detect.flip(corners), "flipped by hand", True, True
        elif key in (ord("r"), ord("R")):
            return "retry"
        elif key in (ord("m"), ord("M")):
            return "manual"
        elif not wait and time.monotonic() >= deadline:
            return corners


def auto_select_corners(cap, undistort, classifier=None, prior: dict | None = None,
                        window: str = "Board setup") -> dict | None:
    """Detects the board on the live camera (no clicks) and shows the grid for a moment.

    The board is accepted after BOARD_DETECT_STABLE_FRAMES frames in a row with the same corners
    (a hand passing by or a bad frame breaks the streak); the corners are averaged over them.
    White's side comes from the CNN (`classifier`, a PieceClassifier) or from `prior` (saved corners).
    Keys while detecting: M = click the corners instead | ESC = cancel.
    After BOARD_DETECT_TIMEOUT s without a board it falls back to clicking (select_corners).
    """
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    streak: list[np.ndarray] = []
    t0 = time.monotonic()
    while True:
        ok, raw = cap.read()
        if not ok:
            print("[board] No frames from the camera.")
            cv2.destroyWindow(window)
            return None
        frame = undistort(raw)
        det = detect.detect_board(frame)
        if det is None:
            streak.clear()
        else:
            same = _same_board(streak[-1], det.corners) if streak else det.corners
            streak = streak + [same] if same is not None else [det.corners]

        view = frame.copy()
        if det is not None:
            for x, y in det.points:
                cv2.circle(view, (int(x), int(y)), 3, (0, 255, 0), -1)
            cv2.polylines(view, [np.int32(np.round(det.corners))], True, (0, 255, 255), 2)
            status = f"Board found {len(streak)}/{config.BOARD_DETECT_STABLE_FRAMES}  ({det.n_inner}/49 grid corners)"
        else:
            status = "Looking for the board...  (whole board in view, hands out of it)"
        left = config.BOARD_DETECT_TIMEOUT - (time.monotonic() - t0)
        _put(view, status, (10, 28))
        _put(view, f"M = click the corners instead  |  ESC = cancel  |  clicking in {max(0.0, left):.0f} s", (10, 56))
        cv2.imshow(window, view)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            cv2.destroyWindow(window)
            return None
        if key in (ord("m"), ord("M")) or left <= 0:
            if left <= 0:
                print("[board] Board not found automatically: click the corners.")
            cv2.destroyWindow(window)
            return select_corners(cap, undistort, window)
        if len(streak) < config.BOARD_DETECT_STABLE_FRAMES:
            continue

        corners, how, sure = detect.name_corners(np.mean(streak, axis=0), frame, classifier, prior)
        print(f"[board] Board detected ({det.n_inner}/49 grid corners, contrast {det.contrast:.0f}). "
              f"a1 / White's side: {how}")
        result = _confirm(cap, undistort, corners, how, sure, window)
        if result == "retry":
            streak, t0 = [], time.monotonic()
            continue
        cv2.destroyWindow(window)
        if result == "manual":
            return select_corners(cap, undistort, window)
        return result


def get_corners(cap, undistort, mode: str = "auto", classifier=None,
                path: Path = config.BOARD_CORNERS_FILE) -> dict | None:
    """Board corners at start-up, saved to `path` (the scripts and the next run use them).

    mode: "auto"   = detect them on the camera (default; clicking if the board is not found),
          "manual" = click a1, h1, h8, a8,
          "saved"  = reuse the saved ones (same resolution); "auto" if there are none.
    classifier: PieceClassifier to tell White's side in "auto" (otherwise: side of the saved corners).
    """
    size = undistort.image_size
    saved = load_corners(path, size)
    if mode == "saved" and saved is not None:
        print(f"[board] Corners loaded from {path}")
        return saved
    if mode == "manual":
        corners = select_corners(cap, undistort)
    else:
        corners = auto_select_corners(cap, undistort, classifier, prior=saved)
    if corners is not None:
        save_corners(corners, size, path)
        print(f"[board] Corners saved to {path}")
    return corners