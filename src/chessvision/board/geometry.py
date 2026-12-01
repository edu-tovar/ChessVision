"""Board geometry: top-view homography and crop of the 64 squares.

Used by both training/prepare_data.py and the app, so that the crop is
identical in training and inference.

Corner convention: dict with keys "a1", "h1", "h8", "a8" -> (x, y) in
pixels of the original image.

The board is straightened so that the side nearest the camera ends up at the
bottom. That way the top of each piece (which in an oblique view "invades"
the square behind it) is always above its square, and the tall crop includes
it whatever side the photo was taken from.
"""
import cv2
import numpy as np

FILES = "abcdefgh"
CORNER_ORDER = ("a1", "h1", "h8", "a8")          # cyclic order around the board
BOARD_COORDS = np.float32([[0, 0], [8, 0], [8, 8], [0, 8]])  # (file, rank) of each corner


def _orient(corners: dict) -> tuple[np.ndarray, np.ndarray]:
    """Rotates the corners so that the side nearest the camera ends up at the bottom.

    Returns (image_points, board_coords) in the order BL, BR, TR, TL.
    """
    pts = np.float32([corners[k] for k in CORNER_ORDER])
    # Side nearest the camera = the one with the largest mean y in the image
    k = max(range(4), key=lambda i: pts[i, 1] + pts[(i + 1) % 4, 1])
    idx = [(k + i) % 4 for i in range(4)]
    return pts[idx], BOARD_COORDS[idx]


def warp_board(img: np.ndarray, corners: dict, square_px: int = 64,
               crop_h_squares: int = 2) -> tuple[np.ndarray, list[list[str]]]:
    """Straightens the board to a top-down view.

    Leaves (crop_h_squares - 1) squares of margin at the top so that the
    crops of the top row do not go out of bounds.

    Returns:
        warped: image of (8*square_px) x ((8 + margin)*square_px)
        names:  names[row][col] = square name ("e4") in the warp
    """
    m = crop_h_squares - 1
    s = square_px
    src, board = _orient(corners)
    # Destination BL, BR, TR, TL (y pointing down), with margin m at the top
    dst = np.float32([[0, (8 + m) * s], [8 * s, (8 + m) * s],
                      [8 * s, m * s], [0, m * s]])
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img, H, (8 * s, (8 + m) * s),
                                 flags=cv2.INTER_AREA)

    # Mapping warp cell -> real square (it is an exact rotation)
    grid = np.float32([[0, 8], [8, 8], [8, 0], [0, 0]])
    G = cv2.getPerspectiveTransform(grid, board)
    centers = np.float32([[[c + 0.5, r + 0.5]] for r in range(8) for c in range(8)])
    fr = cv2.perspectiveTransform(centers, G).reshape(8, 8, 2)
    names = [[f"{FILES[int(fr[r, c, 0])]}{int(fr[r, c, 1]) + 1}" for c in range(8)]
             for r in range(8)]
    return warped, names


def crop_squares(img: np.ndarray, corners: dict, square_px: int = 64,
                 crop_h_squares: int = 2) -> dict[str, np.ndarray]:
    """Returns {square: crop} for the 64 squares.

    Each crop is square_px wide x (crop_h_squares * square_px) tall:
    the square at the bottom and what lies "behind" it at the top.
    """
    warped, names = warp_board(img, corners, square_px, crop_h_squares)
    s, h = square_px, crop_h_squares * square_px
    out = {}
    for r in range(8):
        for c in range(8):
            # Square (r, c) spans y in [(r+m)s, (r+m+1)s]; the crop starts m squares earlier
            out[names[r][c]] = warped[r * s: r * s + h, c * s: (c + 1) * s]
    return out


def perspective_ratio(corners: dict) -> float:
    """1.0 = top-down view; the lower, the more oblique."""
    a, b, c, d = (np.float32(corners[k]) for k in CORNER_ORDER)
    n = np.linalg.norm
    r1 = min(n(b - a), n(c - d)) / max(n(b - a), n(c - d))
    r2 = min(n(d - a), n(c - b)) / max(n(d - a), n(c - b))
    return float(min(r1, r2))