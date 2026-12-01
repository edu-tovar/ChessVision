"""Hand tracker: MOG2 background subtraction + morphology + largest contour + Kalman filter.

Only the board (plus a margin, where the arm comes in) is analysed. The tracker also tells
the app WHEN to read the board:

    IDLE --hand appears--> HAND --hand leaves--> SETTLING --scene still N frames--> IDLE
                            |                       |  emits "settled": read the position now
                            |                       +--hand comes back--> HAND
                            +--still "hand" that is only a lighting change--> SETTLING ("ghost")
                            +--still blob left inside the board (moved pieces)--> SETTLING ("hand_out")

After "settled" the background model is re-initialised with the current frame, so the pieces
that were just moved become background and do not show up as foreground in the next move.

Pieces left behind: while the hand is there the background is frozen, so when it leaves, the
piece just moved (its old and its new square) is still foreground. Usually those are two blobs
smaller than a hand, but a tall piece moved to the next square (every king move, a capture next
to it...) makes a single blob above HAND_MIN_AREA, and the tracker would never leave HAND (it is
not a lighting change, so it is not a ghost either). A hand comes with its arm, which crosses
the outer edge of the analysed area (board + margin); pieces stay inside it. And if the arm is
not seen (a dark sleeve over the dark table), the hand alone is still bigger than a few pieces.
So a still blob that does not reach that edge and is not bigger than HAND_LEFT_MAX_SQUARES
squares, for HAND_OFF_FRAMES frames, is what the hand left behind: the background is re-learnt
and the tracker goes on to SETTLING, so the move is read as usual (the move detector compares
with its own reference image, not with this background).

Ghosts: while in HAND the background does not learn (so a hand held still is not absorbed).
If the light changes after the background was learnt (the arm's shadow leaves the board, the
camera changes its exposure), MOG2 marks the brighter area as foreground (it only discards what
gets darker, as shadow) and the tracker would stay in HAND forever. So when nothing moves on the
board but a "hand" is still there, its area is compared with the background: if the board under
it has the same texture, only with other light, it is not a hand -> re-learn the background
(what the B key does) and go to SETTLING, so a move made meanwhile is still read.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from chessvision import config
from chessvision.board.corners import board_mask, board_to_image_homography
from chessvision.board.geometry import FILES


@dataclass
class TrackResult:
    state: str                                  # "idle" | "hand" | "settling"
    event: str | None = None                    # "hand_in" | "hand_out" | "ghost" | "settled" | None
    detected: bool = False                      # hand measured in this frame
    contour: np.ndarray | None = None
    bbox: tuple[int, int, int, int] | None = None
    centroid: tuple[float, float] | None = None     # measured
    position: tuple[float, float] | None = None     # Kalman estimate (also when briefly lost)
    velocity: tuple[float, float] | None = None     # px/frame (Kalman)
    tip: tuple[int, int] | None = None              # contour point deepest inside the board
    tip_square: str | None = None                   # square under the tip ("e4")
    attached: bool = False                          # the blob reaches the outer edge of the analysed area (arm)
    motion: int = 0                                 # pixels of the board area that changed since the last frame
    ghost_score: float | None = None                # still "hand": texture match with the background
    fg_mask: np.ndarray | None = field(default=None, repr=False)


def make_kalman(dt: float = 1.0, q: float = config.KALMAN_PROCESS_NOISE,
                r: float = config.KALMAN_MEASUREMENT_NOISE) -> cv2.KalmanFilter:
    """Constant-velocity model. State [x, y, vx, vy], measurement [x, y]."""
    kf = cv2.KalmanFilter(4, 2)
    kf.transitionMatrix = np.array([[1, 0, dt, 0], [0, 1, 0, dt],
                                    [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
    kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * q
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * r
    kf.errorCovPost = np.eye(4, dtype=np.float32) * 100
    return kf


def gray_blur(img: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)


def texture_match(gray: np.ndarray, bg_gray: np.ndarray, region: np.ndarray,
                  win: int = config.GHOST_WINDOW, min_std: float = config.GHOST_MIN_TEXTURE) -> float | None:
    """How much the image inside `region` still looks like the background, whatever the lighting.

    Normalised cross-correlation between `gray` and `bg_gray` in win x win windows (it does not
    change if a window gets brighter or darker), only where the background has texture
    (std >= min_std). Returns the median over the region: ~1 when the board is the same as in the
    background with other light, low when something covers it (a hand). The median also ignores
    a piece moved inside the region. None if there is too little texture to tell.
    """
    x, y, w, h = cv2.boundingRect(region)
    x0, y0 = max(x - win, 0), max(y - win, 0)
    x1, y1 = min(x + w + win, gray.shape[1]), min(y + h + win, gray.shape[0])
    a = gray[y0:y1, x0:x1].astype(np.float32)
    b = bg_gray[y0:y1, x0:x1].astype(np.float32)
    k = (win, win)
    ma, mb = cv2.blur(a, k), cv2.blur(b, k)
    va = cv2.blur(a * a, k) - ma * ma
    vb = cv2.blur(b * b, k) - mb * mb
    cov = cv2.blur(a * b, k) - ma * mb
    sel = (region[y0:y1, x0:x1] > 0) & (vb >= min_std ** 2)
    if np.count_nonzero(sel) < win * win:
        return None
    ncc = cov[sel] / np.sqrt(np.maximum(va[sel] * vb[sel], 1e-6))
    return float(np.median(ncc))


class HandTracker:
    def __init__(self, corners: dict, frame_shape: tuple[int, ...]):
        self._set_geometry(corners, frame_shape)
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config.HAND_OPEN_K,) * 2)
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config.HAND_CLOSE_K,) * 2)
        self.reset()

    def _set_geometry(self, corners: dict, frame_shape: tuple[int, ...]) -> None:
        self.corners = corners
        self.roi = board_mask(corners, frame_shape, margin=config.HAND_BOARD_MARGIN)
        self.inner = board_mask(corners, frame_shape, margin=0.0)
        # Outer edge of the analysed area (also where the image border cuts it): the arm crosses it
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * config.HAND_EDGE_PX + 1,) * 2)
        self.edge = cv2.subtract(self.roi, cv2.erode(self.roi, k, borderType=cv2.BORDER_CONSTANT,
                                                     borderValue=0))
        self.square_area = cv2.countNonZero(self.inner) / 64.0
        self.H_inv = np.linalg.inv(board_to_image_homography(corners))   # image -> board coords
        m = cv2.moments(self.inner, binaryImage=True)
        self.center = np.float32([m["m10"] / m["m00"], m["m01"] / m["m00"]])

    def set_corners(self, corners: dict, frame: np.ndarray) -> None:
        """New corners after the camera or the board moved (main.py refinement).

        The whole image moved, so the background is learnt again from this (still) frame. If a hand
        was being followed, the tracker goes on to "settling": the board is still read once the
        scene is still, so a move during which the board was bumped is not lost.
        """
        self._set_geometry(corners, frame.shape)
        self.relearn(frame)
        self.kf = None
        self.seen = self.missed = self.still = self.stuck = self.away = 0
        self.prev_gray = None
        if self.state != "idle":
            self.state = "settling"

    # --- state -------------------------------------------------------------------
    def reset(self) -> None:
        self.bg = cv2.createBackgroundSubtractorMOG2(history=config.MOG2_HISTORY,
                                                     varThreshold=config.MOG2_VAR_THRESHOLD,
                                                     detectShadows=True)
        self.kf: cv2.KalmanFilter | None = None
        self.state = "idle"
        self.seen = 0          # consecutive frames with hand
        self.missed = 0        # consecutive frames without hand
        self.still = 0         # consecutive still frames while settling
        self.stuck = 0         # consecutive still frames while in "hand"
        self.away = 0          # consecutive still frames in "hand" with only pieces left behind
        self.prev_gray = None
        self.bg_gray = None    # grey background image (cache, only valid while the model is frozen)
        self.warm = config.MOG2_WARMUP_FRAMES

    def relearn(self, frame: np.ndarray) -> None:
        """Re-initialises the background with this frame (after a move, or on demand)."""
        self.bg.apply(frame, learningRate=1.0)
        self.bg_gray = None

    def background_gray(self) -> np.ndarray:
        if self.bg_gray is None:
            self.bg_gray = gray_blur(self.bg.getBackgroundImage())
        return self.bg_gray

    # --- per frame -----------------------------------------------------------------
    def foreground(self, frame: np.ndarray, learning_rate: float) -> np.ndarray:
        fg = self.bg.apply(frame, learningRate=learning_rate)
        fg = np.where(fg == 255, 255, 0).astype(np.uint8)      # 127 = shadow -> background
        fg &= self.roi
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.k_close)
        return fg

    def _square_at(self, pt) -> str | None:
        f, r = cv2.perspectiveTransform(np.float32([[pt]]), self.H_inv)[0, 0]
        if 0 <= f < 8 and 0 <= r < 8:
            return f"{FILES[int(f)]}{int(r) + 1}"
        return None

    def update(self, frame: np.ndarray) -> TrackResult:
        # While nobody touches the board the background keeps adapting slowly (light changes);
        # while the hand is there it is frozen so that a hand held still is not absorbed.
        if self.warm > 0:
            lr = -1                                   # automatic (fast) while warming up
            self.warm -= 1
        else:
            lr = config.MOG2_LEARNING_RATE if self.state == "idle" else 0.0
        fg = self.foreground(frame, lr)
        if lr != 0:
            self.bg_gray = None                       # the background is still learning

        res = TrackResult(state=self.state, fg_mask=fg)
        inside = None                                 # foreground of the hand blob on the board itself
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        big = max(contours, key=cv2.contourArea) if contours else None
        if big is not None and cv2.contourArea(big) >= config.HAND_MIN_AREA:
            # A hand must reach the board itself, not only the margin around it
            reach = np.zeros_like(fg)
            cv2.drawContours(reach, [big], -1, 255, -1)
            if cv2.countNonZero(reach & self.inner) >= config.HAND_MIN_AREA_INSIDE:
                inside = reach & fg & self.inner
                res.detected = True
                res.contour = big
                res.bbox = cv2.boundingRect(big)
                m = cv2.moments(big)
                res.centroid = (m["m10"] / m["m00"], m["m01"] / m["m00"])
                pts = big.reshape(-1, 2).astype(np.float32)
                tip = pts[np.argmin(np.linalg.norm(pts - self.center, axis=1))]
                res.tip = (int(tip[0]), int(tip[1]))
                res.tip_square = self._square_at(tip)
                res.attached = cv2.countNonZero(reach & self.edge) > 0

        self._kalman(res)
        self._state_machine(frame, res, inside)
        res.state = self.state
        return res

    def _kalman(self, res: TrackResult) -> None:
        if res.detected:
            z = np.float32(res.centroid).reshape(2, 1)
            if self.kf is None:
                self.kf = make_kalman()
                self.kf.statePost = np.float32([[z[0, 0]], [z[1, 0]], [0], [0]])
            else:
                self.kf.predict()
                self.kf.correct(z)
        elif self.kf is not None:
            if self.missed < config.HAND_MAX_MISSED:
                self.kf.predict()                      # brief loss: coast on the prediction
            else:
                self.kf = None
        if self.kf is not None:
            s = self.kf.statePost.ravel()
            res.position = (float(s[0]), float(s[1]))
            res.velocity = (float(s[2]), float(s[3]))

    def _left_behind(self, res: TrackResult) -> bool:
        """No hand in this frame, at most the piece(s) it just moved: a blob that does not reach the
        outer edge (a hand comes with its arm) and is not bigger than a few pieces."""
        if not res.detected:
            return True
        return not res.attached and \
            cv2.contourArea(res.contour) <= config.HAND_LEFT_MAX_SQUARES * self.square_area

    def _state_machine(self, frame: np.ndarray, res: TrackResult, inside: np.ndarray | None) -> None:
        gray = gray_blur(frame)
        motion = 0
        if self.prev_gray is not None:
            diff = cv2.absdiff(gray, self.prev_gray)
            motion = cv2.countNonZero((diff > config.SETTLE_DIFF_THRESHOLD).astype(np.uint8) & self.roi)
        self.prev_gray = gray
        res.motion = motion

        if res.detected:
            self.seen += 1
            self.missed = 0
        else:
            self.seen = 0
            self.missed += 1

        if self.state == "idle":
            if self.seen >= config.HAND_ON_FRAMES:
                self.state, res.event, self.stuck, self.away = "hand", "hand_in", 0, 0
        elif self.state == "hand":
            if self.missed >= config.HAND_OFF_FRAMES:
                self.state, res.event, self.still = "settling", "hand_out", 0
            elif motion > config.SETTLE_MAX_MOTION_PX:
                self.stuck = self.away = 0
            else:
                # Nothing moves on the board but there is still a "hand": a real hand held still
                # keeps waiting; a lighting change frozen into the foreground is absorbed.
                self.stuck += 1
                # Only the piece just moved is left (e.g. a king to the next square), not a hand:
                # it becomes background and the move is read after settling.
                self.away = self.away + 1 if self._left_behind(res) else 0
                if self.away >= config.HAND_OFF_FRAMES:
                    self.relearn(frame)
                    self.kf = None
                    self.state, res.event, self.still, self.seen = "settling", "hand_out", 0, 0
                elif self.stuck >= config.HAND_STUCK_FRAMES and inside is not None:
                    res.ghost_score = texture_match(gray, self.background_gray(), inside)
                    if res.ghost_score is not None and res.ghost_score >= config.GHOST_MIN_CORRELATION:
                        self.relearn(frame)
                        self.kf = None
                        self.state, res.event, self.still, self.seen = "settling", "ghost", 0, 0
        elif self.state == "settling":
            if self.seen >= config.HAND_ON_FRAMES:
                self.state, res.event, self.stuck, self.away = "hand", "hand_in", 0, 0
            elif motion <= config.SETTLE_MAX_MOTION_PX:
                self.still += 1
                if self.still >= config.SETTLE_FRAMES:
                    self.state, res.event = "idle", "settled"
                    self.relearn(frame)                # moved pieces become background
                    self.kf = None
            else:
                self.still = 0


def draw_track(img: np.ndarray, res: TrackResult) -> np.ndarray:
    """Overlay of the tracker result (contour, bbox, Kalman position and velocity, tip)."""
    out = img.copy()
    if res.contour is not None:
        cv2.drawContours(out, [res.contour], -1, (255, 0, 255), 2)
        x, y, w, h = res.bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 255, 0), 1)
    if res.centroid is not None:
        cv2.circle(out, tuple(map(int, res.centroid)), 4, (0, 0, 255), -1)          # measured
    if res.position is not None:
        p = tuple(map(int, res.position))
        cv2.circle(out, p, 8, (0, 255, 0), 2)                                       # Kalman
        v = res.velocity
        cv2.arrowedLine(out, p, (int(p[0] + 5 * v[0]), int(p[1] + 5 * v[1])), (0, 255, 0), 2)
    if res.tip is not None:
        cv2.circle(out, res.tip, 6, (0, 255, 255), -1)
        if res.tip_square:
            cv2.putText(out, res.tip_square, (res.tip[0] + 8, res.tip[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return out