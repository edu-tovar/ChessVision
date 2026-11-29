"""ChessVision: full real-time system with the modules implemented so far.
 
    1. Security   - show the 4 key pieces in the ROI, one at a time (skip with --no-security)
    2. Board      - the corners are detected automatically (board/detect.py: grid corners -> lattice
                    -> 8x8 window; a1 = dark corner on White's side, told by the CNN). No clicks;
                    if the board is not found the corners can still be clicked (or --corners manual)
    3. Live       - hand tracker (MOG2 + Kalman); every time the hand leaves the board and the
                    scene is still ("settled") the move detector (moves/detector.py) re-reads only
                    the squares that changed in the image, applies the piece-count rules and gets
                    the move. The digital board shows the position; the move squares are highlighted.
                    The corners are refined on the grid before each reading and while the board is
                    still, so a small bump of the camera or the board does not break the reading;
                    if the board moved more than that, it is detected again on its own.
    4. Game      - python-chess keeps the game (turn, en passant, check/mate, SAN, move list) and
                    Stockfish analyses every new position for a fixed time in a background process:
                    when it finishes, the eval bar and the best-move arrow are updated.
                    Castling and promotions are not supported (they are reported as illegal).
 
Usage (from the repository root):
    python main.py
    python main.py --no-security            # straight to the board
    python main.py --corners manual         # click the board corners (a1, h1, h8, a8) instead
    python main.py --corners saved          # reuse the corners of the last run (no detection)
    python main.py --scale 0.6              # smaller window
    python main.py --fen initial            # assume the initial position instead of reading it with the CNN
    python main.py --fen "<FEN>"            # start from a given position
    python main.py --turn b                 # Black to move at the start (ignored with a full FEN)
    python main.py --think 2.0              # Stockfish thinks 2 s per position
    python main.py --no-engine              # no analysis
    python main.py --arrows white           # best move only when White is to move (both|white|black|none)
 
Live keys:  C = read the board now | R = re-read the whole position | B = re-learn background |
            M = foreground mask | A = best-move arrows (both/white/black/none) |
            D = detect the board again (moved a lot) | ESC/Q = quit
Board keys: ENTER = accept | F = flip 180 (a1 <-> h8) | R = detect again | M = click | ESC = quit
Security keys: R = reset the key | S = skip | ESC = quit
"""
from __future__ import annotations
 
import argparse
import sys
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
 
import cv2
import numpy as np
 
# So that Python finds src/chessvision wherever it is run from
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from chessvision import config                                          # noqa: E402
from chessvision.board.corners import INITIAL_FEN, draw_grid, get_corners, save_corners  # noqa: E402
from chessvision.board.detect import (corners_array, detect_board, match_names,  # noqa: E402
                                      refine_corners, square_size)
from chessvision.board.geometry import FILES                            # noqa: E402
from chessvision.camera import Undistorter, open_camera, read_image     # noqa: E402
from chessvision.game.display import draw_eval_bar, draw_info_panel     # noqa: E402
from chessvision.game.engine import EngineAnalyzer                      # noqa: E402
from chessvision.game.record import GameRecord                          # noqa: E402
from chessvision.moves.detector import MoveDetector                     # noqa: E402
from chessvision.pieces.classifier import PieceClassifier               # noqa: E402
from chessvision.security import decoder as dec                         # noqa: E402
from chessvision.security.piece_matcher import PieceMatcher             # noqa: E402
from chessvision.tracker.hand import HandTracker, draw_track            # noqa: E402
 
WINDOW = "ChessVision"
SYMBOL = {"empty": "", "white_pawn": "P", "white_knight": "N", "white_bishop": "B",
          "white_rook": "R", "white_queen": "Q", "white_king": "K",
          "black_pawn": "p", "black_knight": "n", "black_bishop": "b",
          "black_rook": "r", "black_queen": "q", "black_king": "k"}
STATE_COLOR = {"idle": (0, 255, 0), "hand": (0, 0, 255), "settling": (0, 200, 255)}
LOW_CONF = 0.6
ARROW_MODES = ("both", "white", "black", "none")

 
# --- Drawing helpers ------------------------------------------------------------------
def put(img, text, org, color=(0, 255, 255), scale=0.7, thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
 
 
def draw_digital_board(pred: dict | None, changed: set[str], size: int, best: str | None = None) -> np.ndarray:
    """Digital board (White at the bottom) with the CNN reading of each square and the best move."""
    m = size // 16                                     # margin for the coordinates
    s = (size - 2 * m) // 8
    img = np.full((size, size, 3), 40, np.uint8)
    for r in range(8):                                 # r = 0 -> rank 8 (top)
        for c in range(8):
            sq = f"{FILES[c]}{8 - r}"
            x, y = m + c * s, m + r * s
            light = (r + c) % 2 == 0
            cv2.rectangle(img, (x, y), (x + s, y + s), (181, 217, 240) if light else (99, 136, 181), -1)
            if sq in changed:
                cv2.rectangle(img, (x + 2, y + 2), (x + s - 2, y + s - 2), (0, 220, 255), 3)
            if pred is None:
                continue
            cls, p = pred[sq]
            if cls == "empty":
                continue
            white = cls.startswith("white")
            cx, cy = x + s // 2, y + s // 2
            cv2.circle(img, (cx, cy), int(s * 0.38), (245, 245, 245) if white else (30, 30, 30), -1)
            cv2.circle(img, (cx, cy), int(s * 0.38), (0, 165, 255) if p < LOW_CONF else (90, 90, 90), 2)
            letter = SYMBOL[cls].upper()
            (tw, th), _ = cv2.getTextSize(letter, cv2.FONT_HERSHEY_SIMPLEX, s / 70, 2)
            cv2.putText(img, letter, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, s / 70,
                        (30, 30, 30) if white else (245, 245, 245), 2, cv2.LINE_AA)
    if best:                                           # engine's best move: arrow from -> to
        (f0, r0), (f1, r1) = (FILES.index(best[0]), int(best[1])), (FILES.index(best[2]), int(best[3]))
        p0 = (m + f0 * s + s // 2, m + (8 - r0) * s + s // 2)
        p1 = (m + f1 * s + s // 2, m + (8 - r1) * s + s // 2)
        cv2.arrowedLine(img, p0, p1, (0, 160, 0), max(3, s // 10), cv2.LINE_AA, tipLength=0.25)
    for i in range(8):
        cv2.putText(img, FILES[i], (m + i * s + s // 2 - 6, size - m // 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.putText(img, str(8 - i), (m // 4, m + i * s + s // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (220, 220, 220), 1, cv2.LINE_AA)
    return img
 
 
def draw_game_panel(pred: dict, changed: set[str], size: int, record: GameRecord,
                    engine: EngineAnalyzer, waiting: bool, arrows: str = "both") -> np.ndarray:
    """[eval bar | digital board + best-move arrow | info]. Only called when something changed."""
    a = engine.latest
    current = a if a is not None and a.fen == record.board.fen() else None   # arrow only if up to date
    side = "white" if record.board.turn else "black"
    if current is not None and arrows not in ("both", side):              # hidden for this side
        current = replace(current, best_uci=None, best_san=None)          # eval is still shown
    board = draw_digital_board(pred, changed, size, current.best_uci if current else None)
    if waiting:                                        # the reading is waiting for the hand to leave
        put(board, "waiting for the hand...", (20, 25), (0, 200, 255), 0.6, 1)
    return np.hstack([draw_eval_bar(a, size), board, draw_info_panel(record, current, engine, size)])

 

class Fps:
    def __init__(self):
        self.prev, self.value = time.perf_counter(), 0.0

    def tick(self) -> float:
        now = time.perf_counter()
        inst = 1.0 / max(now - self.prev, 1e-6)
        self.value = inst if self.value == 0 else 0.9 * self.value + 0.1 * inst
        self.prev = now
        return self.value


# --- 1. Security ------------------------------------------------------------------------
def build_matcher() -> PieceMatcher | None:
    set_dir = config.SECURITY_DIR / config.SECURITY_REFERENCE_SET
    matcher, n = PieceMatcher(), 0
    for label in config.PIECE_TYPES:
        for p in sorted((set_dir / label).glob("*.jpg")):
            img = read_image(p)
            if img is not None:
                matcher.add_reference(label, img, ref_id=n)
                n += 1
    return matcher if n else None


def run_security(cap, undistort, scale: float) -> bool:
    """Returns True when unlocked (or skipped with S), False if the user quits."""
    matcher = build_matcher()
    if matcher is None:
        print("[security] No reference photos in data/security/: security skipped.")
        return True
    decoder = dec.KeyDecoder(matcher)
    x, y, w, h = config.SECURITY_ROI
    fps, event, event_t = Fps(), None, 0.0
    text = {dec.IDLE: "Show a key piece in the box", dec.OBSERVING: "Hold the piece still...",
            dec.WAIT_REMOVAL: "Remove the piece", dec.UNLOCKED: "UNLOCKED"}
    print("[security] Show the 4 key pieces one at a time (R = reset, S = skip, ESC = quit)")

    while True:
        ok, raw = cap.read()
        if not ok:
            return False
        frame = undistort(raw)
        roi = frame[y:y + h, x:x + w]
        new = decoder.update(roi)
        if new is not None:
            event, event_t = new, time.monotonic()
            print(f"[security] {new.kind}: {new.message}")

        view = frame.copy()
        mask = decoder.matcher.piece_mask(roi)
        if mask is not None:
            view[y:y + h, x:x + w][mask == 0] //= 2
        color = {dec.IDLE: (200, 200, 200), dec.OBSERVING: (0, 255, 255),
                 dec.WAIT_REMOVAL: (255, 255, 0), dec.UNLOCKED: (0, 255, 0)}[decoder.state]
        cv2.rectangle(view, (x, y), (x + w, y + h), color, 2)
        if decoder.progress > 0:
            cv2.rectangle(view, (x, y + h + 8), (x + int(w * decoder.progress), y + h + 20), (0, 255, 255), -1)
        put(view, f"SECURITY - {text[decoder.state]}", (15, 35), color, 0.9)
        put(view, f"FPS {fps.tick():.1f}", (15, 70))
        for i in range(4):
            x0 = 15 + i * 150
            filled = i < len(decoder.entries)
            cv2.rectangle(view, (x0, 600), (x0 + 140, 640), (0, 255, 0) if filled else (120, 120, 120), 2)
            put(view, "*" if filled else "?", (x0 + 60, 632), (255, 255, 255), 0.9)   # the key is not shown
        if event is not None and time.monotonic() - event_t < 3.0:
            ok_ev = event.kind in ("accepted", "unlocked")
            put(view, event.message, (15, 690), (0, 255, 0) if ok_ev else (0, 0, 255), 0.8)
        cv2.imshow(WINDOW, cv2.resize(view, None, fx=scale, fy=scale))

        if new is not None and new.kind == "unlocked":
            cv2.waitKey(1000)                          # let the user see it
            return True
        k = cv2.waitKey(1) & 0xFF
        if k in (27, ord("q")):
            return False
        if k == ord("r"):
            decoder.reset()
        if k == ord("s"):
            print("[security] Skipped.")
            return True


# --- 3. Live ------------------------------------------------------------------------------
def run_live(cap, undistort, corners: dict, scale: float, start_fen: str, clf: PieceClassifier,
             white_to_move: bool, engine: EngineAnalyzer, arrows: str = "both") -> None:
    ok, raw = cap.read()
    if not ok:
        return
    frame = undistort(raw)
    tracker = HandTracker(corners, frame.shape)
    detector = MoveDetector(clf, corners)
    recent = deque([frame], maxlen=config.MOVE_AVG_FRAMES)   # last frames, averaged by the CNN
    fps = Fps()
    show_mask, last_event, n = False, "", 0
    h = frame.shape[0]
 
    def start_position(frames) -> None:
        if start_fen == "read":                        # CNN + rules on the 64 squares
            detector.reset(frames[-1], detector.read_position(list(frames)))
        else:
            detector.reset(frames[-1], INITIAL_FEN if start_fen == "initial" else start_fen)
 
    def as_pred(conf: dict[str, float] | None = None) -> dict:
        """Detector position in the format of draw_digital_board."""
        conf = conf or {}
        return {sq: (c, conf.get(sq, 1.0)) for sq, c in detector.position.items()}

    # Board corners during the game: refined on the grid when the camera or the board moves a little
    still_frames, last_refine, grid_lost = 0, -config.BOARD_REFINE_EVERY, 0
    grid_msg, grid_t = "", 0.0

    def move_board(new: dict, transform: np.ndarray, img: np.ndarray, why: str) -> None:
        """New corners: tracker masks + background, detector masks + reference frame, saved file."""
        nonlocal corners, grid_msg, grid_t
        corners = new
        tracker.set_corners(new, img)
        detector.set_corners(new, transform)
        save_corners(new, (img.shape[1], img.shape[0]))
        grid_msg, grid_t = f"grid {why}", time.monotonic()
        print(f"[board] corners {why}")

    def redetect(img: np.ndarray, auto: bool) -> bool:
        """Whole-board detection again (board moved too much to refine), keeping the names a1..a8.

        Automatic (the grid was lost while the scene is still): only accepted if the squares keep
        about the same size, so it does not jump to another checker pattern in view.
        """
        nonlocal grid_lost, grid_msg, grid_t
        det = detect_board(img)
        if det is None:
            if not auto:
                grid_msg, grid_t = "board not found (whole board in view, no hands)", time.monotonic()
            return False
        new = match_names(det.corners, corners)                     # same a1 as before
        ratio = square_size(new) / square_size(corners)
        if auto and abs(np.log(ratio)) > config.BOARD_REDETECT_MAX_SCALE:
            print(f"[board] re-detected board ignored: squares x{ratio:.2f} the size of the current ones")
            return False
        T = cv2.getPerspectiveTransform(np.float32(corners_array(corners)), np.float32(corners_array(new)))
        how = "re-detected automatically" if auto else "re-detected"
        move_board(new, T, img, f"{how} ({det.n_inner}/49 grid corners)")
        grid_lost = 0
        return True

    while len(recent) < config.MOVE_AVG_FRAMES:        # a few frames for the initial reading
        ok, raw = cap.read()
        if not ok:
            return
        recent.append(undistort(raw))
    start_position(recent)
    pred, changed, cnn_ms = as_pred(), set(), 0.0
    full_fen = len(start_fen.split()) >= 2             # a full FEN brings its own side to move
    record = GameRecord(start_fen if full_fen else detector.position, white_to_move)
    engine.submit(record.board)
    panel, panel_key = None, None
    last_msg, msg_color = "", (255, 255, 255)
    print(f"[game] start: {record.board.fen()}")
    print("[live] C = read now, R = re-read position, B = re-learn background, M = mask, "
          "A = arrows, D = detect the board again, ESC = quit")
 
    while True:
        ok, raw = cap.read()
        if not ok:
            break
        frame = undistort(raw)
        recent.append(frame)
        n += 1
        res = tracker.update(frame)
        still_frames = still_frames + 1 if res.motion <= config.SETTLE_MAX_MOTION_PX else 0

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("m"):
            show_mask = not show_mask
        if key == ord("b"):
            tracker.relearn(frame)
        if key == ord("a"):                            # best move shown for: both -> white -> black -> none
            arrows = ARROW_MODES[(ARROW_MODES.index(arrows) + 1) % len(ARROW_MODES)]
            last_msg, msg_color = f"best move: {arrows}", (0, 255, 255)
            print(f"[game] best move shown for: {arrows}")
        if key == ord("r"):                            # resynchronise: whole position from the CNN + rules
            detector.reset(frame, detector.read_position(list(recent)))
            record.resync(detector.position, flip_turn=False, note="position re-read")
            engine.submit(record.board)
            pred, changed = as_pred(), set()
            last_msg, msg_color = "position re-read", (0, 255, 255)
            print(f"[game] re-read: {record.board.fen()}")
        if res.event:
            last_event = res.event
        if res.event == "ghost":
            print(f"[tracker] still blob, board texture unchanged (match {res.ghost_score:.2f}): "
                  "lighting change, background re-learnt")
        if key == ord("d"):                            # detect the board again by hand
            redetect(frame, auto=False)
        # Refine the corners just before every reading, and from time to time while the board is still
        # (also when a still "hand" does not go away: the board may have been bumped, and the tracker
        # sees the whole moved board as foreground)
        due = n - last_refine >= config.BOARD_REFINE_EVERY and (
            (res.state == "idle" and still_frames >= config.BOARD_REFINE_STILL_FRAMES) or
            (res.state == "hand" and still_frames >= config.BOARD_REFINE_STUCK_FRAMES))
        if res.event == "settled" or key == ord("c") or due:
            last_refine = n
            ref = refine_corners(frame, corners)
            grid_lost = 0 if ref is not None else grid_lost + 1
            if ref is not None and ref.shift >= config.BOARD_REFINE_MIN_SHIFT:
                move_board(ref.corners, ref.transform, frame,
                           f"refined: moved {ref.shift:.1f} px ({ref.points} grid corners, rms {ref.rms:.2f} px)")
            elif ref is None and grid_lost >= config.BOARD_REDETECT_AFTER and \
                    still_frames >= config.BOARD_REFINE_STILL_FRAMES:
                # Grid not where expected several times with nothing moving: the board moved more
                # than the refinement follows (> BOARD_REFINE_MAX_SHIFT squares). Find it again.
                redetect(frame, auto=True)
        if res.event == "settled" or key == ord("c"):
            t0 = time.perf_counter()
            mv = detector.update(list(recent))
            cnn_ms = (time.perf_counter() - t0) * 1000
            if mv.ok and mv.move:
                changed = {sq for sq, _, _ in mv.changes}
                pred = as_pred({sq: mv.confidence for sq in changed})
                push = record.push(mv.move)
                if push.legal:
                    last_msg = f"{record.last_move_text()}  (conf {mv.confidence:.2f})"
                    msg_color = (0, 165, 255) if mv.confidence < LOW_CONF or mv.overridden else (0, 255, 0)
                else:                                  # provisional: accept what the camera sees
                    record.resync(detector.position, note=f"illegal {mv.move}: {push.reason}")
                    last_msg, msg_color = f"ILLEGAL {mv.move}: {push.reason}", (0, 0, 255)
                engine.submit(record.board)
                print(f"[move] {last_msg}   {record.board.fen()}   ({cnn_ms:.0f} ms)")
                unseen = [sq for sq in mv.missed_squares if sq in changed]
                if unseen:
                    print(f"[move]   not seen in the image difference, read by the CNN: {', '.join(unseen)}")
                for sq, (cnn, rule) in mv.overridden.items():
                    print(f"[move]   rules changed {sq}: CNN {cnn} -> {rule}")
            elif mv.ok:
                changed = set()
                last_msg, msg_color = "no change", (200, 200, 200)
                if mv.missed_squares:
                    print(f"[move] no change, but the whole-board CNN reading differs on: "
                          f"{', '.join(mv.missed_squares)} (R = re-read the position)")
            else:
                changed = set(mv.changed_squares) | set(mv.missed_squares)
                last_msg, msg_color = f"unclear: {mv.reason}", (0, 0, 255)
                print(f"[move] not committed: {mv.reason}   changed in image: {', '.join(mv.changed_squares)}"
                      + (f"   CNN differs on: {', '.join(mv.missed_squares)}" if mv.missed_squares else ""))
                for sq, (cnn, rule) in mv.overridden.items():
                    print(f"[move]   rules changed {sq}: CNN {cnn} -> {rule}")
 
        view = draw_track(draw_grid(frame, corners, labels=False), res)
        if show_mask:
            sel = res.fg_mask > 0
            view[sel] = (0.5 * view[sel] + (0, 0, 127)).astype(np.uint8)
        put(view, f"FPS {fps.tick():.1f}", (15, 35))
        put(view, f"hand: {res.state}", (15, 70), STATE_COLOR[res.state])
        if res.tip_square and res.state == "hand":
            still = f"   (still, texture match {res.ghost_score:.2f})" if res.ghost_score is not None else ""
            put(view, f"over {res.tip_square}{still}", (15, 105), (0, 255, 255))
        if last_msg:
            put(view, last_msg, (15, 140), msg_color)
        if grid_lost > config.BOARD_REDETECT_AFTER:     # not refined and not re-detected either
            put(view, "board grid lost, not re-detected (whole board in view?): D = try again", (15, h - 50),
                (0, 0, 255), 0.6, 1)
        elif grid_msg and time.monotonic() - grid_t < 4.0:
            put(view, grid_msg, (15, h - 50), (0, 255, 255), 0.6, 1)
        put(view, f"last event: {last_event}   |   move read {cnn_ms:.0f} ms   |   moves: {len(record.history)}",
            (15, h - 20), (255, 255, 255), 0.6, 1)
 
        # The game panel is rebuilt only when its content changes, not every frame
        waiting = res.state != "idle"
        key_panel = (record.version, frozenset(changed), engine.latest, engine.thinking, waiting, arrows)
        if key_panel != panel_key:
            panel, panel_key = draw_game_panel(pred, changed, h, record, engine, waiting, arrows), key_panel
        out = np.hstack([view, panel])
        cv2.imshow(WINDOW, cv2.resize(out, None, fx=scale, fy=scale) if scale != 1 else out)

 
# --- main ---------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-security", action="store_true", help="skip the security step")
    ap.add_argument("--corners", choices=("auto", "manual", "saved"), default="auto",
                    help="board corners: auto = detect them (default), manual = click a1, h1, h8, a8, "
                         "saved = reuse the last ones")
    ap.add_argument("--scale", type=float, default=0.75, help="window scale (default 0.75)")
    ap.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    ap.add_argument("--fen", default="read",
                    help='start position: "read" = CNN + rules (default), "initial", or a FEN')
    ap.add_argument("--turn", choices=("w", "b"), default="w",
                    help="side to move at the start (ignored with a full FEN)")
    ap.add_argument("--engine", default=str(config.ENGINE_PATH), help="path to the Stockfish executable")
    ap.add_argument("--think", type=float, default=config.ENGINE_TIME, help="engine seconds per position")
    ap.add_argument("--no-engine", action="store_true", help="no Stockfish analysis")
    ap.add_argument("--arrows", choices=ARROW_MODES, default=config.BEST_MOVE_FOR,
                    help="side(s) whose best move is shown: both, white, black or none")
    args = ap.parse_args()
 
    cap = open_camera(args.camera)
    undistort = Undistorter.from_file()
    engine = EngineAnalyzer(None if args.no_engine else args.engine, args.think)   # loads while idle
    try:
        if not args.no_security and not run_security(cap, undistort, args.scale):
            return
        cv2.destroyAllWindows()
        clf = PieceClassifier()                        # also tells White's side of the detected board
        corners = get_corners(cap, undistort, mode=args.corners, classifier=clf)
        if corners is None:
            print("No board corners: quitting.")
            return
        run_live(cap, undistort, corners, args.scale, args.fen, clf, args.turn == "w", engine, args.arrows)
    finally:
        engine.close()
        cap.release()
        cv2.destroyAllWindows()
 
 
if __name__ == "__main__":
    main()