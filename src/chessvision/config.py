"""Global system parameters (paths, camera, calibration)."""
from pathlib import Path

# --- Paths ---------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"

CALIB_DIR = DATA_DIR / "calibration"
CALIB_IMAGES_DIR = CALIB_DIR / "images"      # pattern photos (input)
CALIB_CORNERS_DIR = CALIB_DIR / "corners"    # drawn corners (for the report)
CALIB_FILE = CALIB_DIR / "calibration.npz"   # K, dist, RMS (output)

# --- Camera (Camo) -------------------------------------------------------
# Camo shows up in Windows as just another webcam. If the laptop has a
# built-in webcam, it is usually index 0 and Camo is index 1.
# Check it with:  python scripts/calibrate.py probe
CAMERA_INDEX = 1
FRAME_WIDTH = 1280          # resolution selected in the Camo app
FRAME_HEIGHT = 720

# --- Calibration pattern -------------------------------------------------
# Number of INNER corners (columns, rows), not squares.
# The standard OpenCV pattern (10x7 squares) has 9x6 inner corners.
CHESSBOARD_SHAPE = (9, 6)
SQUARE_SIZE_MM = 24.0        # measured side of a square on the PRINTED pattern

# --- Board corners (board/corners.py, board/detect.py) -------------------
# Detected automatically at start-up (no clicks) and refined during the game when the camera or
# the board moves a little. Saved for the scripts and to remember White's side. Not uploaded.
BOARD_CORNERS_FILE = DATA_DIR / "board" / "corners.json"
XCORNER_SIGMA = 2.0           # px: smoothing of the Hessian that finds the grid corners (saddle points)
XCORNER_MIN_SCORE = 0.55      # ring test: 1 = perfect grid corner, straight edge = -0.5, flat = -1
XCORNER_MIN_CONTRAST = 6.0    # grey-level std on the ring below which the point is flat
BOARD_MIN_GRID_POINTS = 12    # grid corners needed to fit the lattice (initial position: ~20-35 of 49)
BOARD_MIN_CONTRAST = 8.0      # light/dark alternation (grey levels) of the 64 squares to accept a board
BOARD_SIDE_MIN_SCORE = 8.0    # CNN evidence needed to decide White's side (initial position ~ 100)
BOARD_DETECT_STABLE_FRAMES = 5    # consecutive frames with the same board before accepting it
BOARD_DETECT_STABLE_PX = 3.0      # max corner difference between those frames
BOARD_DETECT_TIMEOUT = 20.0       # s without a stable board -> click the corners by hand
BOARD_CONFIRM_SECONDS = 2.0       # the detected grid is shown this long before going on
# Live refinement (main.py): only while the scene is still, and always just before reading a move.
BOARD_REFINE_EVERY = 15           # frames between two refinements
BOARD_REFINE_STILL_FRAMES = 5     # still frames with no hand needed before refining
BOARD_REFINE_STUCK_FRAMES = 30    # still frames in the "hand" state (board bumped?) before refining
BOARD_REFINE_MIN_SHIFT = 1.0      # px: smaller corner changes are noise and are ignored
BOARD_REFINE_MAX_SHIFT = 0.4      # squares: search radius; larger movements -> whole-board re-detection
BOARD_REDETECT_AFTER = 2          # failed refinements in a row (still scene) before re-detecting the board
BOARD_REDETECT_MAX_SCALE = 0.2    # automatic re-detection: max relative change of the square size
BOARD_REFINE_MIN_POINTS = 12      # grid corners that must be found to trust a refinement

# --- Hand tracker (tracker/hand.py) ---------------------------------------
# Areas in px at 1280x720 with the overhead stand (a board of ~600 px -> square of ~75 px).
HAND_BOARD_MARGIN = 1.0       # squares added around the board where the arm is also analysed
MOG2_HISTORY = 300
MOG2_VAR_THRESHOLD = 32       # higher = less sensitive (fewer false foreground pixels)
MOG2_LEARNING_RATE = 0.002    # background adaptation while nobody touches the board (light changes)
MOG2_WARMUP_FRAMES = 30       # first frames learn quickly (board must be empty of hands)
HAND_OPEN_K = 5               # morphology kernels (px)
HAND_CLOSE_K = 15
HAND_MIN_AREA = 3000          # largest blob below this is not a hand (a piece is ~1500-3000 px)
HAND_MIN_AREA_INSIDE = 800    # part of it that must be inside the board itself
HAND_EDGE_PX = 6              # outer edge of the analysed area (board + margin): a hand blob crosses it
                              # with its arm; a moved piece left on the board does not
HAND_LEFT_MAX_SQUARES = 3.0   # a still blob that does not reach that edge and is at most this big (in
                              # squares) is the piece the hand just moved (a king to the next square
                              # ~1.5-2), not a hand (a hand alone, without its arm, is ~4 or more)
HAND_ON_FRAMES = 3            # consecutive frames with hand -> "hand_in"
HAND_OFF_FRAMES = 5           # consecutive frames without hand -> "hand_out"
HAND_MAX_MISSED = 5           # frames the Kalman filter coasts without measurements
KALMAN_PROCESS_NOISE = 1.0
KALMAN_MEASUREMENT_NOISE = 25.0   # (px)^2: centroid jitter
SETTLE_DIFF_THRESHOLD = 25    # grey-level change between frames that counts as motion
SETTLE_MAX_MOTION_PX = 300    # moving pixels allowed in a "still" frame
SETTLE_FRAMES = 10            # still frames after the hand leaves -> "settled" (read the board)
# Ghosts: a "hand" that does not move is compared with the background. If the board under it has
# the same texture, only with other light (a shadow that left, camera exposure), it is a lighting
# change frozen into the foreground: the background is re-learnt (as with the B key).
HAND_STUCK_FRAMES = 30        # still frames in "hand" before checking it (~1 s)
GHOST_MIN_CORRELATION = 0.8   # texture match with the background (NCC, 0-1) from which it is a ghost
GHOST_WINDOW = 15             # px, window of the local correlation
GHOST_MIN_TEXTURE = 8         # grey-level std the background needs in a window to compare it

# --- Move detection (moves/detector.py) -----------------------------------
MOVE_DIFF_THRESHOLD = 30          # change in any colour channel (blurred) that counts as a changed pixel
                                  # (not grey: light pieces and light squares have the same grey level)
MOVE_MIN_CHANGED_FRACTION = 0.15  # share of a square's pixels that must change to re-read it
MOVE_AVG_FRAMES = 3               # still frames averaged by the CNN after "settled"

# --- Security: piece recognition with SIFT -------------------------------
SECURITY_DIR = DATA_DIR / "security"          # reference photos: <set>/<piece>/NNN.jpg
SECURITY_REFERENCE_SET = "upright"            # set used as references by the app and scripts/security.py
PIECE_TYPES = ("pawn", "knight", "bishop", "rook", "queen", "king")
SECURITY_ROI = (440, 160, 400, 400)           # (x, y, w, h) in the undistorted frame
SIFT_FEATURES = "silhouette"  # silhouette | texture | raw (see security/piece_matcher.py)
SIFT_RATIO = 0.75            # Lowe's ratio test
SIFT_MIN_MATCHES = 6         # good matches needed before running RANSAC
SIFT_MIN_INLIERS = 6         # RANSAC inliers needed to accept a piece type
SIFT_SCALE_RANGE = (0.5, 2.0)  # plausible query/reference scale (pieces shown at a similar distance)
SIFT_CROP_MARGIN = 32        # px around the silhouette bounding box where SIFT runs
# Colour mask: SIFT only looks at the (light, yellowish) piece, never at the hand or the wall.
# OpenCV HSV ranges: H 0-180, S 0-255, V 0-255. Skin is H 0-10, the light pieces H 18-24.
# Min S = 100: a white wall under warm light reaches H 14-19 / S 48-62, the pieces S 150-180.
PIECE_HSV_LOW = (14, 100, 40)
PIECE_HSV_HIGH = (35, 255, 255)
PIECE_MASK_DILATE = 15       # px added around the piece so that contour keypoints are kept

# --- Security: key decoder (security/decoder.py) --------------------------
SECURITY_KEY = ("knight", "rook", "bishop", "queen")   # secret: 4 distinct piece types, in order
# Presence of a piece = area (px) of its colour mask in the ROI, with hysteresis.
# Smallest piece measured: ~3500 px (pawn); empty ROI: ~0 px.
DECODER_AREA_ON = 2000       # area above which a piece is in front of the camera...
DECODER_ON_FRAMES = 2        # ... for this many consecutive frames
DECODER_AREA_OFF = 1000      # area below which the piece has been removed...
DECODER_OFF_FRAMES = 4       # ... for this many consecutive frames
DECODER_MAX_SHIFT = 15       # px the mask centroid may move between frames; above it the frame does not vote
DECODER_VOTE_FRAMES = 8      # recognised (still) frames needed to decide
DECODER_MIN_FRAMES = 3       # fewer recognised frames than this -> no decision ("show it longer")
DECODER_MAX_TIME = 4.0       # s showing a piece; then decide with the frames collected so far
DECODER_MIN_SHARE = 0.6      # share of the inlier-weighted vote the winner needs
# Fraction of the still frames in which some piece reached SIFT_MIN_INLIERS. Guards against an
# object that only now and then looks like a piece. 0.5 rejected a real rook held in a fist.
DECODER_MIN_RECOGNISED = 0.25
DECODER_IDLE_RESET = 10.0    # s without any piece -> the partially entered key is cleared

# --- Engine (game/engine.py) ----------------------------------------------
# Stockfish is not uploaded: download it from https://stockfishchess.org/download/ (Windows,
# "AVX2" build on any recent CPU) and leave the .exe at this path (or use --engine PATH).
ENGINE_PATH = ROOT_DIR / "engines" / "stockfish.exe"
ENGINE_TIME = 1.0        # s thinking per position (fixed: bar and best move appear once, at the end)
ENGINE_THREADS = 2       # CPU threads for Stockfish (the camera loop and the CNN keep the rest)
ENGINE_HASH_MB = 64
BEST_MOVE_FOR = "both"   # both | white | black | none: side(s) whose best move is shown (arrow + text).
                         # Can be changed live with the A key.