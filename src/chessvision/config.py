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

# --- Board corners (board/corners.py) ------------------------------------
# Clicked once in the order a1, h1, h8, a8 (fixed stand) and reused. Not uploaded: it depends on the set-up.
BOARD_CORNERS_FILE = DATA_DIR / "board" / "corners.json"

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
HAND_ON_FRAMES = 3            # consecutive frames with hand -> "hand_in"
HAND_OFF_FRAMES = 5           # consecutive frames without hand -> "hand_out"
HAND_MAX_MISSED = 5           # frames the Kalman filter coasts without measurements
KALMAN_PROCESS_NOISE = 1.0
KALMAN_MEASUREMENT_NOISE = 25.0   # (px)^2: centroid jitter
SETTLE_DIFF_THRESHOLD = 25    # grey-level change between frames that counts as motion
SETTLE_MAX_MOTION_PX = 300    # moving pixels allowed in a "still" frame
SETTLE_FRAMES = 10            # still frames after the hand leaves -> "settled" (read the board)

# --- Move detection (moves/detector.py) -----------------------------------
MOVE_DIFF_THRESHOLD = 30          # grey-level change (blurred) that counts as a changed pixel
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