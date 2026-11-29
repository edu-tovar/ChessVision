"""Run the full live system (main.run_live) on a recorded, already undistorted video.

Usage (from the repository root):
    python scripts/run_video.py data/videos/partida1.mp4
    python scripts/run_video.py data/videos/partida1.mp4 --fen read --arrows white
"""
import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import main                                                  # noqa: E402
from chessvision import config                               # noqa: E402
from chessvision.board.corners import load_corners           # noqa: E402
from chessvision.game.engine import EngineAnalyzer           # noqa: E402
from chessvision.pieces.classifier import PieceClassifier    # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("video", type=Path)
ap.add_argument("--fen", default="initial", help='"initial", "read" (CNN) or a FEN')
ap.add_argument("--arrows", default="both", choices=main.ARROW_MODES)
ap.add_argument("--scale", type=float, default=0.6)
ap.add_argument("--think", type=float, default=config.ENGINE_TIME)
args = ap.parse_args()

corners = load_corners(config.BOARD_CORNERS_FILE)
if corners is None:
    sys.exit("No data/board/corners.json: mark the corners first.")
cap = cv2.VideoCapture(str(args.video))
if not cap.isOpened():
    sys.exit(f"Cannot open {args.video}")
engine = EngineAnalyzer(think_time=args.think)
try:
    # The video is already undistorted -> identity instead of the Undistorter
    main.run_live(cap, lambda f: f, corners, args.scale, args.fen, PieceClassifier(),
                  white_to_move=True, engine=engine, arrows=args.arrows)
    print("End of video: press any key in the window to close it.")
    cv2.waitKey(0)
finally:
    engine.close()
    cap.release()
    cv2.destroyAllWindows()