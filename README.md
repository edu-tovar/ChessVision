# ChessVision

Real-time digitisation of a chess game played on a physical board, using a single overhead camera, classical computer vision and a small CNN.

```
camera ─► undistort ─► security (4-piece key, SIFT)
                          │
                          ▼
                    board detection (X-corners → lattice → 8x8 window)
                          │
                          ▼
   ┌──────────── live loop ───────────────────────────────────────┐
   │ hand tracker (MOG2 + Kalman) ── "settled" ──► move detector  │
   │ corner refinement (grid)                     (image diff +   │
   │                                               CNN + rules)   │
   │                                                    │         │
   │                       python-chess game record ◄───┘         │
   │                       Stockfish (background) ─► eval + arrow │
   └──────────────────────────────────────────────────────────────┘
```

## Installation

Python ≥ 3.10. From the repository root:

```bash
pip install -e .                          # runtime: opencv-python, numpy, python-chess, scipy
pip install -r training/requirements.txt  # only to train the CNN (PyTorch, torchvision, onnx...)
```

The editable install (`-e`) is needed by `scripts/test_photos.py` and the `training/` scripts, which import `chessvision` directly.

**Stockfish** is not included: download it from <https://stockfishchess.org/download/> and leave the executable at `engines/stockfish.exe` (or pass `--engine PATH`). Without it the game runs without analysis.

## Quick start

```bash
python scripts/calibrate.py probe        # once: find the camera index -> config.CAMERA_INDEX
python scripts/calibrate.py capture      # once per camera / resolution
python scripts/calibrate.py calibrate
python main.py                           # security -> board detection -> live game
```

### `main.py` options

| Option | Default | Description |
|---|---|---|
| `--no-security` | off | Skip the 4-piece key |
| `--corners auto\|manual\|saved` | `auto` | Detect the board, click a1, h1, h8, a8, or reuse `data/board/corners.json` |
| `--fen read\|initial\|"<FEN>"` | `read` | Start position: read by the CNN, the initial position, or a given FEN |
| `--turn w\|b` | `w` | Side to move at the start (ignored with a full FEN) |
| `--engine PATH` | `engines/stockfish.exe` | Stockfish executable |
| `--think S` | `1.0` | Seconds Stockfish thinks per position |
| `--no-engine` | off | No analysis |
| `--arrows both\|white\|black\|none` | `both` | Side(s) whose best move is shown |
| `--scale F` | `0.75` | Window scale |
| `--camera N` | `config.CAMERA_INDEX` | Camera index |

### Keys

| Phase | Keys |
|---|---|
| Security | R = reset the key, S = skip, ESC = quit |
| Board | ENTER = accept, F = flip 180° (a1 ↔ h8), R = detect again, M = click the corners, ESC = quit |
| Live | C = read the board now, R = re-read the whole position, B = re-learn background, M = foreground mask, A = cycle best-move arrows, D = detect the board again, ESC/Q = quit |

## Repository layout

| Path | Content |
|---|---|
| `main.py` | Full system |
| `src/chessvision/config.py` | Every parameter (paths, camera, thresholds) |
| `src/chessvision/camera.py` | Camera, calibration I/O, `Undistorter` |
| `src/chessvision/security/` | SIFT piece matcher and key decoder |
| `src/chessvision/board/` | Board detection, corner refinement, square geometry |
| `src/chessvision/tracker/` | Hand tracker |
| `src/chessvision/pieces/` | CNN piece classifier (ONNX through `cv2.dnn`) |
| `src/chessvision/moves/` | Move detector and piece-count constraints |
| `src/chessvision/game/` | Game record, Stockfish analyser, side panel |
| `scripts/` | Stand-alone tools per module (calibration, security, board, tracker, photos, video) |
| `training/` | CNN training pipeline |
| `models/pieces.onnx`, `models/pieces.json` | Trained classifier and its preprocessing metadata |
| `data/calibration/calibration.npz` | Example calibration (iPhone 12 through Camo, 1280x720) |
| `data/security/upright*/` | Security reference and test photos |

Everything else under `data/` (corners, datasets, crops, videos) is generated locally and not uploaded.

## Camera calibration

Offline calibration (Zhang's method) of the camera. The repo shows an example of calibration parameters obtained with the images of an iPhone 12 streamed to the PC with **Camo**. It is run once, before the system; at runtime every frame is undistorted with precomputed maps.

### Files involved

| File | Role |
|---|---|
| `src/chessvision/config.py` | Parameters: camera index, resolution, pattern shape, square size, paths |
| `scripts/calibrate.py` | Command-line tool: find the camera index, capture photos, calibrate |
| `src/chessvision/camera.py` | Utils needed: `open_camera()`, save/load calibration, `Undistorter` (runtime correction) |

### Workflow

| Step | Command | Result |
|---|---|---|
| 1. Find the camera | `python scripts/calibrate.py probe` | Lists available camera indices → set `CAMERA_INDEX` in `config.py` |
| 2. Capture photos | `python scripts/calibrate.py capture` | ~20 photos in `data/calibration/images/` (SPACE = save, Q/ESC = quit) |
| 3. Calibrate | `python scripts/calibrate.py calibrate` | `data/calibration/calibration.npz` (K, dist, RMS) + `corners/` + `undistort_example.jpg` |

### Options

| Option | Commands | Default | Description |
|---|---|---|---|
| `--images DIR` | `capture`, `calibrate` | `data/calibration/images` | Folder with the pattern photos |
| `--pattern CxR` | `capture`, `calibrate` | `9x6` | Inner corners (columns x rows), not squares, of the pattern |
| `--camera N` | `capture` | `1` | Camera index |
| `--width W` / `--height H` | `capture` | `1280` / `720` | Capture resolution (must match runtime) |
| `--square MM` | `calibrate` | `24.0` | Side of a printed square in mm |
| `--output FILE` | `calibrate` | `data/calibration/calibration.npz` | Output file |
| `--fix-k3` | `calibrate` | off | Fix k3 = 0 (if k3 blows up / edges fold) |

Defaults come from `config.py`.

> The calibration is only valid for the same lens, resolution, zoom and focus used during capture.

## Security system

The user unlocks the system by showing 4 distinct real chess pieces, one by one and in order, inside a fixed ROI.

- **Piece recognition (per frame).** Each piece type is recognised with **SIFT on the silhouette of the piece**: colour mask (HSV) → SIFT on the binary mask → brute-force matching + Lowe's ratio test (one-to-one) → RANSAC similarity with a scale check → vote per type. On an independent test set captured in another session it reaches **100 % accuracy with 0 % false positives** (~50 ms per frame).
- **Key decoder (over time).** A single frame can be wrong, so each piece is decided over several frames: presence by the area of the colour mask (with hysteresis), frames where the piece moves do not vote, and each still frame adds the inliers of its winning type. The piece is accepted if the winner gets ≥ 60 % of the votes in ≥ 8 recognised frames (or what was collected in 4 s). It must be removed before the next one; after 4 pieces the sequence is compared with the key.

### Why there are photos in the repo

There is no trained model for this module: **the reference photos are the model**. At start-up every photo in `data/security/upright/` is loaded and its SIFT features become the references the shown piece is matched against (without them the security step is skipped). `data/security/upright_test/` is an independent test set captured in another session; it is only used by `security.py evaluate --test` and is where the accuracy above comes from. The `none/` folders hold empty-ROI photos (objects that pass the colour mask) to measure false positives.

### Files involved

| File | Role |
|---|---|
| `src/chessvision/config.py` | Parameters: ROI, reference set, HSV range of the pieces, SIFT thresholds, key and decoder thresholds |
| `src/chessvision/security/piece_matcher.py` | `PieceMatcher`: SIFT features, references, matching and per-frame decision |
| `src/chessvision/security/decoder.py` | `KeyDecoder`: state machine that turns per-frame recognitions into the 4-piece key |
| `scripts/security.py` | Command-line tool: capture reference photos, evaluate, live test, unlock |
| `data/security/<set>/<piece>/NNN.jpg` | Photo sets (ROI crops) |

### Workflow

Run from the repository root. Show each piece **upright, centred in the ROI and held by its base**.

| Step | Command | Result |
|---|---|---|
| 1. Capture references | `python scripts/security.py capture` | 15–20 photos per piece in `data/security/upright/` (P N B R Q K = piece, X = no piece, ESC = quit) |
| 2. Capture a test set (another day / light) | `python scripts/security.py capture --set upright_test` | 8–10 photos per piece + 5–8 of objects that pass the colour mask (X) |
| 3. Evaluate | `python scripts/security.py evaluate --test upright_test` | Accuracy, false positives on empty ROI, threshold sweep, confusion matrix |
| 4. Live test | `python scripts/security.py live` | Per-frame recognised piece, votes and FPS on the camera stream |
| 5. Unlock | `python scripts/security.py unlock` | Full system: show the 4 key pieces (`SECURITY_KEY`), one at a time, removing each one (R = reset, ESC = quit) |

Without `--test`, `evaluate` runs leave-one-out on the reference set (optimistic: consecutive photos are very similar).

### Options

| Option | Commands | Default | Description |
|---|---|---|---|
| `--set NAME` | all | `upright` | Photo set (subfolder of `data/security`); the reference set for `evaluate` / `live` / `unlock` |
| `--test NAME` | `evaluate` | none (leave-one-out) | Independent test set |
| `--key A,B,C,D` | `unlock` | `knight,rook,bishop,queen` | Key: 4 distinct piece types, in order |
| `--features MODE` | all | `silhouette` | What SIFT looks at: `silhouette` (binary mask), `texture` (grey image inside the mask), `raw` (whole ROI) |

Defaults come from `config.py`.

> The colour mask is tuned for light (yellow) pieces. If the hand or the wall appear lit in the `capture` window, adjust `PIECE_HSV_LOW` / `PIECE_HSV_HIGH`.

## Board detection

The 4 corners of the board are found automatically every time `main.py` starts: no clicks. During the game they are refined, so a small bump of the camera or the board does not break the move reading.

- **Detection (start-up).** X-corners of the 8x8 grid (saddle points of the image + a ring test: 4 alternating light/dark sectors) → they are grown into a lattice and a homography is fitted (RANSAC + trimmed least squares) → the 8x8 window of the board is the one that contains every X-corner and whose 64 squares alternate light/dark best (sampled near the corners of each square, where pieces do not stand). Pieces hide part of the grid: in the initial position ~30 of the 49 inner corners are enough. a1 is the dark corner on White's side: the side is read with the CNN (white pieces on the low ranks); if there are no pieces to tell, the side of the last saved corners is used. The board is accepted after 5 consecutive frames with the same corners and the grid is shown for 2 s.
- **Refinement (live).** Just before every move reading, and every 15 frames while the board is still, the 49 inner grid corners are predicted with the current corners and matched with the X-corners found near them (up to 0.4 squares away) → homography (or affine change if only a band of the grid is visible). If the corners moved ≥ 1 px they are updated, together with the hand-tracker background and the reference frame of the move detector (warped with the same transform, so the image difference does not see every square as changed). A movement of ~1 square is rejected (the grid is periodic; the board border tells them apart). When the refinement fails twice in a row with the scene still (the board moved more than 0.4 squares), the whole board is detected again, keeping the names a1..a8 and accepted only if the squares keep about the same size (±20 %). D does the same by hand.
- On synthetic overhead frames (initial position with leaning pieces and shadows, rotations, perspective, dim light, a hand, a calibration sheet next to the board) the corners are found with < 1 px error in ~20 ms; a refinement takes ~9 ms and its noise on a still board stays < 0.6 px.

### Files involved

| File | Role |
|---|---|
| `src/chessvision/board/detect.py` | `detect_board()`, `name_corners()` (a1 / White's side), `refine_corners()` |
| `src/chessvision/board/corners.py` | Live start-up window (automatic, or clicking as fallback), save/load, grid/square/mask helpers |
| `src/chessvision/board/geometry.py` | Warp to a top view and crop of the 64 squares (shared by training and the app) |
| `src/chessvision/config.py` | `XCORNER_*`, `BOARD_*` (detection and refinement thresholds) |
| `scripts/board.py` | `setup` (detect + save), `live` (CNN per square), `detect` (detection on photos, error vs clicked corners) |

### Workflow

| Command | Result |
|---|---|
| `python main.py` | Detects the board, then the live game (refinement on its own; D = detect again) |
| `python main.py --corners manual` | Click a1, h1, h8, a8 instead |
| `python main.py --corners saved` | Reuse `data/board/corners.json` without detecting |
| `python scripts/board.py live --fen "<FEN>"` | Grid + CNN reading per square, counting the squares that match the FEN |
| `python scripts/board.py detect photos/` | Detection on photos; with `<photo>.corners.json` (from `test_photos.py`) prints the error in px |

If no board is found in 20 s the clicking window opens.

> Keep the whole board in view and the hands out of it while it is detected. The image must not be mirrored (Camo's mirror option off): a1 → h1 → h8 → a8 is assumed to run counterclockwise.

## Hand tracker

Tells the system **when** to read the board: after a hand has touched it and the scene is still again.

- **Detection.** MOG2 background subtraction (shadows discarded) restricted to the board plus a 1-square margin → opening/closing → largest contour. It is a hand if it is ≥ 3000 px and at least 800 px of it are on the board itself. Its centroid is followed by a constant-velocity **Kalman filter** (it coasts up to 5 frames when the hand is briefly lost); the contour point deepest inside the board gives the square under the fingertip.
- **States.** `idle` → (`hand_in` after 3 frames) → `hand` → (`hand_out` after 5 frames without hand) → `settling` → (`settled` after 10 still frames) → `idle`. On `settled` the background is re-learnt, so the moved pieces become background.
- **Background.** It adapts slowly while idle (light changes) and is frozen while a hand is on the board, so a hand held still is not absorbed.
- **Pieces left behind.** A tall piece moved to the next square can leave a single blob as big as a hand. A still blob that does not cross the outer edge of the analysed area (a hand comes with its arm) and is ≤ 3 squares in size is taken as the moved piece: the tracker goes on to `settling`.
- **Ghosts.** A "hand" that does not move for ~1 s is compared with the background by local normalised cross-correlation. If the board under it has the same texture with other light (a shadow that left, an exposure change), it is a lighting change: the background is re-learnt (`ghost`).

| File | Role |
|---|---|
| `src/chessvision/tracker/hand.py` | `HandTracker`, `texture_match()`, `draw_track()` |
| `scripts/tracker.py` | `live` (camera or `--video`), `record` (undistorted test videos) |

```bash
python scripts/tracker.py live                    # contour, Kalman, tip square, state, FPS
python scripts/tracker.py live --video test.mp4   # same on a recorded (undistorted) video
python scripts/tracker.py record test.mp4         # record a test video
```

## Piece classifier (CNN)

A **MobileNetV3-small** classifies each square into 13 classes (`empty` + 6 white + 6 black pieces). It runs on `cv2.dnn` from `models/pieces.onnx`, so PyTorch is not needed at runtime.

- **Input.** The board is warped to a top view at 64 px per square with the side nearest the camera at the bottom; each crop is 64 x 128 px: the square plus the square behind it, where the top of a tall piece falls in an oblique view. BGR → RGB, ImageNet normalisation (all read from `models/pieces.json`, written by the export).
- **Accuracy.** 99.7 % on validation (balanced 99.0 %), as stored in `models/pieces.json`.
- The same CNN also decides White's side when the board is detected.

| File | Role |
|---|---|
| `src/chessvision/pieces/classifier.py` | `PieceClassifier`: preprocessing, `board_probs()`, `classify_board()` |
| `scripts/test_photos.py` | Click the corners of loose photos, classify the 64 squares, compare with a FEN |

## Move detection

On every `settled` event (or the C key):

1. **Image difference in colour** against the last accepted board: a square is re-read if ≥ 15 % of its pixels changed > 30 levels in any of B, G, R. Grey is not enough: the light pieces and the light squares have almost the same grey level.
2. **CNN** probabilities averaged over the last 3 still frames.
3. **Piece-count rules** (`constraints.solve`): the most probable position with 1 king, ≤ 1 queen, ≤ 2 rooks / knights, 1 bishop per square colour, ≤ 8 pawns per side and no pawns on ranks 1/8, solved as an assignment problem (Hungarian algorithm). The unchanged squares are fixed to their previous class, so the CNN only decides what changed.
4. **Move** from the difference between the old and new position: 1 emptied + 1 filled = move or capture, 2 + 2 = castling, 2 emptied + 1 filled = en passant; anything else is "unclear" and not committed.
5. **Safety net.** If no move is found and the whole-board CNN reading disagrees with the stored position on squares the image difference missed, those squares are freed and the move is read again.

An uncommitted reading keeps the reference frame, so the next one can still recover the move. R re-reads the whole position from scratch.

| File | Role |
|---|---|
| `src/chessvision/moves/detector.py` | `MoveDetector`: image difference, CNN, interpretation |
| `src/chessvision/moves/constraints.py` | `solve()` (assignment with piece counts), `violations()` |

## Game and engine

- **Game record** (`game/record.py`): python-chess turns the detected move (`e2e4`) into a real move: side to move, en passant, check/mate, SAN and the move list. An illegal move is reported with its reason and the board is resynchronised with what the camera sees.
- **Engine** (`game/engine.py`): Stockfish runs in a background thread with a fixed time per position (1 s, 2 threads, 64 MB hash). The camera loop never waits; only the newest position is analysed. When it finishes, the eval bar (expected score for White) and the best-move arrow are updated.
- **Panel** (`game/display.py`): eval bar | digital board with the last move and the arrow | evaluation, status and move list. It is only redrawn when something changes.

```bash
python scripts/run_video.py data/videos/game1.mp4 --fen initial   # full live system on a recorded, undistorted video
```

## Training

The CNN is trained in two steps: on the public **ChessReD2K** dataset and then fine-tuned on overhead photos of our own board. Run from the repository root (needs `pip install -e .` and `training/requirements.txt`).

| Step | Command | Result |
|---|---|---|
| 1. Download ChessReD | `python training/download_chessred.py` | `data/chessred/` (annotations + images, MD5 checked) |
| 2. Crops | `python training/prepare_data.py` | `data/pieces/{train,val,test}/<class>/`: official split by game, oblique photos (perspective ratio < 0.75) discarded, 30 % of empty squares kept in train |
| 3. Train | `python training/training.py` | `models/pieces_best.pt`: phase 1 head only (5 epochs, lr 1e-3), phase 2 whole network (≤ 30 epochs, lr 1e-4, early stopping), balanced sampler, label smoothing 0.1 |
| 4. Own photos | `python scripts/test_photos.py data/cenital_photos/` + a CSV `photo,fen` | `<photo>.corners.json` for each photo |
| 5. Own crops | `python training/prepare_own.py` | `data/pieces_cenital/` split by photo; the test split is copied to `data/real_test/` |
| 6. Fine-tune | `python training/finetune.py` | Each batch 70 % own crops + 30 % ChessReD (so it does not forget); the ChessReD model is kept as `models/pieces_chessred.pt` |
| 7. Evaluate | `python training/evaluate.py [--real]` | Per-class report, confusion matrix, errors; on ChessReD also per-board accuracy |
| 8. Export | `python training/export_onnx.py` | `models/pieces.onnx` + `pieces.json`, checked against PyTorch with `cv2.dnn` |

Other architectures can be compared with `--model efficientnet_b0 | resnet18 | simple_cnn`.

> ChessReD is licensed CC BY-NC-SA 4.0 (Masouris, 2023).

## Limitations

- **No castling or promotions.** The board never has castling rights and promotions are excluded from the engine's candidate moves; both come back as illegal moves (reported, then resynchronised).
- Illegal moves are accepted as seen by the camera, not undone.
- The camera must be overhead and the image not mirrored; the security colour mask and the CNN fine-tuning are specific to our light (yellow) and dark pieces.
- Tested on Windows with Camo (DirectShow backend).

## License

MIT (see `LICENSE`).