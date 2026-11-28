"""Stockfish in a background thread: fixed thinking time, one result per position.

The camera loop never waits for the engine:
    analyzer.submit(board)    # after each committed move (returns at once)
    analyzer.latest           # read when drawing; None until the first result
Stockfish is a separate process (its own CPU cores) and the worker thread only waits on its
pipe, so the GIL stays free for the camera loop. Only the newest position is analysed: if
several moves arrive while it is thinking, the older ones are skipped.

The board never has castling rights and promotions are excluded from the candidate moves,
so the best move is always one the system can track.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine

from chessvision import config


@dataclass(frozen=True)
class Analysis:
    fen: str                  # analysed position (to know if it is still the current one)
    white_share: float        # expected score for White, 0..1 -> eval bar
    text: str                 # "+0.35", "-1.20", "M3", "-M2", "1-0"
    best_uci: str | None = None
    best_san: str | None = None
    depth: int = 0


class EngineAnalyzer:
    def __init__(self, path: Path | str | None = config.ENGINE_PATH, think_time: float = config.ENGINE_TIME,
                 threads: int = config.ENGINE_THREADS, hash_mb: int = config.ENGINE_HASH_MB):
        self.think_time = think_time
        self._options = {"Threads": threads, "Hash": hash_mb}
        self._cv = threading.Condition()
        self._pending: chess.Board | None = None
        self._busy = self._stop = False
        self._thread: threading.Thread | None = None
        self.latest: Analysis | None = None
        self.error = ""
        self.available = False
        if path is None:
            self.error = "engine off (--no-engine)"
            return
        self.path = Path(path)
        if not self.path.is_file():
            self.error = "Stockfish not found (config.ENGINE_PATH)"
            print(f"[engine] {self.error}: {self.path}")
            return
        self.available = True
        self._thread = threading.Thread(target=self._run, name="stockfish", daemon=True)
        self._thread.start()

    # --- Called from the camera loop (never blocks) ----------------------------------
    def submit(self, board: chess.Board) -> None:
        if not self.available:
            return
        with self._cv:
            self._pending = board.copy(stack=False)
            self._cv.notify()

    @property
    def thinking(self) -> bool:
        return self._busy or self._pending is not None

    def close(self) -> None:
        if self._thread is None:
            return
        with self._cv:
            self._stop = True
            self._cv.notify()
        self._thread.join(timeout=self.think_time + 2)

    # --- Worker thread ------------------------------------------------------------------
    def _run(self) -> None:
        try:
            engine = chess.engine.SimpleEngine.popen_uci(str(self.path))
            engine.configure(self._options)
        except Exception as e:                                   # bad exe, wrong build for the CPU...
            self.error, self.available = f"engine failed: {e}", False
            print(f"[engine] {self.error}")
            return
        try:
            while True:
                with self._cv:
                    while self._pending is None and not self._stop:
                        self._cv.wait()
                    if self._stop:
                        break
                    board, self._pending, self._busy = self._pending, None, True
                try:
                    self.latest = self._analyse(engine, board)
                except chess.engine.EngineError as e:
                    self.error = str(e)
                finally:
                    self._busy = False
        finally:
            try:
                engine.quit()
            except Exception:
                pass

    def _analyse(self, engine: chess.engine.SimpleEngine, board: chess.Board) -> Analysis:
        outcome = board.outcome()
        if outcome:                                              # mate / stalemate: nothing to search
            share = {chess.WHITE: 1.0, chess.BLACK: 0.0, None: 0.5}[outcome.winner]
            return Analysis(board.fen(), share, outcome.result())
        moves = [m for m in board.legal_moves if m.promotion is None]   # promotions not supported
        info = engine.analyse(board, chess.engine.Limit(time=self.think_time), root_moves=moves or None)
        score = info["score"].white()
        if score.is_mate():
            m = score.mate()
            text = f"M{m}" if m > 0 else f"-M{-m}"
        else:
            text = f"{score.score() / 100:+.2f}"
        pv = info.get("pv") or []
        best = pv[0] if pv else None
        return Analysis(board.fen(), score.wdl(model="sf").expectation(), text,
                        best.uci() if best else None, board.san(best) if best else None,
                        info.get("depth", 0))