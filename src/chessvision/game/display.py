"""Game panel drawing: evaluation bar and side info. main.py only redraws it when something
changes (new move, new analysis, hand in/out), never every frame."""
from __future__ import annotations

import cv2
import numpy as np

from chessvision.game.engine import Analysis, EngineAnalyzer
from chessvision.game.record import GameRecord

FONT = cv2.FONT_HERSHEY_SIMPLEX
BAR_WIDTH = 40
INFO_WIDTH = 260


def draw_eval_bar(analysis: Analysis | None, height: int, width: int = BAR_WIDTH) -> np.ndarray:
    """Vertical bar, White at the bottom (like the digital board). Red line = equal."""
    img = np.full((height, width, 3), 60, np.uint8)
    if analysis is None:
        cv2.putText(img, "?", (width // 2 - 6, height // 2 + 6), FONT, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
        return img
    split = int(round(height * (1 - analysis.white_share)))
    img[:split] = (45, 45, 45)
    img[split:] = (235, 235, 235)
    cv2.line(img, (0, height // 2), (width, height // 2), (0, 0, 200), 1)
    white_ahead = analysis.white_share >= 0.5
    y = height - 8 if white_ahead else 16
    color = (40, 40, 40) if white_ahead else (235, 235, 235)
    cv2.putText(img, analysis.text, (2, y), FONT, 0.35, color, 1, cv2.LINE_AA)
    return img


def draw_info_panel(record: GameRecord, current: Analysis | None, engine: EngineAnalyzer,
                    height: int, width: int = INFO_WIDTH) -> np.ndarray:
    img = np.full((height, width, 3), 30, np.uint8)
    y = 28

    def line(text: str, color=(230, 230, 230), scale: float = 0.55, gap: int = 26) -> None:
        nonlocal y
        cv2.putText(img, text, (12, y), FONT, scale, color, 1, cv2.LINE_AA)
        y += gap

    if not engine.available:
        line(engine.error[:34] or "no engine", (0, 0, 255), 0.45)
    elif engine.thinking:
        line(f"thinking ({engine.think_time:.1f} s)...", (0, 200, 255))
    elif current is not None:
        line(f"eval {current.text}   depth {current.depth}")
    if current is not None and current.best_san:
        line(f"best: {current.best_san}", (0, 220, 0), 0.75, 34)
    line(record.status(), (0, 255, 255))
    if record.note:
        line(record.note[:36], (0, 165, 255), 0.45)
    y += 10
    line("moves", (150, 150, 150), 0.5)
    rows = record.move_rows()
    for row in rows[-max(1, (height - y - 8) // 22):]:
        line(row, scale=0.5, gap=22)
    return img