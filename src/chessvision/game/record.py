"""Game record: turns the detector's moves into real chess moves with python-chess.

The detector only knows which squares changed ("e2e4"). GameRecord adds what the image cannot
give: side to move, en passant, check/mate, SAN notation and the move list. The engine analyses
GameRecord.board.

NOT supported (on purpose): castling (the detector reads king and rook as two separate moves)
and promotions. The board never has castling rights and a pawn reaching the last rank is
rejected; both come back as illegal moves with their reason.

Illegal moves are not handled yet: push() reports them and main.py resynchronises the board
with what the camera sees (next step: ask the player to undo it).
"""
from __future__ import annotations

from dataclasses import dataclass

import chess

from chessvision.board.corners import SYMBOL_TO_CLASS

CLASS_TO_SYMBOL = {v: k for k, v in SYMBOL_TO_CLASS.items()}


def classes_to_board_fen(position: dict[str, str]) -> str:
    """{square: class} -> placement field of a FEN."""
    board = chess.BaseBoard.empty()
    for sq, cls in position.items():
        if cls != "empty":
            board.set_piece_at(chess.parse_square(sq), chess.Piece.from_symbol(CLASS_TO_SYMBOL[cls]))
    return board.board_fen()


@dataclass
class PushResult:
    legal: bool
    san: str = ""          # "Nf3", "exd6", "Qxf7#"...
    reason: str = ""       # why it is illegal


class GameRecord:
    def __init__(self, position: dict[str, str] | str, white_to_move: bool = True):
        self.board = chess.Board()
        self.history: list[tuple[int, bool, str]] = []   # (move number, White?, SAN)
        self.note = ""                                     # last warning shown in the panel
        self.version = 0                                   # bumps on every change (panel cache)
        self.reset(position, white_to_move)

    # --- Position ---------------------------------------------------------------
    def reset(self, position: dict[str, str] | str, white_to_move: bool = True) -> None:
        """New game. `position`: full FEN, placement-only FEN or {square: class}."""
        if isinstance(position, str) and len(position.split()) >= 2:   # full FEN: turn, ep, counters
            self.board = chess.Board(position)
            self.board.castling_rights = chess.BB_EMPTY               # castling not supported
        else:
            self._set_position(position, white_to_move)
        self.history, self.note = [], ""
        self.version += 1

    def resync(self, position: dict[str, str], flip_turn: bool = True, note: str = "") -> None:
        """Board = what the camera sees (re-read, or an illegal move accepted). History is kept."""
        turn = self.board.turn != flip_turn
        number = self.board.fullmove_number
        self._set_position(position, turn)
        self.board.fullmove_number = number + (1 if flip_turn and turn == chess.WHITE else 0)
        self.note = note
        self.version += 1

    def _set_position(self, position, white_to_move: bool) -> None:
        placement = position.split()[0] if isinstance(position, str) else classes_to_board_fen(position)
        board = chess.Board(None)                       # no castling rights, no en passant square
        board.set_board_fen(placement)
        board.turn = chess.WHITE if white_to_move else chess.BLACK
        self.board = board

    # --- Moves --------------------------------------------------------------------
    def push(self, uci: str) -> PushResult:
        """Move from the detector, e.g. "e2e4"."""
        move = chess.Move.from_uci(uci)
        if move not in self.board.legal_moves:
            return PushResult(False, reason=self._why_illegal(move))
        san = self.board.san(move)
        self.history.append((self.board.fullmove_number, self.board.turn == chess.WHITE, san))
        self.board.push(move)
        self.note = ""
        self.version += 1
        return PushResult(True, san)

    def _why_illegal(self, move: chess.Move) -> str:
        mover = self.board.piece_at(move.from_square)
        if mover is None:
            return f"no piece on {chess.square_name(move.from_square)}"
        if mover.color != self.board.turn:
            return f"it is {'White' if self.board.turn else 'Black'}'s turn"
        distance = abs(chess.square_file(move.from_square) - chess.square_file(move.to_square))
        if mover.piece_type == chess.KING and distance == 2:
            return "castling is not supported"
        if mover.piece_type == chess.PAWN and chess.square_rank(move.to_square) in (0, 7):
            return "promotions are not supported"
        if self.board.is_pseudo_legal(move):
            return "the king would be in check"
        return f"a {chess.piece_name(mover.piece_type)} cannot move like that"

    # --- Text for the panel ---------------------------------------------------------
    def last_move_text(self) -> str:
        if not self.history:
            return ""
        number, white, san = self.history[-1]
        return f"{number}{'.' if white else '...'} {san}"

    def status(self) -> str:
        outcome = self.board.outcome()
        if outcome:
            return f"{outcome.result()}  {outcome.termination.name.lower().replace('_', ' ')}"
        side = "White" if self.board.turn == chess.WHITE else "Black"
        return f"{side} to move" + ("  CHECK" if self.board.is_check() else "")

    def move_rows(self) -> list[str]:
        """['1. e4  e5', '2. Nf3  Nc6', ...]"""
        rows: list[str] = []
        for number, white, san in self.history:
            if white or not rows:
                rows.append(f"{number}. {san}" if white else f"{number}... {san}")
            else:
                rows[-1] += f"  {san}"
        return rows