"""Deterministic rules checks for FEN positions, moves, and PGN games.

Nothing here uses the neural model. Legality and consistency come from
python-chess and from replaying moves on a real board.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import chess
import chess.pgn

# Human-readable explanations for python-chess's board-status bit flags.
_STATUS_MESSAGES = {
    "STATUS_EMPTY": "the board is empty",
    "STATUS_NO_WHITE_KING": "White has no king",
    "STATUS_NO_BLACK_KING": "Black has no king",
    "STATUS_TOO_MANY_KINGS": "there are too many kings",
    "STATUS_TOO_MANY_WHITE_PAWNS": "White has too many pawns",
    "STATUS_TOO_MANY_BLACK_PAWNS": "Black has too many pawns",
    "STATUS_PAWNS_ON_BACKRANK": "a pawn is on the first or eighth rank",
    "STATUS_TOO_MANY_WHITE_PIECES": "White has too many pieces",
    "STATUS_TOO_MANY_BLACK_PIECES": "Black has too many pieces",
    "STATUS_BAD_CASTLING_RIGHTS": "castling rights do not match the king and rook placement",
    "STATUS_INVALID_EP_SQUARE": "the en-passant square is inconsistent with the position",
    "STATUS_OPPOSITE_CHECK": "the side that just moved is in check",
    "STATUS_TOO_MANY_CHECKERS": "the side to move has too many checkers",
    "STATUS_IMPOSSIBLE_CHECK": "the checking position is impossible",
}

_ALLOWED_RESULTS = {"1-0", "0-1", "1/2-1/2", "*"}
_SUPPORTED_VARIANTS = {"Standard", "Chess"}


@dataclass
class PositionCheck:
    valid: bool
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class MoveCheck:
    valid: bool
    errors: list[str] = field(default_factory=list)
    san: str | None = None
    uci: str | None = None
    fen_after: str | None = None


@dataclass
class PgnCheck:
    valid: bool
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    moves: int = 0
    result: str | None = None
    final_fen: str | None = None


def _status_errors(board: chess.Board) -> list[str]:
    """Explain why a parsed board is not a legal position."""
    status = board.status()
    if status == chess.STATUS_VALID:
        return []

    errors: list[str] = []
    for flag_name, message in _STATUS_MESSAGES.items():
        flag = getattr(chess, flag_name, 0)
        if flag and status & flag:
            errors.append(message)
    if not errors:
        errors.append(f"illegal board status ({status})")
    return errors


def validate_fen(fen: str) -> PositionCheck:
    """Check that a FEN string describes a legal chess position.

    This checks local board legality: piece placement, kings, checks,
    castling rights, and en-passant state. It cannot prove that an arbitrary
    FEN was reachable from the starting position; PGN replay checks that.
    """
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        return PositionCheck(valid=False, errors=[f"could not parse FEN: {exc}"])

    errors = _status_errors(board)
    notes = []
    if not errors:
        notes.append(
            "local legality only; reachability from the starting position "
            "is not checked for a standalone FEN"
        )
    return PositionCheck(valid=not errors, errors=errors, notes=notes)


def validate_move(fen: str, move_text: str) -> MoveCheck:
    """Check that ``move_text`` (UCI or SAN) is legal in the given FEN."""
    position = validate_fen(fen)
    if not position.valid:
        return MoveCheck(
            valid=False,
            errors=[f"position is invalid: {'; '.join(position.errors)}"],
        )

    board = chess.Board(fen)
    text = move_text.strip()
    if not text:
        return MoveCheck(valid=False, errors=["no move was provided"])

    # Try UCI first (e2e4), then SAN (Nf3). Both parsers reject illegal moves.
    for parser in (board.parse_uci, board.parse_san):
        try:
            move = parser(text)
        except ValueError:
            continue
        if board.is_legal(move):
            after = board.copy(stack=False)
            san = after.san(move)
            after.push(move)
            return MoveCheck(
                valid=True,
                san=san,
                uci=move.uci(),
                fen_after=after.fen(),
            )

    return MoveCheck(
        valid=False,
        errors=[f"{text!r} is not a legal UCI or SAN move in this position"],
    )


def _san_hint(node: chess.pgn.ChildNode) -> str:
    """Best-effort SAN label for an illegal PGN node."""
    try:
        return node.san()
    except (ValueError, AssertionError):
        return node.move.uci() if node.move is not None else "?"


def validate_pgn(pgn_text: str) -> PgnCheck:
    """Validate the first game in PGN text by replaying every mainline move.

    Checks parse errors, unsupported variants, illegal moves, and that a
    decisive or drawn Result tag agrees with a finished final position.
    """
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        return PgnCheck(valid=False, errors=["no game found in PGN text"])

    errors: list[str] = []
    notes: list[str] = []
    headers = game.headers
    result = headers.get("Result", "*")

    if result not in _ALLOWED_RESULTS:
        errors.append(f"invalid Result tag: {result!r}")

    variant = headers.get("Variant", "Standard")
    if variant not in _SUPPORTED_VARIANTS:
        errors.append(f"unsupported variant: {variant!r}")
        return PgnCheck(valid=False, errors=errors, result=result)

    if headers.get("SetUp") == "1" and "FEN" not in headers:
        errors.append("SetUp tag is '1' but there is no FEN tag")
        return PgnCheck(valid=False, errors=errors, result=result)

    if "FEN" in headers:
        position = validate_fen(headers["FEN"])
        if not position.valid:
            errors.append(f"invalid starting FEN: {'; '.join(position.errors)}")
            return PgnCheck(valid=False, errors=errors, result=result)
        board = chess.Board(headers["FEN"])
    else:
        board = chess.Board()

    if game.errors:
        errors.extend(f"PGN parse error: {error}" for error in game.errors)
        return PgnCheck(
            valid=False,
            errors=errors,
            result=result,
            final_fen=board.fen(),
        )

    moves = 0
    replay_ok = True
    for node in game.mainline():
        move = node.move
        if move is None or not board.is_legal(move):
            move_number = board.fullmove_number
            dots = "." if board.turn == chess.WHITE else "..."
            side = "White" if board.turn == chess.WHITE else "Black"
            errors.append(
                f"illegal move at ply {moves + 1} "
                f"(move {move_number}{dots}, {side}): {_san_hint(node)} "
                f"is not legal in {board.fen()}"
            )
            replay_ok = False
            break
        board.push(move)
        moves += 1

    if replay_ok and result in _ALLOWED_RESULTS:
        outcome = board.outcome()
        if outcome is not None:
            actual = board.result(claim_draw=False)
            if result == "*":
                errors.append(
                    f"Result is '*' but the final position is finished ({actual})"
                )
            elif result != actual:
                errors.append(
                    f"Result tag is {result} but the final position is {actual}"
                )
        elif result == "*":
            notes.append("game is unfinished (Result '*')")

    return PgnCheck(
        valid=not errors,
        errors=errors,
        notes=notes,
        moves=moves,
        result=result,
        final_fen=board.fen(),
    )
