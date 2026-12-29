"""Chess-specific glue: move vocabulary, history encoding, and legal choice."""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Mapping, Sequence

import chess
import chess.pgn
import torch

# The first three tokens are always present, so their IDs are predictable.
PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = (PAD_TOKEN, BOS_TOKEN, UNK_TOKEN)
PAD_ID = 0
BOS_ID = 1
UNK_ID = 2


def build_vocab(moves_by_game: Iterable[Iterable[str]]) -> list[str]:
    """Build a deterministic vocabulary from UCI move sequences."""
    unique_moves = {move for game in moves_by_game for move in game}
    return [*SPECIAL_TOKENS, *sorted(unique_moves)]


def make_vocab_index(vocab: Sequence[str]) -> dict[str, int]:
    """Map each vocabulary token to its integer ID."""
    return {token: token_id for token_id, token in enumerate(vocab)}


def moves_from_pgn_game(game: chess.pgn.Game | None) -> list[str]:
    """Return a PGN game's mainline as UCI moves, or raise ``ValueError``.

    Only finished, legal, standard-chess games from the normal starting
    position are accepted. The notebook uses this to filter training data.
    """
    if game is None:
        raise ValueError("no game found")

    errors = getattr(game, "errors", None)
    if errors:
        raise ValueError(f"PGN parse error: {errors[0]}")

    headers = game.headers
    variant = headers.get("Variant", "Standard")
    if variant not in ("Standard", "Chess"):
        raise ValueError(f"unsupported variant: {variant}")
    if headers.get("SetUp") == "1" or "FEN" in headers:
        raise ValueError("only games from the standard starting position are supported")
    if headers.get("Result", "*") == "*":
        raise ValueError("unfinished game")

    board = chess.Board()
    moves: list[str] = []
    for node in game.mainline():
        move = node.move
        if move is None or not board.is_legal(move):
            raise ValueError(f"illegal move at ply {len(moves) + 1}")
        moves.append(move.uci())
        board.push(move)

    if not moves:
        raise ValueError("game has no moves")
    return moves


def encode_history(
    history: Sequence[str],
    index: Mapping[str, int],
    context_length: int,
) -> list[int]:
    """Turn a UCI move history into model input tokens for the next move.

    The input is ``[BOS, move_1, move_2, ...]``. If the game is longer than
    the model's context, only the most recent moves are kept. The window is
    chosen so that White and Black stay aligned with the move slots the model
    learned during training.
    """
    if context_length < 2:
        raise ValueError("context_length must be at least 2")

    bos_id = index[BOS_TOKEN]
    unk_id = index[UNK_TOKEN]
    max_moves = context_length - 1

    start = max(0, len(history) - max_moves)
    if start % 2 != 0:
        start += 1

    tokens = [bos_id]
    tokens.extend(index.get(move, unk_id) for move in history[start:])
    return tokens


def select_move(
    board: chess.Board,
    logits: torch.Tensor | Sequence[float],
    index: Mapping[str, int],
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    rng: random.Random | None = None,
) -> chess.Move:
    """Pick a legal move using model logits.

    This is the rule-safety boundary: only moves in ``board.legal_moves`` are
    considered. A legal move missing from the vocabulary gets a low fallback
    score, so it can still be sampled but will not beat known legal moves in
    greedy mode.
    """
    legal_moves = sorted(board.legal_moves, key=lambda move: move.uci())
    if not legal_moves:
        raise ValueError("there are no legal moves in this position")
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")

    if isinstance(logits, torch.Tensor):
        values = logits.detach().to("cpu", dtype=torch.float64).tolist()
    else:
        values = [float(value) for value in logits]

    scores: list[float | None] = []
    known_scores: list[float] = []
    for move in legal_moves:
        token_id = index.get(move.uci())
        score = None
        if token_id is not None and 0 <= token_id < len(values):
            score = values[token_id]
        scores.append(score)
        if score is not None:
            known_scores.append(score)

    fallback = min(known_scores) - 1.0 if known_scores else 0.0
    final_scores = [fallback if score is None else score for score in scores]

    if temperature == 0.0:
        best = max(range(len(legal_moves)), key=final_scores.__getitem__)
        return legal_moves[best]

    # Softmax with temperature, then keep the smallest top-probability set
    # whose mass reaches top_p.
    scaled = [score / temperature for score in final_scores]
    largest = max(scaled)
    weights = [math.exp(score - largest) for score in scaled]
    total_weight = sum(weights)
    probabilities = [weight / total_weight for weight in weights]

    ranked = sorted(
        range(len(legal_moves)), key=probabilities.__getitem__, reverse=True
    )
    kept: list[int] = []
    cumulative = 0.0
    for candidate in ranked:
        kept.append(candidate)
        cumulative += probabilities[candidate]
        if cumulative >= top_p:
            break

    kept_mass = sum(probabilities[candidate] for candidate in kept)
    generator = rng if rng is not None else random
    target = generator.random() * kept_mass
    cumulative = 0.0
    for candidate in kept:
        cumulative += probabilities[candidate]
        if target <= cumulative:
            return legal_moves[candidate]
    return legal_moves[kept[-1]]
