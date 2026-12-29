import io
import random

import chess
import chess.pgn
import pytest
import torch

from chessbot.model import GPTConfig, TinyGPT
from chessbot.player import ChessPlayer
from chessbot.rules import (
    BOS_ID,
    BOS_TOKEN,
    PAD_ID,
    PAD_TOKEN,
    UNK_ID,
    UNK_TOKEN,
    build_vocab,
    encode_history,
    make_vocab_index,
    moves_from_pgn_game,
    select_move,
)

FOOLS_MATE_PGN = """[Event "Test"]
[Site "?"]
[Date "2026.01.01"]
[Round "1"]
[White "White"]
[Black "Black"]
[Result "0-1"]

1. f3 e5 2. g4 Qh4# 0-1
"""


def parse_game(pgn: str) -> chess.pgn.Game:
    game = chess.pgn.read_game(io.StringIO(pgn))
    assert game is not None
    return game


def test_build_vocab_is_sorted_and_starts_with_special_tokens():
    vocab = build_vocab([["e7e5", "e2e4"], ["e2e4", "c7c5"]])
    assert vocab == [PAD_TOKEN, BOS_TOKEN, UNK_TOKEN, "c7c5", "e2e4", "e7e5"]
    assert vocab[:3] == ["<pad>", "<bos>", "<unk>"]
    assert (PAD_ID, BOS_ID, UNK_ID) == (0, 1, 2)


def test_moves_from_pgn_game_returns_uci_and_rejects_bad_games():
    game = parse_game(FOOLS_MATE_PGN)
    assert moves_from_pgn_game(game) == ["f2f3", "e7e5", "g2g4", "d8h4"]

    unfinished = parse_game(FOOLS_MATE_PGN.replace("0-1", "*"))
    with pytest.raises(ValueError, match="unfinished"):
        moves_from_pgn_game(unfinished)

    illegal = parse_game(FOOLS_MATE_PGN.replace("Qh4#", "Qh5#"))
    with pytest.raises(ValueError, match="PGN parse error"):
        moves_from_pgn_game(illegal)


def test_encode_history_handles_bos_unknown_moves_and_window_parity():
    vocab = build_vocab([["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"]])
    index = make_vocab_index(vocab)

    context_length = 8
    assert encode_history([], index, context_length) == [index[BOS_TOKEN]]
    assert encode_history(["a2a3"], index, context_length) == [
        index[BOS_TOKEN],
        index[UNK_TOKEN],
    ]
    assert encode_history(["e2e4"], index, context_length) == [
        index[BOS_TOKEN],
        index["e2e4"],
    ]

    history = ["e2e4", "e7e5", "g1f3", "b8c6"]
    # Context 4 holds three moves, but the window starts at move index 2 so
    # White still occupies a White move slot.
    assert encode_history(history, index, 4) == [
        index[BOS_TOKEN],
        index["g1f3"],
        index["b8c6"],
    ]


def test_select_move_masks_illegal_tokens_and_breaks_ties_legally():
    board = chess.Board()
    vocab = [PAD_TOKEN, BOS_TOKEN, UNK_TOKEN, "e2e4", "d2d4", "e7e5"]
    index = make_vocab_index(vocab)
    logits = torch.zeros(len(vocab))
    logits[index["e7e5"]] = 100.0  # A Black move, illegal for White to play now.
    logits[index["e2e4"]] = 2.0
    logits[index["d2d4"]] = 1.0

    assert select_move(board, logits, index).uci() == "e2e4"


def test_select_move_still_works_when_no_legal_move_is_in_vocabulary():
    board = chess.Board()
    vocab = [PAD_TOKEN, BOS_TOKEN, UNK_TOKEN]
    index = make_vocab_index(vocab)
    logits = torch.zeros(len(vocab))

    move = select_move(board, logits, index)
    assert move in board.legal_moves

    rng = random.Random(0)
    for _ in range(20):
        sampled = select_move(board, logits, index, temperature=0.8, rng=rng)
        assert sampled in board.legal_moves


def test_select_move_rejects_terminal_positions_and_bad_sampling_settings():
    checkmate = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert checkmate.is_checkmate()
    vocab = [PAD_TOKEN, BOS_TOKEN, UNK_TOKEN, "e2e4"]
    index = make_vocab_index(vocab)

    with pytest.raises(ValueError, match="no legal moves"):
        select_move(checkmate, torch.zeros(len(vocab)), index)
    with pytest.raises(ValueError, match="temperature"):
        select_move(chess.Board(), torch.zeros(len(vocab)), index, temperature=-1)
    with pytest.raises(ValueError, match="top_p"):
        select_move(chess.Board(), torch.zeros(len(vocab)), index, top_p=0)


def test_player_always_returns_legal_moves():
    torch.manual_seed(2)
    vocab = build_vocab([["e2e4", "e7e5", "g1f3"]])
    config = GPTConfig(
        vocab_size=len(vocab),
        context_length=16,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.0,
    )
    player = ChessPlayer(
        TinyGPT(config), vocab, temperature=0.8, top_p=0.9, seed=3
    )
    board = chess.Board()
    for _ in range(12):
        if board.is_game_over():
            break
        move = player.choose_move(board)
        assert board.is_legal(move)
        board.push(move)
