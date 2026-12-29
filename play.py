"""Play a game against a trained chessbot checkpoint in the terminal."""

from __future__ import annotations

import argparse
from pathlib import Path

import chess
import torch

from chessbot.player import ChessPlayer

DEFAULT_CHECKPOINT = Path("checkpoints/chessbot_tiny.pt")


def resolve_device(name: str) -> str:
    """Turn 'auto' into the best available PyTorch device."""
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def show_board(board: chess.Board) -> None:
    print()
    print(board)
    print()


def parse_human_move(board: chess.Board, text: str) -> chess.Move | None:
    """Parse a human move written as UCI (e2e4) or SAN (Nf3)."""
    text = text.strip()
    for parser in (board.parse_uci, board.parse_san):
        try:
            move = parser(text)
        except ValueError:
            continue
        if board.is_legal(move):
            return move
    return None


def describe_result(board: chess.Board) -> str:
    """Return a short description of the finished game."""
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return "Game over."

    reason = outcome.termination.name.lower().replace("_", " ")
    if outcome.winner is None:
        return f"Game over: draw ({reason})."
    winner = "White" if outcome.winner == chess.WHITE else "Black"
    score = "1-0" if outcome.winner == chess.WHITE else "0-1"
    return f"Game over: {winner} wins, {score} ({reason})."


def play(player: ChessPlayer, human_color: chess.Color) -> None:
    """Run one interactive game until it ends or the human quits."""
    board = chess.Board()

    while True:
        show_board(board)
        if board.outcome(claim_draw=True) is not None:
            print(describe_result(board))
            return

        if board.turn == human_color:
            while True:
                text = input(
                    "Your move (UCI like e2e4, SAN like Nf3, or 'quit'): "
                ).strip()
                if text.lower() in {"quit", "exit"}:
                    print("Game ended by the human.")
                    return
                if not text:
                    continue
                move = parse_human_move(board, text)
                if move is not None:
                    break
                print("That is not a legal move in this position. Try again.")
            print(f"You played {board.san(move)} ({move.uci()}).")
        else:
            move = player.choose_move(board)
            print(f"Chessbot plays {board.san(move)} ({move.uci()}).")

        board.push(move)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help=f"model checkpoint to load (default: {DEFAULT_CHECKPOINT})",
    )
    parser.add_argument(
        "--color",
        choices=("white", "black"),
        default="white",
        help="your color; the model plays the other side (default: white)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="0 picks the most likely legal move; try 0.7 for variety (default: 0)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="nucleus sampling cutoff used when temperature > 0 (default: 1.0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="random seed for sampling, for reproducible games",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="inference device (default: auto)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    device = resolve_device(args.device)
    try:
        player = ChessPlayer.from_checkpoint(
            args.checkpoint,
            device=device,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Could not load checkpoint: {exc}")
        return 1

    human_color = chess.WHITE if args.color == "white" else chess.BLACK
    print(f"Playing as {args.color}. Device: {player.device}.")
    try:
        play(player, human_color)
    except (KeyboardInterrupt, EOFError):
        print("\nGame interrupted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
