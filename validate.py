"""Check whether a chess position, move, or PGN is legal and consistent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from chessbot.validation import validate_fen, validate_move, validate_pgn


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pgn", type=Path, help="PGN file to replay and validate")
    mode.add_argument("--fen", type=str, help="FEN position to validate")
    parser.add_argument(
        "--move",
        type=str,
        help="move to check in the --fen position (UCI like e2e4, or SAN like Nf3)",
    )
    return parser


def _print_messages(prefix: str, messages: list[str]) -> None:
    for message in messages:
        print(f"{prefix}: {message}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.move is not None and args.fen is None:
        parser.error("--move requires --fen")

    if args.pgn is not None:
        try:
            pgn_text = args.pgn.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            print(f"Could not read PGN: {exc}", file=sys.stderr)
            return 2

        report = validate_pgn(pgn_text)
        state = "valid" if report.valid else "INVALID"
        print(f"PGN: {state} ({report.moves} plies, result {report.result})")
        _print_messages("  error", report.errors)
        _print_messages("  note", report.notes)
        if report.final_fen is not None and report.valid:
            print(f"  final FEN: {report.final_fen}")
        return 0 if report.valid else 1

    if args.move is not None:
        report = validate_move(args.fen, args.move)
        state = "valid" if report.valid else "INVALID"
        print(f"Move: {state}")
        _print_messages("  error", report.errors)
        if report.valid:
            print(f"  SAN: {report.san}  UCI: {report.uci}")
            print(f"  FEN after move: {report.fen_after}")
        return 0 if report.valid else 1

    report = validate_fen(args.fen)
    state = "valid" if report.valid else "INVALID"
    print(f"Position: {state}")
    _print_messages("  error", report.errors)
    _print_messages("  note", report.notes)
    return 0 if report.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
