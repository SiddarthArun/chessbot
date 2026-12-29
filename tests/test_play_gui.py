import chess
import pytest

pytest.importorskip("tkinter")

from play_gui import display_square


def square_name(row: int, col: int, flipped: bool) -> str:
    return chess.square_name(display_square(row, col, flipped))


def test_display_square_with_white_at_bottom():
    assert square_name(0, 0, flipped=False) == "a8"
    assert square_name(7, 0, flipped=False) == "a1"
    assert square_name(7, 7, flipped=False) == "h1"


def test_display_square_flips_for_black_at_bottom():
    assert square_name(0, 0, flipped=True) == "h1"
    assert square_name(7, 0, flipped=True) == "h8"
    assert square_name(7, 7, flipped=True) == "a8"
