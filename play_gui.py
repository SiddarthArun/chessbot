"""Play a game against a trained chessbot on a compact desktop board."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import tkinter as tk
    from tkinter import font as tkfont
except ImportError as exc:  # pragma: no cover - depends on the Python build
    raise SystemExit(
        "Tkinter is needed for the board window. On Linux, install python3-tk."
    ) from exc

import chess

from chessbot.player import ChessPlayer
from play import DEFAULT_CHECKPOINT, resolve_device

# Apple-style light palette, with the white-and-green board kept intact.
BG, CARD, TEXT, MUTED = "#F5F5F7", "#FFFFFF", "#1D1D1F", "#6E6E73"
HAIRLINE, SHADOW, PLACEHOLDER = "#E5E5EA", "#E3E3E8", "#C7C7CC"
BLUE, BLUE_HOVER = "#0071E3", "#0077ED"
SOFT, SOFT_HOVER = "#E8E8ED", "#DCDCE2"
CHECK_TEXT = "#D70015"

LIGHT_SQUARE, GREEN_SQUARE = "#F4F2EA", "#6FA486"
LIGHT_LAST, GREEN_LAST = "#DCEFC9", "#86B26C"
SELECTED, CHECK = "#D8F070", "#F28B82"
INK = "#101916"

# Pieces keep their original ivory, shadow, and deep-green ink colors.
WHITE_PIECE, WHITE_SHADOW, BLACK_PIECE = "#FFFDF6", "#4B3A28", "#121D18"

SQUARE = 64
BOARD_SIZE = SQUARE * 8
CARD_X = CARD_Y = 12
CARD_PAD = 10
CARD_SIZE = BOARD_SIZE + 2 * CARD_PAD
BOARD_X = BOARD_Y = CARD_X + CARD_PAD
SIDEBAR_X = CARD_X + CARD_SIZE + 22
SIDEBAR_W = 200
WINDOW_W = SIDEBAR_X + SIDEBAR_W + 20
WINDOW_H = CARD_Y * 2 + CARD_SIZE

UI_FONTS = ("SF Pro Text", "Helvetica Neue", "Segoe UI Variable Text",
            "Segoe UI", "Arial")
DISPLAY_FONTS = ("SF Pro Display", "Helvetica Neue", "Segoe UI Variable Display",
                 "Segoe UI", "Arial")
MONO_FONTS = ("SF Mono", "Cascadia Mono", "Consolas", "DejaVu Sans Mono",
              "Courier New")
SYMBOL_FONTS = ("Segoe UI Symbol", "Apple Symbols", "Noto Sans Symbols2",
                "DejaVu Sans", "Arial Unicode MS")

PIECE_GLYPHS = {
    chess.PAWN: "\u265f", chess.KNIGHT: "\u265e", chess.BISHOP: "\u265d",
    chess.ROOK: "\u265c", chess.QUEEN: "\u265b", chess.KING: "\u265a",
}
PROMOTIONS = (("Queen", chess.QUEEN), ("Rook", chess.ROOK),
              ("Bishop", chess.BISHOP), ("Knight", chess.KNIGHT))


def display_square(row: int, col: int, flipped: bool) -> chess.Square:
    """Map a clicked board row and column to a chess square."""
    if flipped:
        return chess.square(7 - col, row)
    return chess.square(col, 7 - row)


def rounded_rect(canvas: tk.Canvas, x0: float, y0: float, x1: float, y1: float,
                 radius: float, **options) -> int:
    """Draw a rounded rectangle as a smooth canvas polygon."""
    r = min(radius, (x1 - x0) / 2, (y1 - y0) / 2)
    points = (
        x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1,
        x1 - r, y1, x0 + r, y1, x0, y1, x0, y1 - r, x0, y0 + r, x0, y0,
        x0 + r, y0,
    )
    return canvas.create_polygon(points, smooth=True, splinesteps=36, **options)


def make_pill(canvas: tk.Canvas, x0: float, y0: float, x1: float, y1: float,
              text: str, command, font: tkfont.Font, *, primary: bool = True) -> int:
    """Draw a rounded canvas button with a hover state."""
    fill, hover = (BLUE, BLUE_HOVER) if primary else (SOFT, SOFT_HOVER)
    shape = rounded_rect(canvas, x0, y0, x1, y1, (y1 - y0) / 2, fill=fill, outline="")
    canvas.create_text((x0 + x1) / 2, (y0 + y1) / 2, text=text, font=font,
                       fill=CARD if primary else TEXT, state="disabled")
    canvas.tag_bind(shape, "<Button-1>", lambda _: command())

    def highlight(active: bool) -> None:
        canvas.itemconfigure(shape, fill=hover if active else fill)
        canvas.configure(cursor="hand2" if active else "")

    canvas.tag_bind(shape, "<Enter>", lambda _: highlight(True))
    canvas.tag_bind(shape, "<Leave>", lambda _: highlight(False))
    return shape


class ChessBoardApp:
    """Tkinter window around a python-chess board and a ChessPlayer."""

    def __init__(self, player: ChessPlayer, root: tk.Tk | None = None) -> None:
        self.player = player
        self.root = root if root is not None else tk.Tk()
        self.root.title("Chessbot")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)
        self.pending: str | None = None
        self._load_fonts()
        self.canvas = tk.Canvas(
            self.root, width=WINDOW_W, height=WINDOW_H, bg=BG, highlightthickness=0,
        )
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self._on_click)
        self._draw_chrome()
        self.new_game(chess.WHITE)
        x = (self.root.winfo_screenwidth() - WINDOW_W) // 2
        y = (self.root.winfo_screenheight() - WINDOW_H) // 2
        self.root.geometry(f"+{x}+{y}")

    def _load_fonts(self) -> None:
        available = set(tkfont.families(self.root))

        def pick(candidates: tuple[str, ...]) -> str:
            return next((name for name in candidates if name in available), "TkDefaultFont")

        ui, display = pick(UI_FONTS), pick(DISPLAY_FONTS)
        mono, symbols = pick(MONO_FONTS), pick(SYMBOL_FONTS)
        self.fonts = {
            "title": tkfont.Font(root=self.root, family=display, size=26, weight="bold"),
            "status": tkfont.Font(root=self.root, family=ui, size=15, weight="bold"),
            "body": tkfont.Font(root=self.root, family=ui, size=10),
            "caption": tkfont.Font(root=self.root, family=ui, size=8, weight="bold"),
            "move": tkfont.Font(root=self.root, family=display, size=28, weight="bold"),
            "mono": tkfont.Font(root=self.root, family=mono, size=9),
            "piece": tkfont.Font(root=self.root, family=symbols, size=46),
            "button": tkfont.Font(root=self.root, family=ui, size=10, weight="bold"),
        }

    def _draw_chrome(self) -> None:
        c, f, x = self.canvas, self.fonts, SIDEBAR_X
        rounded_rect(c, CARD_X + 2, CARD_Y + 5, CARD_X + CARD_SIZE + 2,
                     CARD_Y + CARD_SIZE + 5, 26, fill=SHADOW, outline="")
        rounded_rect(c, CARD_X, CARD_Y, CARD_X + CARD_SIZE, CARD_Y + CARD_SIZE,
                     26, fill=CARD, outline=HAIRLINE)

        def text(y, value, font, fill=TEXT, **options):
            return c.create_text(x, y, text=value, font=font, anchor="nw",
                                 fill=fill, **options)

        text(18, "Chessbot", f["title"])
        text(60, "Human-trained chess", f["body"], MUTED)
        self.status_item = text(126, "", f["status"])
        self.detail_item = text(159, "", f["body"], MUTED, width=SIDEBAR_W)
        text(289, "LAST MOVE", f["caption"], MUTED)
        self.last_move_item = text(302, "\u2014", f["move"], PLACEHOLDER)
        self.move_detail_item = text(364, "", f["mono"], MUTED)
        text(482, "NEW GAME AS", f["caption"], MUTED)

        half = (SIDEBAR_W - 8) / 2
        make_pill(c, x, 500, x + half, 542, "White",
                  lambda: self.new_game(chess.WHITE), f["button"])
        make_pill(c, x + half + 8, 500, x + SIDEBAR_W, 542, "Black",
                  lambda: self.new_game(chess.BLACK), f["button"])

    def draw_board(self) -> None:
        """Redraw squares, highlights, markers, coordinates, and pieces."""
        c, f = self.canvas, self.fonts
        c.delete("board")
        check_square = self.board.king(self.board.turn) if self.board.is_check() else None
        last = {self.last_move.from_square, self.last_move.to_square} if self.last_move else set()

        for row in range(8):
            for col in range(8):
                square = display_square(row, col, self.flipped)
                light = (row + col) % 2 == 0
                if square == self.selected:
                    fill = SELECTED
                elif square == check_square:
                    fill = CHECK
                elif square in last:
                    fill = LIGHT_LAST if light else GREEN_LAST
                else:
                    fill = LIGHT_SQUARE if light else GREEN_SQUARE

                x0, y0 = BOARD_X + col * SQUARE, BOARD_Y + row * SQUARE
                x1, y1 = x0 + SQUARE, y0 + SQUARE
                c.create_rectangle(x0, y0, x1, y1, fill=fill, width=0, tags="board")

                piece = self.board.piece_at(square)
                if square in self.legal_targets:
                    if piece is None:
                        c.create_oval(x0 + 23, y0 + 23, x0 + 41, y0 + 41, fill=INK,
                                      outline="", tags="board")
                    else:
                        c.create_rectangle(x0 + 4, y0 + 4, x1 - 4, y1 - 4, width=4,
                                           outline=INK, tags="board")

                cx, cy = x0 + SQUARE // 2, y0 + SQUARE // 2
                if piece is not None:
                    glyph = PIECE_GLYPHS[piece.piece_type]
                    if piece.color == chess.WHITE:
                        c.create_text(cx + 1, cy + 2, text=glyph, font=f["piece"],
                                      fill=WHITE_SHADOW, tags="board")
                    color = WHITE_PIECE if piece.color == chess.WHITE else BLACK_PIECE
                    c.create_text(cx, cy, text=glyph, font=f["piece"], fill=color,
                                  tags="board")

                if col == 0:
                    c.create_text(x0 + 7, y0 + 6, anchor="nw", font=f["caption"],
                                  text=str(chess.square_rank(square) + 1),
                                  fill=INK, tags="board")
                if row == 7:
                    c.create_text(x1 - 7, y1 - 6, anchor="se", font=f["caption"],
                                  text=chess.FILE_NAMES[chess.square_file(square)],
                                  fill=INK, tags="board")

    def new_game(self, human_color: chess.Color) -> None:
        if self.pending is not None:
            self.root.after_cancel(self.pending)
        self.pending = None
        self.human_color = human_color
        self.side = "White" if human_color == chess.WHITE else "Black"
        self.flipped = human_color == chess.BLACK
        self.board = chess.Board()
        self.outcome: chess.Outcome | None = None
        self.selected: chess.Square | None = None
        self.legal_targets: set[chess.Square] = set()
        self.last_move: chess.Move | None = None
        self.busy = human_color == chess.BLACK
        self.canvas.itemconfigure(self.last_move_item, text="\u2014", fill=PLACEHOLDER)
        self.canvas.itemconfigure(
            self.move_detail_item,
            text="Make a move to begin" if human_color == chess.WHITE else "Chessbot opens",
        )
        self.draw_board()
        self._update_status()
        if self.busy:
            self.pending = self.root.after(250, self._model_turn)

    def _set_status(self, title: str, detail: str, color: str = TEXT) -> None:
        c = self.canvas
        c.itemconfigure(self.status_item, text=title, fill=color, width=SIDEBAR_W)
        c.coords(self.detail_item, SIDEBAR_X, c.bbox(self.status_item)[3] + 5)
        c.itemconfigure(self.detail_item, text=detail)

    def _update_status(self) -> None:
        if self.outcome is not None:
            reason = self.outcome.termination.name.lower().replace("_", " ")
            if self.outcome.winner is None:
                title = "Draw"
            elif self.outcome.winner == self.human_color:
                title = "You win"
            else:
                title = "Chessbot wins"
            self._set_status(title, f"{reason.capitalize()}. Start a new game from the sidebar.")
        elif self.busy:
            self._set_status("Thinking\u2026", f"You play {self.side}.", MUTED)
        else:
            check = self.board.is_check()
            if self.selected is not None:
                detail = "Pick a destination."
            else:
                detail = f"You play {self.side}. Click a piece, then a square."
            self._set_status("Check \u2014 your move" if check else "Your move", detail,
                             CHECK_TEXT if check else TEXT)

    def _commit_move(self, move: chess.Move, actor: str) -> None:
        san = self.board.san(move)
        self.board.push(move)
        self.selected = None
        self.legal_targets = set()
        self.last_move = move
        self.canvas.itemconfigure(self.last_move_item, text=san, fill=TEXT)
        self.canvas.itemconfigure(self.move_detail_item, text=f"{actor} \u00b7 {move.uci()}")
        print(f"{actor}: {san} ({move.uci()})", flush=True)

        self.outcome = self.board.outcome(claim_draw=True)
        if self.outcome is not None:
            self.busy = False
            reason = self.outcome.termination.name.lower().replace("_", " ")
            print(f"Result: {self.board.result(claim_draw=True)} ({reason})", flush=True)
        elif self.board.turn != self.human_color:
            self.busy = True
            self.pending = self.root.after(220, self._model_turn)
        else:
            self.busy = False
        self.draw_board()
        self._update_status()

    def _model_turn(self) -> None:
        self.pending = None
        if self.outcome is not None or self.board.turn == self.human_color:
            return
        try:
            move = self.player.choose_move(self.board)
        except Exception as exc:  # keep the window alive if inference fails
            self.busy = False
            self._set_status("The model could not move", str(exc), CHECK_TEXT)
            print(f"Error: {exc}", file=sys.stderr, flush=True)
            return
        self._commit_move(move, "Chessbot")

    def _on_click(self, event: tk.Event) -> None:
        x, y = event.x - BOARD_X, event.y - BOARD_Y
        if 0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE:
            row, col = y // SQUARE, x // SQUARE
            self._on_square(display_square(row, col, self.flipped))

    def _on_square(self, square: chess.Square) -> None:
        if self.busy or self.outcome is not None or self.board.turn != self.human_color:
            return

        piece = self.board.piece_at(square)
        if square == self.selected:
            self.selected, self.legal_targets = None, set()
        elif square in self.legal_targets:
            candidates = [
                move for move in self.board.legal_moves
                if move.from_square == self.selected and move.to_square == square
            ]
            move = self._pick_promotion(candidates) if len(candidates) > 1 else candidates[0]
            if move is not None:
                self._commit_move(move, "You")
            return
        elif piece is not None and piece.color == self.human_color:
            targets = {
                move.to_square for move in self.board.legal_moves
                if move.from_square == square
            }
            if not targets:
                return
            self.selected, self.legal_targets = square, targets
        else:
            self.selected, self.legal_targets = None, set()
        self.draw_board()
        self._update_status()

    def _pick_promotion(self, candidates: list[chess.Move]) -> chess.Move | None:
        """Ask which piece to promote to; return None if the dialog is closed."""
        chosen: list[chess.Move] = []
        dialog = tk.Toplevel(self.root)
        dialog.withdraw()
        dialog.title("Promotion")
        dialog.configure(bg=BG)
        dialog.resizable(False, False)
        dialog.transient(self.root)

        width, height = 372, 104
        canvas = tk.Canvas(dialog, width=width, height=height, bg=BG,
                           highlightthickness=0)
        canvas.pack()
        canvas.create_text(20, 16, text="Promote to", anchor="nw",
                           font=self.fonts["status"], fill=TEXT)
        by_piece = {move.promotion: move for move in candidates}
        button_w = (width - 40 - 24) / 4
        for i, (name, kind) in enumerate(PROMOTIONS):
            def pick(move: chess.Move = by_piece[kind]) -> None:
                chosen.append(move)
                dialog.destroy()

            x0 = 20 + i * (button_w + 8)
            make_pill(canvas, x0, 54, x0 + button_w, 90, name, pick,
                      self.fonts["button"], primary=False)

        dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
        dialog.bind("<Escape>", lambda _: dialog.destroy())
        dialog.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width() - width) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - height) // 2
        dialog.geometry(f"+{x}+{y}")
        dialog.deiconify()
        dialog.grab_set()
        self.root.wait_window(dialog)
        return chosen[0] if chosen else None

    def run(self) -> None:
        self.root.mainloop()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                        help="model checkpoint to load")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="0 picks the most likely move; try 0.7 for variety")
    parser.add_argument("--top-p", type=float, default=1.0,
                        help="nucleus sampling cutoff when temperature > 0")
    parser.add_argument("--seed", type=int, default=None,
                        help="random seed for sampling, for reproducible games")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto",
                        help="inference device")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        player = ChessPlayer.from_checkpoint(
            args.checkpoint, device=resolve_device(args.device),
            temperature=args.temperature, top_p=args.top_p, seed=args.seed,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Could not load checkpoint: {exc}")
        return 1

    try:
        app = ChessBoardApp(player)
    except tk.TclError as exc:
        print(f"Could not open the board window: {exc}")
        return 1
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
