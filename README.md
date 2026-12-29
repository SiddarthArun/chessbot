# chessbot

A small GPT-style transformer trained from scratch to play human chess moves, plus a deterministic referee for checking positions, moves, and PGN games.

- **Model:** 4-layer, 192-wide decoder-only transformer (~2.2M parameters) that sees a game's UCI moves so far and predicts the next move.
- **Human-like by design:** it learns only from human games. There is no search, no Stockfish, and no self-play.
- **Always legal:** `python-chess` generates the legal moves for the current board, and the model may only choose from that list. Legality and consistency are enforced by code, not learned.

## Results

- Trained a 2.24M-parameter decoder-only transformer from scratch on 100,000 human Lichess Elite games (90k/5k/5k game-level split; 7.99M training plies), reaching **24.5% held-out next-move top-1 accuracy** (3.575 cross-entropy, 35.7 perplexity) on 5,000 unseen games after 3 epochs (~9 minutes on a Colab CUDA GPU).
- Built a legal-move-masked inference layer guaranteeing **100% legal play**, running at **~1.8 ms/move on CPU** (8 threads, median over 50 warm midgame queries) with a 10 MB checkpoint.
- Engineered a Tkinter desktop app and terminal player, validated by 19 unit tests and 104 GUI interaction checks covering click-to-move, promotion, check/checkmate/draw states, model errors, and CLI flags.

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate
pip install -r requirements.txt
```

For tests, install `requirements-dev.txt` instead.

## Train

Open [train_colab.ipynb](train_colab.ipynb) in Jupyter or Colab and run the cells from top to bottom. It:

1. Downloads a compact month of human Lichess Elite games (or uses `PGN_PATH` if you set one).
2. Replays and filters the games with `python-chess`.
3. Trains `TinyGPT` to predict the next move.
4. Saves the best checkpoint to `checkpoints/chessbot_tiny.pt`.

**On Colab:** upload or clone this project folder to `/content/chessbot` or `MyDrive/chessbot`. Run `%pip install -q torch python-chess` if imports fail, then run the notebook. It finds the folder and mounts Drive automatically. Keep the project in Drive (or download the checkpoint) before the Colab runtime ends.

The default data source is the [Lichess Elite Database](https://database.nikonoel.fr/): real human games, mostly 2500+ vs 2300+ players. Put your own `.pgn` file in the project and set `PGN_PATH` in the notebook to train on a different population, such as lower-rated human games.

`data/` and `checkpoints/` are git-ignored.

## Play

### Board window

```bash
python play_gui.py
```

Click one of your pieces, then click its destination. Legal destinations are marked with a dot (or a ring on captures), the last move is highlighted, and a king in check turns coral. Use **White** or **Black** under **New game as** in the sidebar to reset or switch sides; the board flips so your pieces stay at the bottom.

```bash
python play_gui.py --temperature 0.7 --seed 7
python play_gui.py --checkpoint path/to/model.pt --device cpu
```

The window uses Tkinter from the Python standard library. It is included with the standard Windows and macOS Python installers; on Linux you may need your system's Tk package (for example, `sudo apt install python3-tk`). The terminal only prints moves and the result, not the board.

### Terminal

```bash
python play.py --color white
```

You can enter moves as UCI (`e2e4`) or SAN (`Nf3`). Illegal input is rejected and you are asked again.

Useful options:

```bash
python play.py --color black                 # let the model move first
python play.py --temperature 0.7 --seed 7    # sample legal moves for variety
python play.py --checkpoint path/to/model.pt --device cpu
```

- `--temperature 0` (default) always picks the model's highest-scoring legal move.
- A temperature around `0.5`–`0.8` samples from the model's distribution, which makes its play less repetitive and can make it more fallible.

## Validate a position, move, or game

`validate.py` is independent of the neural model and uses `python-chess` as the source of truth.

```bash
# Is a move legal in this position?
python validate.py --fen "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" --move Nf3

# Is this FEN locally legal?
python validate.py --fen "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

# Replay every move in a PGN and check the result
python validate.py --pgn path/to/game.pgn
```

The validator checks:

- **FEN:** parseable, valid kings and piece counts, no pawns on the back rank, sensible checks, castling rights consistent with king/rook placement, and consistent en-passant state.
- **Move:** a legal UCI or SAN move in the given position.
- **PGN:** replayable from the starting position (or a supplied FEN), no illegal moves, and a `Result` tag that agrees with a finished final position.

A standalone FEN check covers local legality only; it cannot prove the position was reachable from the normal starting position. PGN replay checks reachability by construction.

Exit status is `0` for valid and `1` for invalid.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Project layout

```text
train_colab.ipynb       data preparation, training loop, checkpoint export
play_gui.py             clickable Tkinter board against the model
play.py                 terminal game against the model
validate.py             CLI for the deterministic rules referee
chessbot/
  model.py              TinyGPT architecture and checkpoint save/load
  rules.py              move vocabulary, history encoding, legal-move selection
  player.py             loaded model wrapper that returns legal moves
  validation.py         FEN, move, and PGN validation logic
tests/                  unit tests for the model, rules, validator, and GUI helpers
```

## Limitations

This is a small imitation model, not a chess engine. It can miss tactics, repeat itself in greedy mode, and play weakly in long endgames or unusual positions. Its strength depends heavily on the training games and sampling settings. Legality is guaranteed; playing strength is not.
