from chessbot.validation import validate_fen, validate_move, validate_pgn

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

FOOLS_MATE_PGN = """[Event "Test"]
[Site "?"]
[Date "2026.01.01"]
[Round "1"]
[White "White"]
[Black "Black"]
[Result "0-1"]

1. f3 e5 2. g4 Qh4# 0-1
"""


def test_validate_fen_accepts_start_and_explains_bad_positions():
    assert validate_fen(START_FEN).valid

    missing_king = validate_fen("8/8/8/8/8/8/8/4K3 w - - 0 1")
    assert not missing_king.valid
    assert any("Black has no king" in error for error in missing_king.errors)

    bad_castling = validate_fen("4k3/8/8/8/8/8/8/4K3 w KQ - 0 1")
    assert not bad_castling.valid
    assert any("castling" in error for error in bad_castling.errors)

    bad_en_passant = validate_fen("4k3/8/8/8/8/8/8/4K3 w - e3 0 1")
    assert not bad_en_passant.valid
    assert any("en-passant" in error for error in bad_en_passant.errors)

    unparsable = validate_fen("not a fen")
    assert not unparsable.valid
    assert any("could not parse FEN" in error for error in unparsable.errors)


def test_validate_move_accepts_uci_and_san_and_rejects_illegal_moves():
    uci = validate_move(START_FEN, "e2e4")
    assert uci.valid and uci.san == "e4" and uci.uci == "e2e4"
    assert uci.fen_after is not None

    san = validate_move(START_FEN, "Nf3")
    assert san.valid and san.san == "Nf3" and san.uci == "g1f3"

    illegal = validate_move(START_FEN, "e2e5")
    assert not illegal.valid
    assert any("not a legal" in error for error in illegal.errors)

    garbage = validate_move(START_FEN, "hello")
    assert not garbage.valid

    invalid_position = validate_move("8/8/8/8/8/8/8/4K3 w - - 0 1", "e1e2")
    assert not invalid_position.valid
    assert any("position is invalid" in error for error in invalid_position.errors)


def test_validate_pgn_replays_a_legal_game():
    report = validate_pgn(FOOLS_MATE_PGN)
    assert report.valid, report.errors
    assert report.moves == 4
    assert report.result == "0-1"
    assert report.final_fen is not None


def test_validate_pgn_detects_result_and_move_errors():
    wrong_result = validate_pgn(FOOLS_MATE_PGN.replace("0-1", "1-0"))
    assert not wrong_result.valid
    assert any("Result tag" in error for error in wrong_result.errors)

    illegal_move = validate_pgn(FOOLS_MATE_PGN.replace("Qh4#", "Qh5#"))
    assert not illegal_move.valid
    assert any("parse error" in error.lower() for error in illegal_move.errors)

    empty = validate_pgn("")
    assert not empty.valid

    unfinished = validate_pgn('[Event "Test"]\n[Result "*"]\n\n1. e4 e5 *\n')
    assert unfinished.valid, unfinished.errors
    assert any("unfinished" in note for note in unfinished.notes)


def test_validate_pgn_allows_resignation_result_before_checkmate():
    pgn = """[Event "Test"]
[Result "1-0"]

1. e4 e5 2. Bc4 Nc6 3. Qh5 Nf6 1-0
"""
    report = validate_pgn(pgn)
    assert report.valid, report.errors
    assert report.moves == 6
