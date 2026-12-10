"""Phase 0 baseline tests for Python Go engine and MCTS helpers."""

import game
import macros
import mcts_player


def test_python_score_is_idempotent_across_calls() -> None:
    state = game.Game(board_size=macros.BOARD_SIZE, komi=7.5, gui=False)
    state.move(game.Action(macros.BLACK, macros.PLAY, 0, 0))
    first_score = state.score()
    state.move(game.Action(macros.WHITE, macros.PLAY, 8, 8))
    second_score = state.score()
    assert first_score == 81.0 - 7.5
    assert second_score == -7.5
    assert state.score() == second_score


def test_python_mcts_runs_and_returns_legal_move() -> None:
    state = game.Game(board_size=macros.BOARD_SIZE, komi=7.5, gui=False)
    player = mcts_player.MCTSPlayer(
        macros.BOARD_SIZE,
        macros.BLACK,
        mcts_player.simple_mcts_evaluation,
        playouts=10,
    )
    move = player.get_move(state)
    assert state.is_legal_action(move)
