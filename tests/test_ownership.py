"""Differential tests for Tromp-Taylor ownership and .own.npy shard output."""

import random

import numpy as np
import pytest

import game
import macros


def test_ownership_matches_score_on_canonical_boards() -> None:
    empty = game.Game(board_size=9, komi=5.5, gui=False)
    empty_own = empty.ownership()
    assert empty_own.shape == (9, 9)
    assert empty_own.dtype == np.int8
    assert np.all(empty_own == 0)
    assert float(empty_own.sum()) == pytest.approx(
        empty.score() - (empty.coupon_score_diff - empty.komi), abs=1e-4
    )

    single = game.Game(board_size=9, komi=5.5, gui=False)
    single.move(game.Action(macros.BLACK, macros.PLAY, 4, 4))
    single_own = game.board_ownership(single)
    assert single_own.dtype == np.int8
    assert np.all(single_own == 1)
    assert int(single_own.sum()) == 81
    assert float(single_own.sum()) == pytest.approx(
        single.score() - (single.coupon_score_diff - single.komi), abs=1e-4
    )

    # One Black stone and one White stone: stones own themselves, rest is dame.
    dame = game.Game(board_size=9, komi=0.0, gui=False)
    dame.move(game.Action(macros.BLACK, macros.PLAY, 0, 0))
    dame.move(game.Action(macros.WHITE, macros.PLAY, 8, 8))
    dame_own = dame.ownership()
    assert int(dame_own[0, 0]) == 1
    assert int(dame_own[8, 8]) == -1
    assert int(np.count_nonzero(dame_own == 0)) == 79
    assert int(dame_own.sum()) == 0

    # Two enclosed corner eyes separated by a shared mixed-border dame region.
    mixed = game.Game(board_size=5, komi=2.5, gui=False)
    mixed.board[0][1] = macros.BLACK
    mixed.board[1][0] = macros.BLACK
    mixed.board[4][3] = macros.WHITE
    mixed.board[3][4] = macros.WHITE
    mixed_own = mixed.ownership()
    assert int(mixed_own[0, 0]) == 1
    assert int(mixed_own[4, 4]) == -1
    assert int(mixed_own[2, 2]) == 0
    assert float(mixed_own.sum()) == pytest.approx(
        mixed.score() - (mixed.coupon_score_diff - mixed.komi), abs=1e-4
    )


def test_ownership_matches_score_across_random_games() -> None:
    rng = random.Random(2026)
    for _ in range(15):
        cfg = game.CouponConfig(top_coupon=6.0, coupon_step=0.5, num_coupons=6)
        state = game.Game(
            board_size=9,
            komi=rng.choice([-3.5, 0.0, 5.5, 7.5]),
            gui=False,
            coupon_config=cfg,
        )
        for _ in range(80):
            if state.done:
                break
            idxs = state.action_idxs()
            state.move(game.Action.from_index(state.turn, rng.choice(idxs)))
        own = state.ownership()
        assert own.shape == (9, 9)
        assert own.dtype == np.int8
        assert set(np.unique(own).tolist()) <= {-1, 0, 1}
        expected_area = state.score() - (state.coupon_score_diff - state.komi)
        assert float(own.sum()) == pytest.approx(expected_area, abs=1e-3)
