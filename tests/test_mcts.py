"""Phase 3 Python MCTS dual-utility and CGT mock-evaluator tests."""

import contextlib
from typing import Any

import numpy as np
import pytest

import game
import macros
import mcts_player
import nn_player


def _remaining_coupon_stack_value(state: game.Game) -> float:
    """Computes exact alternating-sum value of remaining stack (Black view)."""
    top = state.top_coupon
    step = state.coupon_step
    sign = 1.0 if state.turn == macros.BLACK else -1.0
    total = 0.0
    for _ in range(state.remaining_coupons):
        total += sign * top
        top = max(0.0, top - step)
        sign = -sign
    return total


def test_python_mcts_masks_coupon_on_empty_stack_and_explores_active() -> None:
    def coupon_biased_eval(
        unused_state: game.Game,
    ) -> tuple[Any, float, float]:
        del unused_state
        priors = np.full(
            (macros.NUM_ACTIONS,),
            0.01 / macros.NUM_ACTIONS,
            dtype=np.float32,
        )
        priors[macros.COUPON_ACTION_INDEX] = 0.99
        return priors, 0.0, 0.0

    empty_state = game.Game(
        board_size=9, komi=0.0, gui=False, coupon_config=game.CouponConfig()
    )
    empty_player = mcts_player.MCTSPlayer(
        9, macros.BLACK, coupon_biased_eval, playouts=30, eval_mode=True
    )
    empty_move = empty_player.get_move(empty_state)
    assert empty_move.type != macros.COUPON
    assert empty_player.last_root is not None
    assert (
        empty_player.last_root.child_number_visits[macros.COUPON_ACTION_INDEX]
        == 0.0
    )

    active_state = game.Game(
        board_size=9,
        komi=0.0,
        gui=False,
        coupon_config=game.CouponConfig(8.0, 0.5, 4),
    )
    active_player = mcts_player.MCTSPlayer(
        9, macros.BLACK, coupon_biased_eval, playouts=30, eval_mode=True
    )
    active_move = active_player.get_move(active_state)
    assert active_move.type == macros.COUPON
    assert active_player.last_root is not None
    assert (
        active_player.last_root.child_number_visits[macros.PASS_ACTION_INDEX]
        == 0.0
    )


def _assign_neutral_board_policy(
    state: game.Game, priors: Any, reserved_a: int, reserved_b: int
) -> None:
    """Assigns uniform prior over empty non-reserved board intersections."""
    neutral = []
    for idx in range(macros.NUM_BOARD_POINTS):
        if idx in {reserved_a, reserved_b}:
            continue
        row, col = divmod(idx, macros.BOARD_SIZE)
        if state.board[row][col] == macros.EMPTY:
            neutral.append(idx)
    if not neutral:
        priors[macros.PASS_ACTION_INDEX] = 1.0
        return
    prob = 1.0 / float(len(neutral))
    for idx in neutral:
        priors[idx] = prob


def test_python_mcts_c_score_tiebreak_pure_win_and_white_flip() -> None:
    move_a = 1 * macros.BOARD_SIZE + 1
    move_b = 7 * macros.BOARD_SIZE + 7

    def make_eval(
        root_color: int,
        win_a: float,
        score_a: float,
        win_b: float,
        score_b: float,
    ) -> Any:
        def _eval(state: game.Game) -> tuple[Any, float, float]:
            priors = np.zeros((macros.NUM_ACTIONS,), dtype=np.float32)
            if state.board[1][1] == root_color:
                _assign_neutral_board_policy(state, priors, move_a, move_b)
                return priors, win_a, score_a / macros.SCORE_SCALE
            if state.board[7][7] == root_color:
                _assign_neutral_board_policy(state, priors, move_a, move_b)
                return priors, win_b, score_b / macros.SCORE_SCALE
            priors[move_a] = 0.5
            priors[move_b] = 0.5
            return priors, 0.0, 0.0

        return _eval

    black_root = game.Game(board_size=9, komi=0.0, gui=False)
    black_player = mcts_player.MCTSPlayer(
        9,
        macros.BLACK,
        make_eval(macros.BLACK, 1.0, 2.0, 1.0, 12.0),
        playouts=60,
        c_score=0.25,
        eval_mode=True,
    )
    assert black_player.get_move(black_root).to_index() == move_b
    assert black_player.last_root is not None
    assert black_player.last_root.mean_score() > 5.0

    # White flips sign of both win and score utility.
    white_root = game.Game(board_size=9, komi=0.0, gui=False)
    white_root.move(game.Action(macros.BLACK, macros.PASS))
    white_player = mcts_player.MCTSPlayer(
        9,
        macros.WHITE,
        make_eval(macros.WHITE, -1.0, -2.0, -1.0, -12.0),
        playouts=60,
        c_score=0.25,
        eval_mode=True,
    )
    assert white_player.get_move(white_root).to_index() == move_b
    assert white_player.last_root is not None
    assert white_player.last_root.mean_score() < -5.0

    # c_score == 0.0 recovers pure win/loss AlphaZero backup.
    pure_win_player = mcts_player.MCTSPlayer(
        9,
        macros.BLACK,
        make_eval(macros.BLACK, 0.6, -15.0, 0.4, 15.0),
        playouts=80,
        c_score=0.0,
        eval_mode=True,
    )
    assert pure_win_player.get_move(black_root).to_index() == move_a


def _assign_settled_policy(
    state: game.Game, priors: Any, reserved_a: int, reserved_b: int
) -> None:
    """Assigns COUPON if available, otherwise uniform neutral board policy."""
    if state.remaining_coupons > 0:
        priors[macros.COUPON_ACTION_INDEX] = 1.0
    else:
        _assign_neutral_board_policy(state, priors, reserved_a, reserved_b)


def test_python_mcts_cgt_miai_gote_threshold() -> None:
    miai_1 = 2 * macros.BOARD_SIZE + 2
    miai_2 = 6 * macros.BOARD_SIZE + 6

    def miai_eval(state: game.Game) -> tuple[Any, float, float]:
        local_val = 0.0
        settled = False
        miai_stones = {state.board[2][2], state.board[6][6]}
        if macros.BLACK in miai_stones:
            local_val = 5.0
            settled = True
        elif macros.WHITE in miai_stones:
            local_val = -5.0
            settled = True
        priors = np.zeros((macros.NUM_ACTIONS,), dtype=np.float32)
        if not settled:
            priors[miai_1] = 1.0 / 3.0
            priors[miai_2] = 1.0 / 3.0
            if state.remaining_coupons > 0:
                priors[macros.COUPON_ACTION_INDEX] = 1.0 / 3.0
        else:
            _assign_settled_policy(state, priors, miai_1, miai_2)
        rem_score = local_val + _remaining_coupon_stack_value(state)
        return priors, 0.0, rem_score / macros.SCORE_SCALE

    hot_state = game.Game(
        board_size=9,
        komi=0.0,
        gui=False,
        coupon_config=game.CouponConfig(6.0, 0.5, 12),
    )
    hot_player = mcts_player.MCTSPlayer(
        9, macros.BLACK, miai_eval, playouts=250, c_score=1.0, eval_mode=True
    )
    assert hot_player.get_move(hot_state).type == macros.COUPON

    cool_state = game.Game(
        board_size=9,
        komi=0.0,
        gui=False,
        coupon_config=game.CouponConfig(4.0, 0.5, 8),
    )
    cool_player = mcts_player.MCTSPlayer(
        9, macros.BLACK, miai_eval, playouts=250, c_score=1.0, eval_mode=True
    )
    assert cool_player.get_move(cool_state).to_index() in {miai_1, miai_2}


def test_python_mcts_cgt_black_sente_threshold() -> None:
    sente_idx = 3 * macros.BOARD_SIZE + 3
    reply_idx = 3 * macros.BOARD_SIZE + 4

    def sente_eval(state: game.Game) -> tuple[Any, float, float]:
        s_stone = state.board[3][3]
        r_stone = state.board[3][4]
        priors = np.zeros((macros.NUM_ACTIONS,), dtype=np.float32)
        if s_stone == macros.EMPTY:
            local_val = 3.0
            priors[sente_idx] = 0.5
            if state.remaining_coupons > 0:
                priors[macros.COUPON_ACTION_INDEX] = 0.5
        elif s_stone == macros.WHITE:
            local_val = 0.0
            _assign_settled_policy(state, priors, sente_idx, reply_idx)
        elif r_stone != macros.EMPTY:
            local_val = 6.0 if r_stone == macros.WHITE else 20.0
            _assign_settled_policy(state, priors, sente_idx, reply_idx)
        else:
            local_val = 6.0
            priors[reply_idx] = 0.5
            if state.remaining_coupons > 0:
                priors[macros.COUPON_ACTION_INDEX] = 0.5
        rem_score = local_val + _remaining_coupon_stack_value(state)
        return priors, 0.0, rem_score / macros.SCORE_SCALE

    black_hot = game.Game(
        board_size=9,
        komi=0.0,
        gui=False,
        coupon_config=game.CouponConfig(8.0, 0.5, 16),
    )
    bh_player = mcts_player.MCTSPlayer(
        9, macros.BLACK, sente_eval, playouts=350, c_score=1.0, eval_mode=True
    )
    assert bh_player.get_move(black_hot).type == macros.COUPON

    black_cool = game.Game(
        board_size=9,
        komi=0.0,
        gui=False,
        coupon_config=game.CouponConfig(4.0, 0.5, 8),
    )
    bc_player = mcts_player.MCTSPlayer(
        9, macros.BLACK, sente_eval, playouts=350, c_score=1.0, eval_mode=True
    )
    assert bc_player.get_move(black_cool).to_index() == sente_idx

    white_hot = game.Game(
        board_size=9,
        komi=0.0,
        gui=False,
        coupon_config=game.CouponConfig(8.0, 0.5, 16),
    )
    white_hot.move(game.Action(macros.BLACK, macros.PLAY, 0, 0))
    wh_player = mcts_player.MCTSPlayer(
        9, macros.WHITE, sente_eval, playouts=350, c_score=1.0, eval_mode=True
    )
    assert wh_player.get_move(white_hot).type == macros.COUPON

    white_cool = game.Game(
        board_size=9,
        komi=0.0,
        gui=False,
        coupon_config=game.CouponConfig(4.0, 0.5, 8),
    )
    white_cool.move(game.Action(macros.BLACK, macros.PLAY, 0, 0))
    wc_player = mcts_player.MCTSPlayer(
        9, macros.WHITE, sente_eval, playouts=350, c_score=1.0, eval_mode=True
    )
    assert wc_player.get_move(white_cool).to_index() == sente_idx


def test_nn_player_evaluate_applies_softmax_to_logits(
    monkeypatch: Any,
) -> None:
    """Verifies nn_player.evaluate applies softmax(dim=1) to raw logits."""

    class _FakeTensor:
        """Minimal tensor double supporting torch ops used by evaluate()."""

        def __init__(self, arr: Any) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)

        def unsqueeze(self, dim: int) -> "_FakeTensor":
            return _FakeTensor(np.expand_dims(self._arr, axis=dim))

        def detach(self) -> "_FakeTensor":
            return self

        def cpu(self) -> "_FakeTensor":
            return self

        def numpy(self) -> Any:
            return self._arr

        def item(self) -> float:
            return float(self._arr.item())

        def __getitem__(self, idx: Any) -> "_FakeTensor":
            return _FakeTensor(self._arr[idx])

    class _FakeTorch:
        """Minimal torch namespace double for testing nn_player.evaluate."""

        @staticmethod
        def from_numpy(arr: Any) -> _FakeTensor:
            return _FakeTensor(arr)

        @staticmethod
        def no_grad() -> Any:
            return contextlib.nullcontext()

        @staticmethod
        def softmax(tensor: _FakeTensor, dim: int) -> _FakeTensor:
            assert dim == 1
            shifted = tensor.numpy() - np.max(
                tensor.numpy(), axis=dim, keepdims=True
            )
            exps = np.exp(shifted)
            return _FakeTensor(exps / np.sum(exps, axis=dim, keepdims=True))

    # All logits negative (highest is index 12 at -1.0 vs others at -5.0).
    raw_logits = np.full((1, macros.NUM_ACTIONS), -5.0, dtype=np.float32)
    raw_logits[0, 12] = -1.0

    def fake_model(
        inp: _FakeTensor,
    ) -> tuple[_FakeTensor, _FakeTensor, _FakeTensor]:
        assert inp.numpy().shape == (1, macros.INPUT_CHANNELS, 9, 9)
        return (
            _FakeTensor(raw_logits),
            _FakeTensor([[0.25]]),
            _FakeTensor([[0.5]]),
        )

    monkeypatch.setattr(nn_player, "torch", _FakeTorch)
    state = game.Game(board_size=9, komi=0.0, gui=False)
    policy, win_val, score_mean = nn_player.evaluate(state, fake_model)

    assert policy.shape == (macros.NUM_ACTIONS,)
    assert np.all(policy > 0.0)
    assert float(np.sum(policy)) == pytest.approx(1.0, abs=1e-5)
    assert int(np.argmax(policy)) == 12
    assert win_val == pytest.approx(0.25, abs=1e-6)
    assert score_mean == pytest.approx(0.5, abs=1e-6)


def test_python_mcts_non_finite_outputs_and_shape_validation() -> None:
    """Verifies non-finite policy/value handling and policy shape checks."""
    root = game.Game(board_size=9, komi=0.0, gui=False)

    def make_const_eval(policy: Any, win_val: float, score_mean: float) -> Any:
        def _eval(unused_state: game.Game) -> tuple[Any, float, float]:
            del unused_state
            return policy, win_val, score_mean

        return _eval

    # Mixed +Inf, NaN, and finite prior: finite prior (index 10) wins at
    # playouts=1 via 0-visit prior tie-break (matching C++ MCTSPlayer).
    mixed_policy = np.zeros((macros.NUM_ACTIONS,), dtype=np.float32)
    mixed_policy[0] = np.float32(np.inf)
    mixed_policy[1] = np.float32(np.nan)
    mixed_policy[10] = np.float32(0.7)
    mixed_player = mcts_player.MCTSPlayer(
        9,
        macros.BLACK,
        make_const_eval(mixed_policy, 0.2, 0.1),
        playouts=1,
        eval_mode=True,
    )
    assert mixed_player.get_move(root).to_index() == 10

    # All +Inf policy falls back cleanly to uniform over legal actions.
    inf_policy = np.full((macros.NUM_ACTIONS,), np.inf, dtype=np.float32)
    fallback_player = mcts_player.MCTSPlayer(
        9,
        macros.BLACK,
        make_const_eval(inf_policy, 0.0, 0.0),
        playouts=10,
        eval_mode=True,
    )
    assert root.is_legal_action(fallback_player.get_move(root))

    # Non-finite win_value or score_mean raises ValueError.
    ok_policy = np.ones((macros.NUM_ACTIONS,), dtype=np.float32)
    nan_win_player = mcts_player.MCTSPlayer(
        9,
        macros.BLACK,
        make_const_eval(ok_policy, float("nan"), 0.0),
        playouts=5,
        eval_mode=True,
    )
    with pytest.raises(ValueError, match="non-finite"):
        nan_win_player.get_move(root)

    inf_score_player = mcts_player.MCTSPlayer(
        9,
        macros.BLACK,
        make_const_eval(ok_policy, 0.0, float("inf")),
        playouts=5,
        eval_mode=True,
    )
    with pytest.raises(ValueError, match="non-finite"):
        inf_score_player.get_move(root)

    # Wrong rank shapes (0-D scalar and 2-D (83, 1)) raise ValueError.
    for bad_shape in (
        np.float32(1.0),
        np.ones((macros.NUM_ACTIONS, 1), dtype=np.float32),
    ):
        bad_shape_player = mcts_player.MCTSPlayer(
            9,
            macros.BLACK,
            make_const_eval(bad_shape, 0.0, 0.0),
            playouts=2,
            eval_mode=True,
        )
        with pytest.raises(ValueError, match="Expected policy of shape"):
            bad_shape_player.get_move(root)


def test_python_mcts_score_only_mode_and_komi_invariance() -> None:
    """Verifies score_only ignores win_value and stays invariant to komi."""
    move_a = 1 * macros.BOARD_SIZE + 1
    move_b = 7 * macros.BOARD_SIZE + 7

    def adversarial_win_eval(state: game.Game) -> tuple[Any, float, float]:
        priors = np.zeros((macros.NUM_ACTIONS,), dtype=np.float32)
        if state.board[1][1] == macros.BLACK:
            _assign_neutral_board_policy(state, priors, move_a, move_b)
            # High win value (+1.0), worse score (-10).
            return priors, 1.0, -10.0 / macros.SCORE_SCALE
        if state.board[7][7] == macros.BLACK:
            _assign_neutral_board_policy(state, priors, move_a, move_b)
            # Low win value (-1.0), much better score (+10).
            return priors, -1.0, 10.0 / macros.SCORE_SCALE
        priors[move_a] = 0.5
        priors[move_b] = 0.5
        return priors, 0.0, 0.0

    # Even with huge komi=100 (which would saturate tanh), score_only picks B
    # and reconstructs total_score = remaining_score + (coupon_diff - komi).
    root = game.Game(board_size=9, komi=100.0, gui=False)
    score_player = mcts_player.MCTSPlayer(
        9,
        macros.BLACK,
        adversarial_win_eval,
        playouts=80,
        c_score=0.0,
        eval_mode=True,
        score_only=True,
    )
    assert score_player.get_move(root).to_index() == move_b
    assert score_player.last_root is not None
    assert score_player.last_root.mean_score() == pytest.approx(
        10.0 - 100.0, abs=3.0
    )

    # Identical (coupon_score_diff - komi) must yield identical total_score
    # even when komi and coupon_score_diff are shifted by +12.5.
    shifted = game.Game(
        board_size=9,
        komi=112.5,
        gui=False,
        coupon_config=game.CouponConfig(12.5, 0.5, 1),
    )
    shifted.move(game.Action(macros.BLACK, macros.COUPON))
    shifted.move(game.Action(macros.WHITE, macros.PASS))
    shifted_player = mcts_player.MCTSPlayer(
        9,
        macros.BLACK,
        adversarial_win_eval,
        playouts=80,
        c_score=0.0,
        eval_mode=True,
        score_only=True,
    )
    assert shifted_player.get_move(shifted).to_index() == move_b
    assert shifted_player.last_root is not None
    assert shifted_player.last_root.mean_score() == pytest.approx(
        score_player.last_root.mean_score(), abs=1e-4
    )

    # playouts < 1 must raise ValueError; float32 total_score overflow must
    # raise ValueError (matching C++ MCTSPlayer).
    with pytest.raises(ValueError, match="playouts"):
        mcts_player.MCTSPlayer(
            9, macros.BLACK, adversarial_win_eval, playouts=0
        )
    ok_policy = np.ones((macros.NUM_ACTIONS,), dtype=np.float32)

    def overflow_eval(unused_state: game.Game) -> tuple[Any, float, float]:
        del unused_state
        return ok_policy, 0.0, 3e37

    overflow_player = mcts_player.MCTSPlayer(
        9, macros.BLACK, overflow_eval, playouts=2, eval_mode=True
    )
    with pytest.raises(ValueError, match="overflowed"):
        overflow_player.get_move(game.Game(board_size=9, komi=0.0, gui=False))


def test_python_mcts_raw_nn_fpu_escapes_high_prior_pass_blunder() -> None:
    """Verifies raw-NN FPU + floor abandons a 60x-prior instant-loss PASS."""
    state = game.Game(board_size=9, komi=7.5, gui=False)
    state.move(game.Action(macros.BLACK, macros.PLAY, 4, 4))

    for raw_win in (0.0, 0.95):

        def _make_eval(win_val: float) -> Any:
            def _eval(unused_state: game.Game) -> tuple[Any, float, float]:
                del unused_state
                priors = np.ones((macros.NUM_ACTIONS,), dtype=np.float32)
                priors[macros.PASS_ACTION_INDEX] = 60.0
                return priors, win_val, 0.0

            return _eval

        for playouts in (24, 140):
            white_player = mcts_player.MCTSPlayer(
                9,
                macros.WHITE,
                _make_eval(raw_win),
                playouts=playouts,
                eval_mode=True,
            )
            move = white_player.get_move(state)
            assert move.type == macros.PLAY


def test_python_mcts_min_pass_stones_guard_and_validation() -> None:
    """Verifies min_pass_stones masks PASS early and re-enables at threshold."""

    def pass_biased_eval(
        unused_state: game.Game,
    ) -> tuple[Any, float, float]:
        del unused_state
        priors = np.full(
            (macros.NUM_ACTIONS,),
            0.01 / macros.NUM_ACTIONS,
            dtype=np.float32,
        )
        priors[macros.PASS_ACTION_INDEX] = 0.99
        return priors, 0.0, 0.0

    for bad_min in (-1, macros.NUM_BOARD_POINTS + 1):
        with pytest.raises(ValueError, match="min_pass_stones"):
            mcts_player.MCTSPlayer(
                9,
                macros.WHITE,
                pass_biased_eval,
                playouts=10,
                eval_mode=True,
                min_pass_stones=bad_min,
            )

    sparse = game.Game(board_size=9, komi=7.5, gui=False)
    sparse.move(game.Action(macros.BLACK, macros.PLAY, 4, 4))
    guarded = mcts_player.MCTSPlayer(
        9,
        macros.WHITE,
        pass_biased_eval,
        playouts=30,
        eval_mode=True,
        min_pass_stones=4,
    )
    sparse_move = guarded.get_move(sparse)
    assert sparse_move.type == macros.PLAY
    assert guarded.last_root is not None
    assert (
        guarded.last_root.child_number_visits[macros.PASS_ACTION_INDEX] == 0.0
    )

    populated = game.Game.from_other(sparse)
    populated.move(game.Action(macros.WHITE, macros.PLAY, 2, 2))
    populated.move(game.Action(macros.BLACK, macros.PLAY, 6, 6))
    populated.move(game.Action(macros.WHITE, macros.PLAY, 2, 6))
    populated_move = guarded.get_move(populated)
    assert populated_move.type == macros.PASS
    assert guarded.last_root is not None
    assert guarded.last_root.child_number_visits[macros.PASS_ACTION_INDEX] > 0.0


def test_python_mcts_sees_opponent_game_ending_pass() -> None:
    """Mirrors C++ MctsSeesOpponentGameEndingPassBeforeVisitingIt."""

    def overconfident_black_pass_eval(
        state: game.Game,
    ) -> tuple[Any, float, float]:
        priors = np.ones((macros.NUM_ACTIONS,), dtype=np.float32)
        priors[macros.PASS_ACTION_INDEX] = (
            50.0 if state.turn == macros.BLACK else 1e-4
        )
        return priors, 0.9, 0.05

    # Neutral board area: a double pass scores -komi, so White wins.
    state = game.Game(board_size=9, komi=7.5, gui=False)
    state.move(game.Action(macros.BLACK, macros.PLAY, 4, 4))
    state.move(game.Action(macros.WHITE, macros.PLAY, 2, 2))
    for playouts in (40, 200):
        black_player = mcts_player.MCTSPlayer(
            9,
            macros.BLACK,
            overconfident_black_pass_eval,
            playouts=playouts,
            eval_mode=True,
        )
        assert black_player.get_move(state).type == macros.PLAY, playouts

    # After White passes, Black's own pass ends the game: win at komi 7.5,
    # loss at komi 90.
    for komi, expected in ((7.5, macros.PASS), (90.0, macros.PLAY)):
        after_pass = game.Game(board_size=9, komi=komi, gui=False)
        after_pass.move(game.Action(macros.BLACK, macros.PLAY, 4, 4))
        after_pass.move(game.Action(macros.WHITE, macros.PASS))
        player_obj = mcts_player.MCTSPlayer(
            9,
            macros.BLACK,
            overconfident_black_pass_eval,
            playouts=40,
            eval_mode=True,
        )
        assert player_obj.get_move(after_pass).type == expected, komi


def test_python_mcts_dynamic_score_utility_in_decided_game() -> None:
    """Mirrors C++ MctsDynamicScoreUtilityKeepsGradientInDecidedGames."""
    target = 2 * macros.BOARD_SIZE + 2
    decoy = 6 * macros.BOARD_SIZE + 6

    def decided_eval(state: game.Game) -> tuple[Any, float, float]:
        priors = np.ones((macros.NUM_ACTIONS,), dtype=np.float32)
        priors[decoy] = 10.0
        has_c3 = state.board[2][2] == macros.BLACK
        return priors, -1.0, -2.0 + (0.15 if has_c3 else 0.0)

    empty = game.Game(board_size=9, komi=0.0, gui=False)
    with pytest.raises(ValueError):
        mcts_player.MCTSPlayer(
            9, macros.BLACK, decided_eval, playouts=10, c_score_dynamic=-0.1
        )
    dynamic_player = mcts_player.MCTSPlayer(
        9,
        macros.BLACK,
        decided_eval,
        playouts=400,
        eval_mode=True,
        c_score_dynamic=mcts_player.DEFAULT_C_SCORE_DYNAMIC,
    )
    assert dynamic_player.get_move(empty).to_index() == target
    static_player = mcts_player.MCTSPlayer(
        9, macros.BLACK, decided_eval, playouts=400, eval_mode=True
    )
    assert static_player.get_move(empty).to_index() != target


def test_python_mcts_root_fpu_breaks_turn_oscillation_pass_lockout() -> None:
    """Mirrors C++ MctsRootFpuBreaksTurnOscillationPassLockout."""
    center = 4 * macros.BOARD_SIZE + 4

    def turn_oscillation_eval(state: game.Game) -> tuple[Any, float, float]:
        priors = np.ones((macros.NUM_ACTIONS,), dtype=np.float32)
        priors[center] = 1.2
        priors[macros.PASS_ACTION_INDEX] = 4.5
        has_center = state.board[4][4] == macros.BLACK
        base = -8.0 if state.turn == macros.WHITE else -20.0
        remaining_pts = base + (10.0 if has_center else 0.0)
        return priors, 1.0, remaining_pts / macros.SCORE_SCALE

    state = game.Game(board_size=9, komi=-40.0, gui=False)
    state.move(game.Action(macros.BLACK, macros.PLAY, 2, 2))
    state.move(game.Action(macros.WHITE, macros.PLAY, 6, 6))

    small_player = mcts_player.MCTSPlayer(
        9,
        macros.BLACK,
        turn_oscillation_eval,
        playouts=20,
        eval_mode=True,
        c_score_dynamic=mcts_player.DEFAULT_C_SCORE_DYNAMIC,
    )
    small_player.get_move(state)
    assert small_player.last_root is not None
    visits = small_player.last_root.child_number_visits
    board_visits = float(np.sum(visits[: macros.NUM_BOARD_POINTS]))
    pass_visits = float(visits[macros.PASS_ACTION_INDEX])
    assert board_visits > 0.0
    assert pass_visits < 19.0

    larger_player = mcts_player.MCTSPlayer(
        9,
        macros.BLACK,
        turn_oscillation_eval,
        playouts=300,
        eval_mode=True,
        c_score_dynamic=mcts_player.DEFAULT_C_SCORE_DYNAMIC,
    )
    move = larger_player.get_move(state)
    assert move.type == macros.PLAY
    assert move.to_index() == center


def test_terminal_pass_utility_zero_clone_and_exact_parity(
    monkeypatch: Any,
) -> None:
    """Verifies _terminal_pass_utility matches clone+move(PASS) without copy."""
    # Cover Black win, White win, exact 0 draw, and within-SCORE_WIN_EPS ties.
    scenarios: list[tuple[float, list[game.Action]]] = [
        (0.0, [game.Action(macros.BLACK, macros.PLAY, 4, 4)]),
        (7.5, []),
        (0.0, []),
        (5e-5, []),
        (-5e-5, []),
    ]
    configs: list[tuple[float, bool, float, float]] = [
        (mcts_player.DEFAULT_C_SCORE, False, 0.0, 0.0),
        (
            mcts_player.DEFAULT_C_SCORE,
            False,
            mcts_player.DEFAULT_C_SCORE_DYNAMIC,
            -3.5,
        ),
        (0.0, True, 0.0, 0.0),
    ]

    for komi, setup_moves in scenarios:
        state = game.Game(board_size=9, komi=komi, gui=False)
        for action in setup_moves:
            state.move(action)
        state.move(game.Action(state.turn, macros.PASS))
        assert state.passes == 1

        # Compute reference outcome via explicit clone + second PASS.
        ref_game = game.Game.from_other(state)
        ref_game.move(
            mcts_player.to_action(macros.PASS_ACTION_INDEX, ref_game.turn)
        )
        assert ref_game.done is True
        ref_win = 0.0
        if ref_game.winner == macros.BLACK:
            ref_win = 1.0
        elif ref_game.winner == macros.WHITE:
            ref_win = -1.0
        ref_score = ref_game.score()

        for c_score, score_only, c_dyn, score_center in configs:
            node = mcts_player.UCTNode(
                state,
                move=None,
                parent=mcts_player.DummyNode(),
                c_score=c_score,
                eval_mode=True,
                score_only=score_only,
                c_score_dynamic=c_dyn,
                score_center=score_center,
            )
            for sign in (1.0, -1.0):
                expected = sign * node._utility(  # pylint: disable=protected-access
                    ref_win, ref_score
                )
                score_calls = 0
                orig_score = state.score

                def _counting_score(
                    fn: Any = orig_score,
                ) -> float:
                    nonlocal score_calls
                    score_calls += 1
                    return float(fn())

                def _forbid_clone(cls: Any, other: Any) -> Any:
                    raise AssertionError(
                        f"Game.from_other called on {cls}({other})"
                    )

                with monkeypatch.context() as patcher:
                    patcher.setattr(
                        game.Game,
                        "from_other",
                        classmethod(_forbid_clone),
                    )
                    patcher.setattr(state, "score", _counting_score)
                    got = node._terminal_pass_utility(  # pylint: disable=protected-access
                        sign
                    )

                assert got == pytest.approx(expected, rel=0.0, abs=1e-12)
                assert score_calls == 1
                assert state.done is False
                assert state.passes == 1


def test_simple_mcts_evaluation_baseline_single_score_and_readonly_priors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies stack baseline, single score() call, and shared priors."""
    cfg = game.CouponConfig(top_coupon=6.0, coupon_step=0.5, num_coupons=12)
    state = game.Game(board_size=9, komi=7.5, gui=False, coupon_config=cfg)
    calls = 0
    orig_score = state.score

    def _counting_score() -> float:
        nonlocal calls
        calls += 1
        return float(orig_score())

    monkeypatch.setattr(state, "score", _counting_score)
    priors_b, _, score_b = mcts_player.simple_mcts_evaluation(state)
    assert calls == 1
    assert priors_b.flags.writeable is False
    # Black to move on even stack T=6 -> baseline = +3.0 -> +3.0 / 20.0.
    assert score_b == pytest.approx(3.0 / macros.SCORE_SCALE)

    # After Black takes top coupon 6.0, White faces 11 coupons (top 5.5,
    # baseline = 3.0) so White's remaining stack baseline is -3.0.
    state.move(game.Action(macros.BLACK, macros.COUPON))
    priors_w, _, score_w = mcts_player.simple_mcts_evaluation(state)
    assert priors_w is priors_b
    assert score_w == pytest.approx(-3.0 / macros.SCORE_SCALE)
