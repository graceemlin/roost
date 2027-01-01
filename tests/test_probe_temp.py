"""Phase 5 tests: GTP client, stack baselines, and CGT thermography."""

import io
import sys
from typing import Any

import numpy as np
import pytest

import game
import macros
import nn_player
import probe_temp


def _remaining_stack_value(state: game.Game) -> float:
    """Computes exact alternating-sum value of remaining stack (Black view)."""
    base = probe_temp.stack_baseline(
        state.top_coupon, state.coupon_step, state.remaining_coupons
    )
    return base if state.turn == macros.BLACK else -base


def _fill_neutral_priors(
    state: game.Game, priors: Any, excluded: frozenset[int]
) -> None:
    """Distributes uniform prior across empty non-excluded board points."""
    open_pts = [
        r * macros.BOARD_SIZE + c
        for r in range(macros.BOARD_SIZE)
        for c in range(macros.BOARD_SIZE)
        if state.board[r][c] == macros.EMPTY
        and (r * macros.BOARD_SIZE + c) not in excluded
    ]
    if open_pts:
        priors[open_pts] = np.float32(1.0 / len(open_pts))
    else:
        priors[macros.PASS_ACTION_INDEX] = np.float32(1.0)


def test_stack_baseline_even_odd_and_validation() -> None:
    """Verifies T/2 (even), (T+delta)/2 (odd), empty stacks, and errors."""
    assert probe_temp.stack_baseline(0.0, 0.5, 0) == pytest.approx(0.0)
    # Even count: 6.0 - 5.5 + ... + 1.0 - 0.5 = 3.0 == T / 2.
    assert probe_temp.stack_baseline(6.0, 0.5, 12) == pytest.approx(3.0)
    # Odd count: 5.5 - 5.0 + ... + 1.5 - 1.0 + 0.5 = 3.0 == (T + delta) / 2.
    assert probe_temp.stack_baseline(5.5, 0.5, 11) == pytest.approx(3.0)
    assert probe_temp.stack_baseline(6.5, 0.5, 13) == pytest.approx(3.5)
    assert probe_temp.stack_baseline(0.5, 0.5, 1) == pytest.approx(0.5)

    with pytest.raises(ValueError, match="Invalid coupon stack"):
        probe_temp.stack_baseline(-1.0, 0.5, 4)
    with pytest.raises(ValueError, match="Invalid coupon stack"):
        probe_temp.stack_baseline(4.0, 0.5, macros.MAX_COUPONS + 1)


def test_prepare_probe_setup_turn_flip_preserves_nn_features_and_score() -> (
    None
):
    """Verifies dummy-coupon turn flip preserves all 9 channels & score."""
    base_moves = [("b", "D4"), ("w", "E5")]
    target_cfg = game.CouponConfig(
        top_coupon=6.0, coupon_step=0.5, num_coupons=12
    )
    base_komi = 3.5

    # Natural turn after 2 moves is Black: no modification needed.
    b_komi, b_cfg, b_moves = probe_temp.prepare_probe_setup(
        base_moves, base_komi, target_cfg, "b"
    )
    assert b_komi == pytest.approx(base_komi)
    assert b_cfg == target_cfg
    assert b_moves == [("b", "D4"), ("w", "E5")]

    # Flip to White: prepends dummy coupon 6.5 and adds +6.5 to komi.
    w_komi, w_cfg, w_moves = probe_temp.prepare_probe_setup(
        base_moves, base_komi, target_cfg, "w"
    )
    assert w_komi == pytest.approx(base_komi + 6.5)
    assert w_cfg == game.CouponConfig(6.5, 0.5, 13)
    assert w_moves == [("b", "D4"), ("w", "E5"), ("b", "COUPON")]

    state = game.Game(board_size=9, komi=w_komi, gui=False, coupon_config=w_cfg)
    for color, move_tok in w_moves:
        state.move(probe_temp.gtp_move_to_action(color, move_tok))

    assert state.turn == macros.WHITE
    assert state.top_coupon == pytest.approx(6.0)
    assert state.coupon_step == pytest.approx(0.5)
    assert state.remaining_coupons == 12
    # Channel 8 off-board lead (coupon_score_diff - komi) must equal -base_komi.
    features = nn_player.get_nn_input(state)
    assert features[8, 0, 0] == pytest.approx(
        -base_komi / macros.SCORE_SCALE, abs=1e-6
    )
    # Exact score matches (area_diff - base_komi).
    assert state.score() == pytest.approx(-base_komi, abs=1e-4)

    # Empty stack turn flip uses a 0.0-value dummy coupon so passes remains 0
    # and a single subsequent PASS does not prematurely terminate the game.
    empty_cfg = game.CouponConfig(0.0, 0.5, 0)
    ek, ec, em = probe_temp.prepare_probe_setup(
        base_moves, base_komi, empty_cfg, "w"
    )
    assert ek == pytest.approx(base_komi)
    assert ec == game.CouponConfig(0.0, 0.5, 1)
    assert em[-1] == ("b", "COUPON")
    empty_state = game.Game(board_size=9, komi=ek, gui=False, coupon_config=ec)
    for color, move_tok in em:
        empty_state.move(probe_temp.gtp_move_to_action(color, move_tok))
    assert empty_state.turn == macros.WHITE
    assert empty_state.remaining_coupons == 0
    assert empty_state.passes == 0
    assert empty_state.coupon_score_diff == pytest.approx(0.0)
    empty_state.move(game.Action(macros.WHITE, macros.PASS))
    assert not empty_state.done

    # Overflowing MAX_COUPONS raises ValueError.
    full_cfg = game.CouponConfig(32.0, 0.5, macros.MAX_COUPONS)
    with pytest.raises(ValueError, match="MAX_COUPONS"):
        probe_temp.prepare_probe_setup(base_moves, base_komi, full_cfg, "w")

    # Setup moves must be valid board PLAY coordinates (no COUPON/PASS/RESIGN).
    for bad_move in ("COUPON", "PASS", "RESIGN"):
        with pytest.raises(ValueError, match="board PLAY coordinates"):
            probe_temp.prepare_probe_setup(
                [("b", "D4"), ("w", bad_move)], base_komi, target_cfg, "b"
            )
    with pytest.raises(ValueError, match="Out-of-range GTP coordinate"):
        probe_temp.prepare_probe_setup(
            [("b", "I4")], base_komi, target_cfg, "w"
        )


def test_thermograph_asymmetric_gote_and_black_sente_exact_math() -> None:
    """Verifies exact thermograph walls and flat masts on gote & sente games."""

    # 1. Asymmetric 10-pt gote G = {+10 | 0}: temperature T* = 5.0, mean = +5.0.
    def gote_oracle(
        unused_moves: list[tuple[str, str]],
        unused_komi: float,
        cfg: game.CouponConfig,
        side: str,
    ) -> tuple[str, float, float]:
        del unused_moves, unused_komi
        base = probe_temp.stack_baseline(
            cfg.top_coupon, cfg.coupon_step, cfg.num_coupons
        )
        if cfg.num_coupons == 0 or cfg.top_coupon < 5.0:
            if side == "b":
                return "D4", 1.0, 10.0 - base
            return "D4", 0.5, 0.0 + base
        if side == "b":
            return "COUPON", 1.0, 5.0 + base
        return "COUPON", 1.0, 5.0 - base

    gote_res = probe_temp.sweep_thermograph(
        gote_oracle, [], komi=0.0, t_min=0.0, t_max=8.0, step=0.5
    )
    assert gote_res.black_temperature == pytest.approx(5.0, abs=0.5)
    assert gote_res.white_temperature == pytest.approx(5.0, abs=0.5)
    assert gote_res.estimated_temperature == pytest.approx(5.0, abs=0.5)
    assert gote_res.wall_temperature == pytest.approx(5.0)
    assert gote_res.mean_value == pytest.approx(5.0, abs=1e-6)

    by_t = {pt.temperature: pt for pt in gote_res.points}
    assert by_t[0.0].left_wall == pytest.approx(10.0)
    assert by_t[0.0].right_wall == pytest.approx(0.0)
    assert by_t[4.0].left_wall == pytest.approx(6.0)
    assert by_t[4.0].right_wall == pytest.approx(4.0)
    # Both even (6.0) and odd (6.5) parity stacks yield exact flat mast = 5.0.
    assert by_t[6.0].left_wall == pytest.approx(5.0)
    assert by_t[6.0].right_wall == pytest.approx(5.0)
    assert by_t[6.5].left_wall == pytest.approx(5.0)
    assert by_t[6.5].right_wall == pytest.approx(5.0)

    # 2. 6-pt Black sente G = {{+20 | +6} | 0}: T* = 6.0 for BOTH players,
    # vertical left wall L(T) = 6.0, right wall R(T) = min(T, 6.0), mast = 6.0.
    def sente_oracle(
        unused_moves: list[tuple[str, str]],
        unused_komi: float,
        cfg: game.CouponConfig,
        side: str,
    ) -> tuple[str, float, float]:
        del unused_moves, unused_komi
        base = probe_temp.stack_baseline(
            cfg.top_coupon, cfg.coupon_step, cfg.num_coupons
        )
        if cfg.num_coupons == 0 or cfg.top_coupon < 6.0:
            if side == "b":
                # Black plays S in sente, keeps stack first-mover advantage!
                return "D6", 1.0, 6.0 + base
            # White plays reverse-sente S (0), Black gets stack!
            return "D6", 0.5, 0.0 + base
        if side == "b":
            return "COUPON", 1.0, 6.0 + base
        return "COUPON", 1.0, 6.0 - base

    sente_res = probe_temp.sweep_thermograph(
        sente_oracle, [], komi=0.0, t_min=0.0, t_max=8.0, step=0.5
    )
    assert sente_res.black_temperature == pytest.approx(5.75, abs=0.5)
    assert sente_res.white_temperature == pytest.approx(5.75, abs=0.5)
    assert sente_res.mean_value == pytest.approx(6.0, abs=1e-6)

    s_by_t = {pt.temperature: pt for pt in sente_res.points}
    assert s_by_t[0.0].left_wall == pytest.approx(6.0)
    assert s_by_t[0.0].right_wall == pytest.approx(0.0)
    assert s_by_t[4.0].left_wall == pytest.approx(6.0)
    assert s_by_t[4.0].right_wall == pytest.approx(4.0)
    assert s_by_t[7.5].left_wall == pytest.approx(6.0)
    assert s_by_t[7.5].right_wall == pytest.approx(6.0)

    # Fast binary search locates exact switch temperatures for both sides.
    b_t = probe_temp.binary_search_temperature(
        sente_oracle, [], komi=0.0, side_to_move="b", t_min=0.0, t_max=10.0
    )
    w_t = probe_temp.binary_search_temperature(
        sente_oracle, [], komi=0.0, side_to_move="w", t_min=0.0, t_max=10.0
    )
    assert b_t == pytest.approx(5.75, abs=0.5)
    assert w_t == pytest.approx(5.75, abs=0.5)


def test_python_mcts_probe_client_miai_gote_end_to_end() -> None:
    """Runs PythonMctsProbeClient end-to-end on 10-pt miai gote {+5 | -5}."""
    miai_pts = (2 * macros.BOARD_SIZE + 2, 6 * macros.BOARD_SIZE + 6)
    excluded = frozenset(miai_pts)

    def miai_eval(state: game.Game) -> tuple[Any, float, float]:
        occ = (state.board[2][2], state.board[6][6])
        priors = np.zeros((macros.NUM_ACTIONS,), dtype=np.float32)
        if macros.BLACK in occ:
            local_val = 5.0
            if state.remaining_coupons > 0:
                priors[macros.COUPON_ACTION_INDEX] = np.float32(1.0)
            else:
                _fill_neutral_priors(state, priors, excluded)
        elif macros.WHITE in occ:
            local_val = -5.0
            if state.remaining_coupons > 0:
                priors[macros.COUPON_ACTION_INDEX] = np.float32(1.0)
            else:
                _fill_neutral_priors(state, priors, excluded)
        else:
            local_val = 0.0
            active = list(miai_pts)
            if state.remaining_coupons > 0:
                active.append(macros.COUPON_ACTION_INDEX)
            priors[active] = np.float32(1.0 / len(active))
        rem_score = local_val + _remaining_stack_value(state)
        return priors, 0.0, rem_score / macros.SCORE_SCALE

    client = probe_temp.PythonMctsProbeClient(
        miai_eval, playouts=160, c_score=1.0
    )
    est_b = probe_temp.binary_search_temperature(
        client.evaluate,
        moves=[],
        komi=0.0,
        side_to_move="b",
        t_min=2.0,
        t_max=8.0,
        step=1.0,
    )
    est_w = probe_temp.binary_search_temperature(
        client.evaluate,
        moves=[],
        komi=0.0,
        side_to_move="w",
        t_min=2.0,
        t_max=8.0,
        step=1.0,
    )
    assert 4.0 <= est_b <= 6.0
    assert 4.0 <= est_w <= 6.0

    # Verify thermograph walls at cool (T=4) vs hot (T=6) with fine step=0.5.
    res = probe_temp.sweep_thermograph(
        client.evaluate, moves=[], komi=0.0, t_min=4.0, t_max=6.0, step=0.5
    )
    cool_pt, hot_pt = res.points[0], res.points[-1]
    assert not cool_pt.black_took_coupon
    assert not cool_pt.white_took_coupon
    assert cool_pt.left_wall > 0.3
    assert cool_pt.right_wall < -0.3
    assert hot_pt.black_took_coupon
    assert hot_pt.white_took_coupon
    assert abs(hot_pt.left_wall) < 0.8
    assert abs(hot_pt.right_wall) < 0.8


def test_thermograph_sente_indifference_double_sente_and_nongrid_wall() -> None:
    """Verifies min(T_B, T_W) on sente ties and pair-averaged wall temp."""

    # 1. Single Black sente G = {{+100 | +6} | 0}: true T* = 6.0, but Black is
    # score-tied between playing sente D6 and COUPON across 6 <= T <= 47.
    # Here Black breaks ties toward D6 up to t_max=12; min(T_B, T_W) and
    # wall_temperature must both still recover ~6.0 (not the biased average).
    def tied_sente_oracle(
        unused_moves: list[tuple[str, str]],
        unused_komi: float,
        cfg: game.CouponConfig,
        side: str,
    ) -> tuple[str, float, float]:
        del unused_moves, unused_komi
        base = probe_temp.stack_baseline(
            cfg.top_coupon, cfg.coupon_step, cfg.num_coupons
        )
        if side == "b":
            return "D6", 1.0, 6.0 + base
        if cfg.num_coupons == 0 or cfg.top_coupon < 6.0:
            return "D6", 0.5, 0.0 + base
        return "COUPON", 1.0, 6.0 - base

    sente_res = probe_temp.sweep_thermograph(
        tied_sente_oracle, [], komi=0.0, t_min=0.0, t_max=12.0, step=0.5
    )
    assert sente_res.black_temperature == pytest.approx(12.0)
    assert sente_res.white_temperature == pytest.approx(6.0)
    assert sente_res.estimated_temperature == pytest.approx(6.0)
    assert sente_res.wall_temperature == pytest.approx(6.0)
    assert sente_res.mean_value == pytest.approx(6.0)

    # 2. Zero-temperature double sente G = {{+20 | 0} | {0 | -20}}: both sides
    # keep playing zero-gain sente moves up to T=10, yet L(T) == R(T) == 0.
    def double_sente_oracle(
        unused_moves: list[tuple[str, str]],
        unused_komi: float,
        cfg: game.CouponConfig,
        side: str,
    ) -> tuple[str, float, float]:
        del unused_moves, unused_komi
        base = probe_temp.stack_baseline(
            cfg.top_coupon, cfg.coupon_step, cfg.num_coupons
        )
        score = base if side == "b" else -base
        return "D4", 0.5, score

    ds_res = probe_temp.sweep_thermograph(
        double_sente_oracle, [], komi=0.0, t_min=0.0, t_max=8.0, step=0.5
    )
    assert ds_res.estimated_temperature == pytest.approx(8.0)
    assert ds_res.wall_temperature == pytest.approx(0.0)
    assert ds_res.mean_value == pytest.approx(0.0)

    # 3. Non-grid and just-below-even gotes solved by exact backward induction:
    # {+10.9|0} (T*=5.45 -> 5.5), {+10.0|0.02} (T*=4.99 -> 5.0),
    # and {+9.5|0} (T*=4.75 -> 5.0) all stay within <= step/2.
    step = 0.5
    max_k = 16
    for left_val, right_val, expected_t in (
        (10.9, 0.0, 5.5),
        (10.0, 0.02, 5.0),
        (9.5, 0.0, 5.0),
    ):
        exact_vl: dict[int, tuple[str, float]] = {0: ("D4", left_val)}
        exact_vr: dict[int, tuple[str, float]] = {0: ("D4", right_val)}
        for k in range(1, max_k + 1):
            top = round(k * step, 6)
            base = probe_temp.stack_baseline(top, step, k)
            b_board = left_val - base
            b_coup = top + exact_vr[k - 1][1]
            exact_vl[k] = (
                ("D4", b_board) if b_board > b_coup else ("COUPON", b_coup)
            )
            w_board = right_val + base
            w_coup = -top + exact_vl[k - 1][1]
            exact_vr[k] = (
                ("D4", w_board) if w_board < w_coup else ("COUPON", w_coup)
            )

        def _make_oracle(
            vl: dict[int, tuple[str, float]],
            vr: dict[int, tuple[str, float]],
        ) -> probe_temp.EvalCallback:
            def _oracle(
                unused_moves: list[tuple[str, str]],
                unused_komi: float,
                cfg: game.CouponConfig,
                side: str,
            ) -> tuple[str, float, float]:
                del unused_moves, unused_komi
                mv, sc = (vl if side == "b" else vr)[cfg.num_coupons]
                return mv, 0.5, sc

            return _oracle

        oracle = _make_oracle(exact_vl, exact_vr)
        ng_res = probe_temp.sweep_thermograph(
            oracle, [], komi=0.0, t_min=0.0, t_max=8.0, step=step
        )
        assert ng_res.estimated_temperature == pytest.approx(expected_t)
        assert ng_res.wall_temperature == pytest.approx(expected_t)
        assert ng_res.mean_value == pytest.approx(
            0.5 * (left_val + right_val), abs=1e-6
        )
        # Starting already on the oscillating mast (t_min=6.0) clamps to t_min.
        mast_only = probe_temp.sweep_thermograph(
            oracle, [], komi=0.0, t_min=6.0, t_max=8.0, step=step
        )
        assert mast_only.wall_temperature == pytest.approx(6.0)


def test_wall_temp_clean_closure_validation_and_gtp_early_exit() -> None:
    """Regression tests for clean wall closure, validation, and GTP close()."""

    # 1. Non-grid single sente G = {{+20 | 6.1} | 0} (exact T* = 6.1): walls
    # close cleanly to gap=0 at T=6.5 without negative oscillation.
    def sente_61_oracle(
        unused_moves: list[tuple[str, str]],
        unused_komi: float,
        cfg: game.CouponConfig,
        side: str,
    ) -> tuple[str, float, float]:
        del unused_moves, unused_komi
        base = probe_temp.stack_baseline(
            cfg.top_coupon, cfg.coupon_step, cfg.num_coupons
        )
        if side == "b":
            return "D6", 1.0, 6.1 + base
        if cfg.num_coupons == 0 or 2.0 * base < 6.1:
            return "D6", 0.5, 0.0 + base
        return "COUPON", 1.0, 6.1 - base

    res_full = probe_temp.sweep_thermograph(
        sente_61_oracle, [], komi=0.0, t_min=0.0, t_max=10.0, step=0.5
    )
    assert res_full.wall_temperature == pytest.approx(6.5)
    # Ending right at the closed point T=6.5 must NOT falsely clamp to 6.5.
    res_edge = probe_temp.sweep_thermograph(
        sente_61_oracle, [], komi=0.0, t_min=0.0, t_max=6.5, step=0.5
    )
    assert res_edge.wall_temperature == pytest.approx(6.5)

    # 2. 2-point and non-uniform-grid clean closures bracket the open point.
    def _pt(temp: float, left: float, right: float) -> probe_temp.ProbePoint:
        return probe_temp.ProbePoint(
            temperature=temp,
            top_coupon=temp,
            num_coupons=0,
            baseline=0.0,
            black_move="D4",
            white_move="D4",
            black_score_raw=left,
            white_score_raw=right,
            left_wall=left,
            right_wall=right,
            black_took_coupon=False,
            white_took_coupon=False,
        )

    assert probe_temp.estimate_wall_temperature(
        [_pt(0.0, 2.0, 0.0), _pt(5.0, 1.0, 1.0)]
    ) == pytest.approx(2.5)
    assert probe_temp.estimate_wall_temperature(
        [_pt(0.0, 2.0, 0.0), _pt(1.0, 1.0, 1.0), _pt(10.0, 1.0, 1.0)]
    ) == pytest.approx(0.5)

    # 3. Non-finite komi and overflowing t_max/step raise ValueError upfront.
    with pytest.raises(ValueError, match="komi"):
        probe_temp.sweep_thermograph(sente_61_oracle, [], komi=float("nan"))
    with pytest.raises(ValueError, match="komi"):
        probe_temp.binary_search_temperature(
            sente_61_oracle, [], komi=float("inf")
        )
    with pytest.raises(ValueError, match="overflows"):
        probe_temp.sweep_thermograph(
            sente_61_oracle, [], t_min=0.0, t_max=1e308, step=1e-308
        )

    # 4. Early GTP subprocess exit must propagate RuntimeError, not BrokenPipe.
    with (
        pytest.raises(RuntimeError, match="Unexpected EOF"),
        probe_temp.GtpProbeClient(
            command=[sys.executable, "-c", "import sys; sys.exit(1)"]
        ) as client,
    ):
        client.send_command("protocol_version")


def _feature_only_miai_eval(state: game.Game) -> tuple[Any, float, float]:
    """Evaluates miai gote strictly from the 9 NN input channels."""
    miai_pts = (2 * macros.BOARD_SIZE + 2, 6 * macros.BOARD_SIZE + 6)
    excluded = frozenset(miai_pts)
    feats = nn_player.get_nn_input(state)
    cur_is_black = bool(feats[4, 0, 0] > 0.5)
    black_plane = feats[0] if cur_is_black else feats[1]
    white_plane = feats[1] if cur_is_black else feats[0]
    has_coupons = bool(feats[7, 0, 0] > 0.5)
    top_coupon = float(feats[5, 0, 0]) * macros.COUPON_SCALE
    coupon_step = float(feats[6, 0, 0]) * macros.COUPON_SCALE

    if black_plane[2, 2] > 0.5 or black_plane[6, 6] > 0.5:
        local_val, settled = 5.0, True
    elif white_plane[2, 2] > 0.5 or white_plane[6, 6] > 0.5:
        local_val, settled = -5.0, True
    else:
        local_val, settled = 0.0, False

    priors = np.zeros((macros.NUM_ACTIONS,), dtype=np.float32)
    if settled:
        if has_coupons:
            priors[macros.COUPON_ACTION_INDEX] = np.float32(1.0)
        else:
            occupied = (black_plane > 0.5) | (white_plane > 0.5)
            open_pts = [
                r * macros.BOARD_SIZE + c
                for r in range(macros.BOARD_SIZE)
                for c in range(macros.BOARD_SIZE)
                if not occupied[r, c]
                and (r * macros.BOARD_SIZE + c) not in excluded
            ]
            if open_pts:
                priors[open_pts] = np.float32(1.0 / len(open_pts))
            else:
                priors[macros.PASS_ACTION_INDEX] = np.float32(1.0)
    else:
        active = list(miai_pts)
        if has_coupons:
            active.append(macros.COUPON_ACTION_INDEX)
        priors[active] = np.float32(1.0 / len(active))

    rem_stack = 0.0
    if has_coupons and coupon_step > 1e-6:
        count = round(top_coupon / coupon_step)
        base = probe_temp.stack_baseline(top_coupon, coupon_step, count)
        rem_stack = base if cur_is_black else -base
    rem_score = local_val + rem_stack
    # Deliberately output saturated adversarial win_value (+1.0) to verify
    # score_only=True is completely unaffected by winrate distortion.
    return priors, 1.0, rem_score / macros.SCORE_SCALE


def test_nn_feature_only_evaluator_turn_flip_invariance_and_score_only() -> (
    None
):
    """Regression test: NN-feature-only eval has zero turn-flip score bias."""
    client = probe_temp.PythonMctsProbeClient(
        _feature_only_miai_eval, playouts=180, c_score=0.15, score_only=True
    )
    # Non-zero komi=7.5 (and large negative komi=-25.0): White's turn uses
    # prepare_probe_setup's dummy coupon + komi shift, which previously biased
    # White's score_mean by +(T + step) when score_mean confounded komi.
    for komi in (7.5, -25.0):
        res = probe_temp.sweep_thermograph(
            client.evaluate,
            moves=[],
            komi=komi,
            t_min=4.0,
            t_max=6.0,
            step=0.5,
        )
        cool_pt, hot_pt = res.points[0], res.points[-1]
        assert not cool_pt.black_took_coupon
        assert not cool_pt.white_took_coupon
        assert hot_pt.black_took_coupon
        assert hot_pt.white_took_coupon
        # At T=6 (above T*=5), both walls must equal mast mean == -komi
        # (no +(T+step)=+6.5 corruption on the turn-flipped White wall).
        assert hot_pt.left_wall == pytest.approx(-komi, abs=0.8)
        assert hot_pt.right_wall == pytest.approx(-komi, abs=0.8)
        assert res.mean_value == pytest.approx(-komi, abs=0.6)
        assert 4.5 <= res.estimated_temperature <= 5.5


def test_gtp_probe_client_streams_and_error_handling() -> None:
    """Verifies GtpProbeClient sends exact GTP commands and parses responses."""
    sent_commands: list[str] = []

    class _MockStdin:
        """Captures written GTP commands."""

        def write(self, data: str) -> int:
            sent_commands.append(data.strip())
            return len(data)

        def flush(self) -> None:
            return None

    fake_stdout = io.StringIO(
        "=\n\n"
        "=\n\n"
        "=\n\n"
        "=\n\n"
        "=\n\n"
        "=\n\n"
        "= winrate 0.62 score_mean 3.5 best_move COUPON\n\n"
        "? illegal move\n\n"
    )
    client = probe_temp.GtpProbeClient(
        stdin_stream=_MockStdin(), stdout_stream=fake_stdout
    )
    best_move, winrate, score_mean = client.evaluate(
        moves=[("b", "D4"), ("w", "E5")],
        komi=1.5,
        coupon_config=game.CouponConfig(6.0, 0.5, 12),
        side_to_move="w",
    )
    assert best_move == "COUPON"
    assert winrate == pytest.approx(0.62)
    assert score_mean == pytest.approx(3.5)
    assert sent_commands == [
        "clear_board",
        "komi 8",
        "set_coupons 6.5 0.5 13",
        "play b D4",
        "play w E5",
        "play b COUPON",
        "eval_state",
    ]

    with pytest.raises(RuntimeError, match="GTP error"):
        client.send_command("play b pass")


def test_gtp_coordinate_roundtrip_and_cli_parsing() -> None:
    """Verifies GTP coord conversion (skipping I) and CLI argument parsing."""
    for row in range(macros.BOARD_SIZE):
        for col in range(macros.BOARD_SIZE):
            action = game.Action(macros.BLACK, macros.PLAY, x=row, y=col)
            token = probe_temp.action_to_gtp_token(action)
            assert "I" not in token
            roundtrip = probe_temp.gtp_move_to_action("b", token)
            assert (roundtrip.x, roundtrip.y) == (row, col)

    for special, expected_type in (
        ("PASS", macros.PASS),
        ("COUPON", macros.COUPON),
        ("RESIGN", macros.RESIGN),
    ):
        act = probe_temp.gtp_move_to_action("w", special)
        assert act.type == expected_type
        assert probe_temp.action_to_gtp_token(act) == special

    assert probe_temp.parse_move_list("B d4, W e5") == [
        ("b", "D4"),
        ("w", "E5"),
    ]
    parsed = probe_temp.build_arg_parser().parse_args(
        [
            "--engine-cmd",
            "./roost gtp m.pt 100",
            "--t-max",
            "10",
            "--wall-tol",
            "0.05",
            "--wall-min-open-pairs",
            "2",
            "--json",
        ]
    )
    assert parsed.engine_cmd == "./roost gtp m.pt 100"
    assert parsed.t_max == pytest.approx(10.0)
    assert parsed.wall_tol == pytest.approx(0.05)
    assert parsed.wall_min_open_pairs == 2
    assert parsed.as_json is True


def test_single_sente_parity_bracket_noisy_mast_and_max_coupons_guard() -> None:
    """Checks single-sente <= step bound, noisy mast handling, and max_k."""
    # 1. Exact backward induction on single sente {{+20 | +4.99} | 0} (T*=4.99):
    # effective swing bracket [2*base(8), 2*base(9)] = [4.0, 5.0] -> 4.50,
    # keeping error within +-step (= 0.50).
    step = 0.5
    max_k = 20
    inner_vl: dict[int, tuple[str, float]] = {0: ("D6", 20.0)}
    inner_vr: dict[int, tuple[str, float]] = {0: ("D6", 4.99)}
    for k in range(1, max_k + 1):
        top = round(k * step, 6)
        base = probe_temp.stack_baseline(top, step, k)
        b_b, b_c = 20.0 - base, top + inner_vr[k - 1][1]
        inner_vl[k] = ("D6", b_b) if b_b > b_c else ("COUPON", b_c)
        w_b, w_c = 4.99 + base, -top + inner_vl[k - 1][1]
        inner_vr[k] = ("D6", w_b) if w_b < w_c else ("COUPON", w_c)

    vl: dict[int, tuple[str, float]] = {0: ("D6", inner_vr[0][1])}
    vr: dict[int, tuple[str, float]] = {0: ("D6", 0.0)}
    for k in range(1, max_k + 1):
        top = round(k * step, 6)
        base = probe_temp.stack_baseline(top, step, k)
        b_b, b_c = inner_vr[k][1], top + vr[k - 1][1]
        vl[k] = ("D6", b_b) if b_b > b_c else ("COUPON", b_c)
        w_b, w_c = 0.0 + base, -top + vl[k - 1][1]
        vr[k] = ("D6", w_b) if w_b < w_c else ("COUPON", w_c)

    def _sente_499(
        unused_moves: list[tuple[str, str]],
        unused_komi: float,
        cfg: game.CouponConfig,
        side: str,
    ) -> tuple[str, float, float]:
        del unused_moves, unused_komi
        mv, sc = (vl if side == "b" else vr)[cfg.num_coupons]
        return mv, 0.5, sc

    res = probe_temp.sweep_thermograph(
        _sente_499, [], komi=0.0, t_min=0.0, t_max=10.0, step=step
    )
    assert res.estimated_temperature == pytest.approx(4.5)
    assert res.wall_temperature == pytest.approx(4.5)
    assert abs(res.estimated_temperature - 4.99) <= step
    bs_w = probe_temp.binary_search_temperature(
        _sente_499,
        [],
        komi=0.0,
        side_to_move="w",
        t_min=0.0,
        t_max=10.0,
        step=step,
    )
    assert bs_w == pytest.approx(4.5)

    # 2. Isolated +0.003 noise spike at t_max is ignored with tol=0.01 or
    # min_open_pairs=2.
    noisy = list(res.points)
    last = noisy[-1]
    noisy[-1] = probe_temp.ProbePoint(
        temperature=last.temperature,
        top_coupon=last.top_coupon,
        num_coupons=last.num_coupons,
        baseline=last.baseline,
        black_move=last.black_move,
        white_move=last.white_move,
        black_score_raw=last.black_score_raw + 0.003,
        white_score_raw=last.white_score_raw,
        left_wall=last.left_wall + 0.003,
        right_wall=last.right_wall,
        black_took_coupon=last.black_took_coupon,
        white_took_coupon=last.white_took_coupon,
    )
    assert probe_temp.estimate_wall_temperature(
        noisy, tol=0.01
    ) == pytest.approx(4.5)
    assert probe_temp.estimate_wall_temperature(
        noisy, tol=1e-3, min_open_pairs=2
    ) == pytest.approx(4.5)

    # 3. sweep_thermograph rejects t_max exceeding MAX_COUPONS - 1 upfront.
    calls = 0

    def _counting_eval(
        unused_moves: list[tuple[str, str]],
        unused_komi: float,
        unused_cfg: game.CouponConfig,
        unused_side: str,
    ) -> tuple[str, float, float]:
        nonlocal calls
        del unused_moves, unused_komi, unused_cfg, unused_side
        calls += 1
        return "COUPON", 0.5, 0.0

    with pytest.raises(ValueError, match="MAX_COUPONS - 1"):
        probe_temp.sweep_thermograph(
            _counting_eval, [], t_min=0.0, t_max=32.0, step=0.5
        )
    assert calls == 0


def test_probe_temp_threads_cli_forwarding_and_bounds() -> None:
    parser = probe_temp.build_arg_parser()
    default_args = parser.parse_args(["--engine-cmd", "./roost gtp m.pt 100"])
    assert default_args.threads is None
    assert probe_temp.append_gtp_threads(default_args.engine_cmd, None) == [
        "./roost",
        "gtp",
        "m.pt",
        "100",
    ]

    threaded_args = parser.parse_args(
        ["--engine-cmd", "./roost gtp m.pt 100", "--threads", "6"]
    )
    assert threaded_args.threads == 6
    assert probe_temp.append_gtp_threads(
        threaded_args.engine_cmd, threaded_args.threads
    ) == ["./roost", "gtp", "m.pt", "100", "--threads", "6"]

    for bad in (0, -1, 65):
        with pytest.raises(ValueError, match="threads"):
            probe_temp.append_gtp_threads("./roost gtp m.pt 100", bad)
        with pytest.raises(SystemExit):
            probe_temp.main(
                ["--engine-cmd", "./roost gtp m.pt 100", "--threads", str(bad)]
            )

    with pytest.raises(TypeError):
        probe_temp.GtpProbeClient(  # type: ignore[call-arg]
            stdin_stream=io.StringIO(),
            stdout_stream=io.StringIO(),
            threads=2,
        )
