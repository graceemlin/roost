"""Phase 5 tests: GTP client, stack baselines, and CGT thermography."""

import io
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

    # Empty stack turn flip uses PASS cleanly.
    empty_cfg = game.CouponConfig(0.0, 0.5, 0)
    ek, ec, em = probe_temp.prepare_probe_setup(
        base_moves, base_komi, empty_cfg, "w"
    )
    assert ek == pytest.approx(base_komi)
    assert ec == empty_cfg
    assert em[-1] == ("b", "PASS")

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
    assert gote_res.black_temperature == pytest.approx(4.75, abs=0.5)
    assert gote_res.white_temperature == pytest.approx(4.75, abs=0.5)
    assert gote_res.estimated_temperature == pytest.approx(4.75, abs=0.5)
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
        rem_score = local_val + _remaining_stack_value(state) - state.komi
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
        ["--engine-cmd", "./roost gtp m.pt 100", "--t-max", "10", "--json"]
    )
    assert parsed.engine_cmd == "./roost gtp m.pt 100"
    assert parsed.t_max == pytest.approx(10.0)
    assert parsed.as_json is True
