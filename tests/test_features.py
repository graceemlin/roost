"""Phase 2 9-channel NN feature parity and dual-head architecture tests."""

import ast
import inspect
import pathlib
import random

import numpy as np
import pytest

import game
import macros
import match
import nn_player
from tests import test_envgo_parity

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_python_nine_channel_features_channels_and_clipping() -> None:
    cfg = game.CouponConfig(top_coupon=7.5, coupon_step=1.5, num_coupons=3)
    state = game.Game(board_size=9, komi=5.0, gui=False, coupon_config=cfg)
    state.move(game.Action(macros.BLACK, macros.PLAY, 1, 2))

    tensor = nn_player.get_nn_input(state)
    assert tensor.shape == (9, 9, 9)
    assert tensor.dtype == np.float32
    # White to move: Black's stone at (1, 2) is opponent (channel 1).
    assert tensor[0, 1, 2] == 0.0
    assert tensor[1, 1, 2] == 1.0
    assert np.all(tensor[2] == 0.0)
    assert np.all(tensor[3] == 0.0)
    assert np.all(tensor[4] == 0.0)
    assert np.allclose(tensor[5], 0.5)
    assert np.allclose(tensor[6], 0.1)
    assert np.all(tensor[7] == 1.0)
    assert np.allclose(tensor[8], -0.25)

    # White takes coupon -> Black to move, prev_board retains Black at (1, 2).
    state.move(game.Action(macros.WHITE, macros.COUPON))
    tensor = nn_player.get_nn_input(state)
    assert tensor[0, 1, 2] == 1.0
    assert tensor[2, 1, 2] == 1.0
    assert np.all(tensor[4] == 1.0)
    assert np.allclose(tensor[5], 6.0 / macros.COUPON_SCALE)
    assert np.allclose(tensor[6], 1.5 / macros.COUPON_SCALE)
    assert np.all(tensor[7] == 1.0)
    assert np.allclose(tensor[8], (-7.5 - 5.0) / macros.SCORE_SCALE)

    # Black plays (3, 4) -> White to move: Channel 3 (opponent at t - 1) == 1.0.
    state.move(game.Action(macros.BLACK, macros.PLAY, 3, 4))
    tensor = nn_player.get_nn_input(state)
    assert tensor[1, 1, 2] == 1.0
    assert tensor[3, 1, 2] == 1.0
    assert tensor[3, 3, 4] == 0.0

    # Exhaust stack -> channels 5, 6, 7 zeroed.
    state.move(game.Action(macros.WHITE, macros.COUPON))
    state.move(game.Action(macros.BLACK, macros.COUPON))
    tensor = nn_player.get_nn_input(state)
    assert np.all(tensor[5] == 0.0)
    assert np.all(tensor[6] == 0.0)
    assert np.all(tensor[7] == 0.0)

    # Clipping bounds [-3.0, 3.0].
    high_komi = game.Game(board_size=9, komi=200.0, gui=False)
    neg_komi = game.Game(board_size=9, komi=-200.0, gui=False)
    assert np.all(nn_player.get_nn_input(high_komi)[8] == -3.0)
    assert np.all(nn_player.get_nn_input(neg_komi)[8] == 3.0)

    # Finished game raises ValueError in get_nn_input.
    finished = game.Game(board_size=9, komi=0.0, gui=False)
    finished.move(game.Action(macros.BLACK, macros.PASS))
    finished.move(game.Action(macros.WHITE, macros.PASS))
    with pytest.raises(ValueError, match="finished"):
        nn_player.get_nn_input(finished)


def test_nn_player_evaluate_handles_terminal_states() -> None:
    # Draw terminal state: win=0.0, remaining_score=0.0.
    draw = game.Game(board_size=9, komi=0.0, gui=False)
    draw.move(game.Action(macros.BLACK, macros.PASS))
    draw.move(game.Action(macros.WHITE, macros.PASS))
    policy, win_val, score_mean = nn_player.evaluate(draw, model=None)
    assert policy.shape == (macros.NUM_ACTIONS,)
    assert np.all(policy == 0.0)
    assert win_val == 0.0
    assert score_mean == 0.0

    # Black win via coupon with komi=5.0: area=0, coupon_diff=+10.0, score=+5.0,
    # remaining_score = (score - (coupon_diff - komi)) / 20.0 = 0.0.
    b_win = game.Game(
        board_size=9,
        komi=5.0,
        gui=False,
        coupon_config=game.CouponConfig(10.0, 0.5, 1),
    )
    b_win.move(game.Action(macros.BLACK, macros.COUPON))
    b_win.move(game.Action(macros.WHITE, macros.PASS))
    b_win.move(game.Action(macros.BLACK, macros.PASS))
    policy, win_val, score_mean = nn_player.evaluate(b_win, model=None)
    assert policy.shape == (macros.NUM_ACTIONS,)
    assert win_val == 1.0
    assert score_mean == pytest.approx(0.0)

    # White win by komi=7.5 on empty board: area=0 -> remaining_score = 0.0.
    w_win = game.Game(board_size=9, komi=7.5, gui=False)
    w_win.move(game.Action(macros.BLACK, macros.PASS))
    w_win.move(game.Action(macros.WHITE, macros.PASS))
    _, win_val, score_mean = nn_player.evaluate(w_win, model=None)
    assert win_val == -1.0
    assert score_mean == pytest.approx(0.0)

    # Non-zero board area (+81) with non-zero komi & coupon_diff: remaining
    # score equals pure area_diff / 20.0 regardless of komi or coupon history.
    area_win = game.Game(
        board_size=9,
        komi=5.5,
        gui=False,
        coupon_config=game.CouponConfig(6.0, 0.5, 1),
    )
    area_win.move(game.Action(macros.BLACK, macros.PLAY, 0, 0))
    area_win.move(game.Action(macros.WHITE, macros.COUPON))
    area_win.move(game.Action(macros.BLACK, macros.PASS))
    area_win.move(game.Action(macros.WHITE, macros.PASS))
    _, win_val, score_mean = nn_player.evaluate(area_win, model=None)
    assert win_val == 1.0
    assert score_mean == pytest.approx(81.0 / macros.SCORE_SCALE)


def test_cpp_python_nine_channel_feature_parity() -> None:
    rng = random.Random(20261211)
    with test_envgo_parity.CppOracle() as oracle:
        for game_idx in range(40):
            komi = rng.choice([-100.0, 0.0, 5.5, 7.5, 100.0])
            if game_idx % 4 == 0:
                cfg = game.CouponConfig(0.0, 0.0, 0)
            else:
                cfg = game.CouponConfig(
                    top_coupon=rng.choice([0.5, 4.0, 10.0, 15.0]),
                    coupon_step=rng.choice([0.0, 0.25, 0.5, 1.5]),
                    num_coupons=rng.randint(1, 16),
                )
            py_game = game.Game(
                macros.BOARD_SIZE, 0, komi, False, coupon_config=cfg
            )
            oracle.new_game(komi, cfg)

            for _ in range(12):
                if py_game.done:
                    break
                py_feat = nn_player.get_nn_input(py_game)
                cpp_feat = np.asarray(
                    oracle.encode(), dtype=np.float32
                ).reshape((macros.INPUT_CHANNELS, 9, 9))
                assert py_feat.shape == cpp_feat.shape
                np.testing.assert_allclose(
                    py_feat, cpp_feat, rtol=0.0, atol=1e-6
                )

                legal = py_game.action_idxs()
                chosen = rng.choice(legal)
                py_game.move(game.Action.from_index(py_game.turn, chosen))
                oracle.move(chosen)


def test_net_module_architecture_contract() -> None:
    """Verifies net.py dual-head and TorchScript-safe structure via AST."""
    source = (_REPO_ROOT / "net.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    class_defs = {
        node.name: node for node in tree.body if isinstance(node, ast.ClassDef)
    }
    assert {"ConvBlock", "ResBlock", "OutBlock", "Net", "AlphaLoss"} <= set(
        class_defs
    )
    # Net must avoid nn.Sequential around tuple-returning OutBlock so
    # torch.jit.script succeeds cleanly.
    net_source = ast.get_source_segment(source, class_defs["Net"])
    assert net_source is not None
    assert "ModuleList" in net_source
    assert "Sequential" not in net_source

    # ConvBlock and OutBlock must use .reshape() (not .view()) for safety on
    # non-contiguous tensors from dihedral symmetry augmentation.
    conv_source = ast.get_source_segment(source, class_defs["ConvBlock"])
    out_source = ast.get_source_segment(source, class_defs["OutBlock"])
    assert conv_source is not None and out_source is not None
    assert ".view(" not in conv_source
    assert ".view(" not in out_source
    assert ".reshape(" in conv_source
    assert ".reshape(" in out_source
    assert "s_fc2" in out_source
    assert "return p, v, s" in out_source

    # AlphaLoss must include SmoothL1Loss, lambda_score, and mismatch guard.
    loss_source = ast.get_source_segment(source, class_defs["AlphaLoss"])
    assert loss_source is not None
    assert "SmoothL1Loss" in loss_source
    assert "lambda_score" in loss_source
    assert "reshape(-1)" in loss_source


def test_net_forward_loss_and_torchscript_when_torch_installed() -> None:
    torch = pytest.importorskip("torch")
    net_mod = pytest.importorskip("net")

    model = net_mod.Net(macros.BOARD_SIZE, num_filters=16, num_blocks=2)
    model.eval()
    # Test non-contiguous transposed/rotated input tensor.
    base = torch.zeros(
        (2, macros.INPUT_CHANNELS, macros.BOARD_SIZE, macros.BOARD_SIZE),
        dtype=torch.float32,
    )
    sample = base.transpose(2, 3)
    assert not sample.is_contiguous()
    policy, win_val, score_mean = model(sample)
    assert tuple(policy.shape) == (2, macros.NUM_ACTIONS)
    assert tuple(win_val.shape) == (2, 1)
    assert tuple(score_mean.shape) == (2, 1)
    assert bool((win_val >= -1.0).all() and (win_val <= 1.0).all())

    scripted = torch.jit.script(model)
    s_policy, s_win, s_score = scripted(sample)
    assert torch.allclose(policy, s_policy)
    assert torch.allclose(win_val, s_win)
    assert torch.allclose(score_mean, s_score)

    loss_fn = net_mod.AlphaLoss(lambda_score=0.5)
    target_policy = torch.full(
        (2, macros.NUM_ACTIONS), 1.0 / macros.NUM_ACTIONS
    )
    target_win_1d = torch.tensor([1.0, -1.0], dtype=torch.float32)
    target_win_2d = target_win_1d.unsqueeze(1)
    target_score_1d = torch.tensor([0.5, -0.25], dtype=torch.float32)
    target_score_2d = target_score_1d.unsqueeze(1)
    loss_1d = loss_fn(
        policy,
        target_policy,
        win_val,
        target_win_1d,
        score_mean,
        target_score_1d,
    )
    loss_2d = loss_fn(
        policy,
        target_policy,
        win_val,
        target_win_2d,
        score_mean,
        target_score_2d,
    )
    assert torch.allclose(loss_1d, loss_2d)

    with pytest.raises(ValueError, match="y_score and score"):
        loss_fn(policy, target_policy, win_val, target_win_1d, score_mean, None)

    non_term = game.Game(board_size=9, komi=7.5, gui=False)
    eval_pol, eval_win, eval_score = nn_player.evaluate(non_term, model)
    assert eval_pol.shape == (macros.NUM_ACTIONS,)
    assert -1.0 <= eval_win <= 1.0
    assert isinstance(eval_score, float)

    # Train-mode model switches to eval() during inference and restores train()
    # without mutating BatchNorm running stats.
    model.train()
    before_mean = model.conv_block.bn1.running_mean.clone()
    before_var = model.conv_block.bn1.running_var.clone()
    pol_train, win_train, score_train = nn_player.evaluate(non_term, model)
    assert model.training is True
    assert torch.equal(model.conv_block.bn1.running_mean, before_mean)
    assert torch.equal(model.conv_block.bn1.running_var, before_var)
    np.testing.assert_allclose(pol_train, eval_pol, atol=1e-6)
    assert win_train == pytest.approx(eval_win)
    assert score_train == pytest.approx(eval_score)


def test_match_defaults_to_headless_gui_false() -> None:
    sig = inspect.signature(match.Match.__init__)
    assert sig.parameters["gui"].default is False
