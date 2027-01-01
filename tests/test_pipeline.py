"""Phase 4 pipeline tests: SGF parsing, 8-fold symmetry, Match, and shards."""

from collections.abc import Sequence
import contextlib
import math
import pathlib
import random
import types
from typing import Any

import numpy as np
import pytest

import game
import generate_data
import macros
import match
import mcts_player
import nn_player
import train_net


def test_dihedral_symmetry_8_fold_bijection_and_action_invariance() -> None:
    """Verifies exact 8-fold spatial-policy bijection and PASS/COUPON lock."""
    state_game = game.Game(
        board_size=9,
        komi=5.5,
        gui=False,
        coupon_config=game.CouponConfig(
            top_coupon=8.0, coupon_step=0.5, num_coupons=16
        ),
    )
    # Build an asymmetric board position with non-trivial prev_board history.
    state_game.move(game.Action(macros.BLACK, macros.PLAY, 0, 1))
    state_game.move(game.Action(macros.WHITE, macros.PLAY, 2, 5))
    state_game.move(game.Action(macros.BLACK, macros.PLAY, 7, 3))
    state_game.move(game.Action(macros.WHITE, macros.COUPON))

    encoded = nn_player.get_nn_input(state_game)
    policy = np.zeros((macros.NUM_ACTIONS,), dtype=np.float32)
    policy[0 * 9 + 1] = 0.05
    policy[2 * 9 + 5] = 0.15
    policy[7 * 9 + 3] = 0.40
    policy[macros.PASS_ACTION_INDEX] = 0.13
    policy[macros.COUPON_ACTION_INDEX] = 0.27

    augmented = generate_data.augment_dihedral(encoded, policy)
    assert len(augmented) == 8

    # Identity symmetry (sym_idx=0) must still return an independent copy.
    assert not np.shares_memory(augmented[0][0], encoded)

    # All 8 transformed boards must be pairwise distinct for asymmetric input.
    unique_boards = {aug_state[0].tobytes() for aug_state, _ in augmented}
    assert len(unique_boards) == 8

    for sym_idx, (aug_state, aug_policy) in enumerate(augmented):
        assert aug_state.shape == (macros.INPUT_CHANNELS, 9, 9)
        assert aug_policy.shape == (macros.NUM_ACTIONS,)
        assert aug_state.dtype == np.float32
        assert aug_policy.dtype == np.float32
        assert aug_state.flags["C_CONTIGUOUS"]
        assert aug_policy.flags["C_CONTIGUOUS"]

        # Scalar metadata planes 4..8 must be invariant across all symmetries.
        np.testing.assert_allclose(aug_state[4:], encoded[4:], atol=1e-6)

        # PASS (81) and COUPON (82) must be strictly invariant.
        assert aug_policy[macros.PASS_ACTION_INDEX] == pytest.approx(0.13)
        assert aug_policy[macros.COUPON_ACTION_INDEX] == pytest.approx(0.27)
        assert float(np.sum(aug_policy)) == pytest.approx(1.0, abs=1e-6)

        # Verify exact coordinate bijection between stones and policy grid.
        board_pol = aug_policy[: macros.NUM_BOARD_POINTS].reshape(9, 9)
        black_coords = np.argwhere(aug_state[0] == 1.0)
        white_coords = np.argwhere(aug_state[1] == 1.0)
        assert len(black_coords) == 2
        assert len(white_coords) == 1
        black_pols = sorted(float(board_pol[r, c]) for r, c in black_coords)
        assert black_pols == pytest.approx([0.05, 0.40], abs=1e-6)
        wr, wc = white_coords[0]
        assert float(board_pol[wr, wc]) == pytest.approx(0.15, abs=1e-6)
        assert sym_idx in range(8)


def test_sgf_parsing_coupons_comment_isolation_and_remaining_score(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies SGF metadata, board+coupon moves, C[...] isolation, & scores."""
    # Includes PC[...]/GC[...] tags that end in 'C' and board plays + coupons.
    sgf_content = (
        "(;GM[1]FF[4]CA[UTF-8]AP[Roost:EnvGo]ST[2]PC[Online]GC[Test]\n"
        "RU[Chinese]SZ[9]KM[5.5]CT[6]CD[0.5]CN[4]\n"
        "PW[White]PB[Black]\n"
        ";B[zz]C[82 40,20 10,]\n"
        ";W[bc]C[11 30,82 20,]\n"
        ";B[zz]C[82 50,]\n"
        ";W[zz]C[82 50,]\n"
        ";B[zz]C[82 50,]\n"
        ";W[de]C[31 50,]\n"
        ";B[]C[81 50,]\n"
        ";W[]C[81 50,]\n"
        "RE[B+10.5])\n"
    )
    sgf_path = tmp_path / "envgo_game.sgf"
    sgf_path.write_text(sgf_content, encoding="utf-8")

    states, policies, wins, scores = generate_data.save(
        str(sgf_path), min_playouts=1, augment=False
    )
    assert states.shape == (8, macros.INPUT_CHANNELS, 9, 9)
    assert policies.shape == (8, macros.NUM_ACTIONS)
    assert wins.shape == (8,)
    assert scores.shape == (8,)

    # Black won by 10.5 -> win_target == +1.0, final_score == +10.5.
    np.testing.assert_allclose(wins, np.ones((8,), dtype=np.float32))

    # Policy parsed strictly from C[...]: ply 0 has 82:40, 20:10 -> 0.8, 0.2.
    assert policies[0, macros.COUPON_ACTION_INDEX] == pytest.approx(0.8)
    assert policies[0, 20] == pytest.approx(0.2)
    assert float(np.sum(policies[0])) == pytest.approx(1.0)
    # Board stone ;W[bc] at (1, 2) must appear on ply 2 opponent plane (ch 1).
    assert states[2, 1, 1, 2] == pytest.approx(1.0)

    # Verify remaining_score_target =
    # (final_score - (coupon_diff_at_ply - komi)) / 20.0 with komi = 5.5:
    # Ply 0 (B:zz +6.0): diff = 0.0   -> (10.5 - (0.0 - 5.5)) / 20.0  = +0.800
    # Ply 1 (W:bc):      diff = +6.0  -> (10.5 - (6.0 - 5.5)) / 20.0  = +0.500
    # Ply 2 (B:zz +5.5): diff = +6.0  -> (10.5 - (6.0 - 5.5)) / 20.0  = +0.500
    # Ply 3 (W:zz -5.0): diff = +11.5 -> (10.5 - (11.5 - 5.5)) / 20.0 = +0.225
    # Ply 4 (B:zz +4.5): diff = +6.5  -> (10.5 - (6.5 - 5.5)) / 20.0  = +0.475
    # Ply 5 (W:de):      diff = +11.0 -> (10.5 - (11.0 - 5.5)) / 20.0 = +0.250
    # Ply 6 (B pass):    diff = +11.0 -> (10.5 - (11.0 - 5.5)) / 20.0 = +0.250
    # Ply 7 (W pass):    diff = +11.0 -> (10.5 - (11.0 - 5.5)) / 20.0 = +0.250
    expected_scores = np.array(
        [0.8, 0.5, 0.5, 0.225, 0.475, 0.25, 0.25, 0.25],
        dtype=np.float32,
    )
    np.testing.assert_allclose(scores, expected_scores, atol=1e-6)

    # 8-fold augmentation expands 8 plies -> 64 samples with identical targets.
    aug_s, aug_p, aug_w, aug_sc = generate_data.save(
        str(sgf_path), min_playouts=1, augment=True
    )
    assert aug_s.shape == (64, macros.INPUT_CHANNELS, 9, 9)
    assert aug_p.shape == (64, macros.NUM_ACTIONS)
    assert aug_w.shape == (64,)
    assert aug_sc.shape == (64,)
    np.testing.assert_allclose(aug_sc[:8], np.full((8,), 0.8), atol=1e-6)

    # Resignation game with coupons: skipped when skip_resign=True, and emits
    # exact 0.0 score targets (NOT -coupon_diff / 20) when skip_resign=False.
    resign_sgf = tmp_path / "resign.sgf"
    resign_sgf.write_text(
        "(;GM[1]SZ[9]KM[7.5]CT[15]CD[0.5]CN[4]\n"
        ";B[zz]C[82 50,]\n"
        ";W[cc]C[20 50,]\n"
        "RE[B+R])\n",
        encoding="utf-8",
    )
    r_states, r_pols, r_wins, r_scores = generate_data.save(
        str(resign_sgf), min_playouts=1, skip_resign=True
    )
    assert len(r_states) == 0
    assert len(r_pols) == 0
    assert len(r_wins) == 0
    assert len(r_scores) == 0

    ri_states, _, ri_wins, ri_scores = generate_data.save(
        str(resign_sgf), min_playouts=1, skip_resign=False
    )
    assert len(ri_states) == 2
    np.testing.assert_allclose(ri_wins, [1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(ri_scores, [0.0, 0.0], atol=1e-6)

    # Draw RE[0] parses as win=0.0, remaining_score=0.0.
    draw_sgf = tmp_path / "draw.sgf"
    draw_sgf.write_text(
        "(;GM[1]SZ[9]KM[0]\n;B[]C[81 10,]\n;W[]C[81 10,]\nRE[0])\n",
        encoding="utf-8",
    )
    _, _, d_wins, d_scores = generate_data.save(
        str(draw_sgf), min_playouts=1, augment=False
    )
    np.testing.assert_allclose(d_wins, [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(d_scores, [0.0, 0.0], atol=1e-6)


def test_sgf_parsing_rejects_malformed_inputs(tmp_path: pathlib.Path) -> None:
    """Verifies SGF parser rejects bad coords, bad comments, and missing RE."""
    with pytest.raises(ValueError, match="RE"):
        generate_data.parse_sgf_result("(;GM[1]SZ[9];B[aa])")

    with pytest.raises(ValueError, match="out of range"):
        generate_data.parse_playout_comment("83 10,")

    with pytest.raises(ValueError, match="Duplicate"):
        generate_data.parse_playout_comment("82 10,82 5,")

    with pytest.raises(ValueError, match="Malformed"):
        generate_data.parse_playout_comment("bad_token")

    bad_coord = tmp_path / "bad_coord.sgf"
    bad_coord.write_text(
        "(;GM[1]SZ[9]KM[0]\n;B[jj]C[0 10,]\nRE[B+1])\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Invalid SGF move"):
        generate_data.save(str(bad_coord), min_playouts=1)


def test_end_to_end_sgf_shards_and_train_net_loader(
    tmp_path: pathlib.Path,
) -> None:
    """Tests read_from_sgf -> .npy shard -> train_net.load_numpy_shards."""
    sgf_dir = tmp_path / "sgfs"
    sgf_dir.mkdir()
    for idx in range(3):
        (sgf_dir / f"{idx}.sgf").write_text(
            "(;GM[1]SZ[9]KM[0]CT[4]CD[0.5]CN[2]\n"
            ";B[zz]C[82 20,]\n"
            ";W[zz]C[82 20,]\n"
            ";B[]C[81 20,]\n"
            ";W[]C[81 20,]\n"
            "RE[B+0.5])\n",
            encoding="utf-8",
        )
    shard_dir = tmp_path / "shards"
    shard_path = shard_dir / "games.npy"
    written = generate_data.read_from_sgf(
        str(sgf_dir),
        str(shard_path),
        min_playouts=1,
        augment=True,
        max_workers=1,
    )
    assert written == 96

    train_ex, val_ex = train_net.load_numpy_shards(
        str(shard_dir), train_split=0.7, seed=123
    )
    assert len(train_ex) + len(val_ex) == 96
    sample_state, sample_policy, sample_win, sample_score = (
        train_ex[0] if train_ex else val_ex[0]
    )
    assert sample_state.shape == (macros.INPUT_CHANNELS, 9, 9)
    assert sample_policy.shape == (macros.NUM_ACTIONS,)
    assert sample_win == pytest.approx(1.0)
    assert isinstance(sample_score, float)

    # Truncated 3-tuple shard (missing scores array) must fail fast.
    trunc_dir = tmp_path / "truncated"
    trunc_dir.mkdir()
    with open(trunc_dir / "legacy.npy", "wb") as fout:
        np.save(fout, np.zeros((2, 9, 9, 9), dtype=np.float32))
        np.save(fout, np.zeros((2, 83), dtype=np.float32))
        np.save(fout, np.ones((2,), dtype=np.float32))
    with pytest.raises(ValueError, match="Truncated 4-tuple shard"):
        train_net.load_numpy_shards(str(trunc_dir))


def test_python_match_envgo_records_4_tuple_targets() -> None:
    """Verifies match.Match records exact 4-tuple dual-head training targets."""

    def coupon_then_pass_eval(
        state: game.Game,
    ) -> tuple[Any, float, float]:
        priors = np.zeros((macros.NUM_ACTIONS,), dtype=np.float32)
        if state.remaining_coupons > 0:
            priors[macros.COUPON_ACTION_INDEX] = 1.0
        else:
            priors[macros.PASS_ACTION_INDEX] = 1.0
        return priors, 0.0, 0.0

    black = mcts_player.MCTSPlayer(
        9, macros.BLACK, coupon_then_pass_eval, playouts=8, eval_mode=True
    )
    white = mcts_player.MCTSPlayer(
        9, macros.WHITE, coupon_then_pass_eval, playouts=8, eval_mode=True
    )
    env_match = match.Match(
        black,
        white,
        board_size=9,
        komi=5.5,
        gui=False,
        save_data=True,
        coupon_config=game.CouponConfig(4.0, 0.5, 2),
    )
    winner = env_match.play()
    assert winner == macros.WHITE
    states, policies, wins, scores = env_match.get_train_data()
    assert states.shape == (4, macros.INPUT_CHANNELS, 9, 9)
    assert policies.shape == (4, macros.NUM_ACTIONS)
    np.testing.assert_allclose(wins, [-1.0, -1.0, -1.0, -1.0], atol=1e-6)
    # Final score = 0 + (4.0 - 3.5) - 5.5 = -5.0, so remaining score
    # (final_score - (diff - komi)) / 20 == (0.5 - diff) / 20 (komi-invariant).
    expected_rem = np.array(
        [
            (0.5 - 0.0) / 20.0,
            (0.5 - 4.0) / 20.0,
            (0.5 - 0.5) / 20.0,
            (0.5 - 0.5) / 20.0,
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(scores, expected_rem, atol=1e-6)


def _make_fake_train_doubles() -> tuple[Any, Any, Any, Any]:
    class _FakeTensor:
        """Minimal tensor double supporting ops used by train/val."""

        def __init__(self, val: float = 1.0) -> None:
            self._val = val

        def to(self, unused_dev: Any) -> "_FakeTensor":
            del unused_dev
            return self

        def reshape(self, *unused_shape: int) -> "_FakeTensor":
            del unused_shape
            return self

        def item(self) -> float:
            return self._val

        def detach(self) -> "_FakeTensor":
            return self

        def __add__(self, other: "_FakeTensor") -> "_FakeTensor":
            return _FakeTensor(self._val + other._val)

        def __mul__(self, scale: float) -> "_FakeTensor":
            return _FakeTensor(self._val * scale)

        def backward(self) -> None:
            return None

    class _FakeModel:
        """Minimal dual-head model double tracking optimizer steps."""

        def __init__(self) -> None:
            self.training = True
            self.weight = 0.0

        def train(self) -> None:
            self.training = True

        def eval(self) -> None:
            self.training = False

        def to(self, unused_dev: Any) -> "_FakeModel":
            del unused_dev
            return self

        def state_dict(self) -> dict[str, float]:
            return {"weight": self.weight}

        def load_state_dict(self, state_dict: dict[str, float]) -> None:
            self.weight = state_dict["weight"]

        def parameters(self) -> list[Any]:
            return [self]

        def __call__(
            self, unused_state: Any
        ) -> tuple[_FakeTensor, _FakeTensor, _FakeTensor]:
            del unused_state
            return _FakeTensor(), _FakeTensor(), _FakeTensor()

    class _FakeOptimizer:
        """Minimal optimizer double incrementing model.weight on step()."""

        def __init__(self, model: _FakeModel) -> None:
            self._model = model

        def zero_grad(self) -> None:
            return None

        def step(self) -> None:
            self._model.weight += 1.0

    class _FakeLoss:
        """Minimal dual-head loss double returning constant fake tensors."""

        def __call__(self, *unused_args: Any) -> _FakeTensor:
            del unused_args
            return _FakeTensor(0.5)

        def cross_entropy_loss(self, *unused_args: Any) -> _FakeTensor:
            del unused_args
            return _FakeTensor(0.2)

        def mse_loss(self, *unused_args: Any) -> _FakeTensor:
            del unused_args
            return _FakeTensor(0.2)

        def score_loss(self, *unused_args: Any) -> _FakeTensor:
            del unused_args
            return _FakeTensor(0.1)

    return _FakeTensor, _FakeModel, _FakeOptimizer, _FakeLoss


def test_train_net_exports_after_training_and_handles_empty_val(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """Verifies epochs=1 exports post-update weights and empty val works."""
    _FakeTensor, _FakeModel, _FakeOptimizer, _FakeLoss = (  # noqa: N806
        _make_fake_train_doubles()
    )

    saved_weights: list[float] = []
    script_calls: list[float] = []
    clip_norms: list[float] = []
    bool_checks = [0]

    def _fake_clip_grad_norm(unused_params: Any, max_norm: float) -> None:
        del unused_params
        clip_norms.append(float(max_norm))

    class _FakeBoolTensor:
        """Minimal boolean tensor double supporting device-side ops."""

        def __init__(self, flag: bool) -> None:
            self._flag = flag

        def all(self) -> "_FakeBoolTensor":
            return self

        def __invert__(self) -> "_FakeBoolTensor":
            return _FakeBoolTensor(not self._flag)

        def __or__(self, other: "_FakeBoolTensor") -> "_FakeBoolTensor":
            return _FakeBoolTensor(self._flag or other._flag)

        def __bool__(self) -> bool:
            bool_checks[0] += 1
            return self._flag

    class _FakeJit:
        """Minimal torch.jit namespace double."""

        @staticmethod
        def script(model_arg: _FakeModel) -> Any:
            """Returns a fake scripted module handle."""
            script_calls.append(model_arg.weight)

            class _Scripted:
                """Minimal scripted module double writing a marker file."""

                def save(self, path: str) -> None:
                    pathlib.Path(path).write_text("pt", encoding="utf-8")

            return _Scripted()

    class _FakeTorch:
        """Minimal torch namespace double for testing train_net."""

        jit = _FakeJit
        nn = types.SimpleNamespace(
            utils=types.SimpleNamespace(clip_grad_norm_=_fake_clip_grad_norm)
        )

        @staticmethod
        def zeros(
            shape: tuple[int, ...],
            dtype: Any = None,
            device: Any = None,
        ) -> _FakeBoolTensor:
            del shape, dtype, device
            return _FakeBoolTensor(False)

        @staticmethod
        def isfinite(val: _FakeTensor) -> _FakeBoolTensor:
            return _FakeBoolTensor(math.isfinite(val.item()))

        @staticmethod
        def device(name: str) -> str:
            return name

        @staticmethod
        def no_grad() -> Any:
            return contextlib.nullcontext()

        @staticmethod
        def save(state_dict: dict[str, float], path: str) -> None:
            saved_weights.append(state_dict["weight"])
            pathlib.Path(path).write_text("pth", encoding="utf-8")

    monkeypatch.setattr(_FakeTorch, "bool", bool, raising=False)
    monkeypatch.setattr(train_net, "torch", _FakeTorch)

    # 1. Empty val_examples (train_split=1.0) leaves val_examples empty.
    shard_dir = tmp_path / "one_game"
    shard_dir.mkdir()
    with open(shard_dir / "g.npy", "wb") as fout:
        np.save(fout, np.zeros((2, 9, 9, 9), dtype=np.float32))
        np.save(fout, np.zeros((2, 83), dtype=np.float32))
        np.save(fout, np.ones((2,), dtype=np.float32))
        np.save(fout, np.zeros((2,), dtype=np.float32))
    train_examples, val_examples = train_net.load_numpy_shards(
        str(shard_dir), train_split=1.0, seed=7
    )
    assert len(train_examples) == 2
    assert len(val_examples) == 0

    # 2. train(..., epochs=1) must run optimizer.step() BEFORE exporting.
    model = _FakeModel()
    optimizer = _FakeOptimizer(model)
    batch = (_FakeTensor(), _FakeTensor(), _FakeTensor(), _FakeTensor())
    save_prefix = str(tmp_path / "ckpt" / "envgo_")
    train_net.train(
        trainset=[batch],
        valset=[],
        model=model,
        loss_fn=_FakeLoss(),
        optimizer=optimizer,
        save_name=save_prefix,
        logger=None,
        epochs=1,
        samples_per_epoch=5,
        device="cpu",
    )
    assert saved_weights == [1.0]
    assert script_calls == [1.0]
    assert clip_norms == [train_net.DEFAULT_MAX_GRAD_NORM]
    assert pathlib.Path(f"{save_prefix}0.pth").exists()
    assert pathlib.Path(f"{save_prefix}0.pt").exists()

    _check_best_epoch_and_nan(
        tmp_path,
        (_FakeTensor, _FakeModel, _FakeOptimizer, _FakeLoss),
        batch,
        saved_weights,
        script_calls,
        bool_checks,
    )


def _check_best_epoch_and_nan(
    tmp_path: pathlib.Path,
    doubles: tuple[Any, Any, Any, Any],
    batch: tuple[Any, ...],
    saved_weights: list[float],
    script_calls: list[float],
    bool_checks: list[int],
) -> None:
    fake_tensor, fake_model, fake_optimizer, fake_loss = doubles

    class _RisingValLoss(fake_loss):
        """Loss double with rising validation loss and call tracking."""

        def __init__(self) -> None:
            self.val_calls = 0

        def cross_entropy_loss(self, *unused_args: Any) -> Any:
            del unused_args
            self.val_calls += 1
            return fake_tensor(0.2 * self.val_calls)

    saved_weights.clear()
    script_calls.clear()
    bool_checks[0] = 0
    best_model = fake_model()
    best_prefix = str(tmp_path / "ckpt" / "best_")
    rising_loss = _RisingValLoss()
    train_net.train(
        trainset=[batch, batch],
        valset=[batch],
        model=best_model,
        loss_fn=rising_loss,
        optimizer=fake_optimizer(best_model),
        save_name=best_prefix,
        logger=None,
        epochs=2,
        samples_per_epoch=5,
        device="cpu",
    )
    assert rising_loss.val_calls == 2
    assert bool_checks[0] == 2
    assert saved_weights == [2.0]
    assert script_calls == [2.0]
    assert pathlib.Path(f"{best_prefix}0.pt").exists()
    assert not pathlib.Path(f"{best_prefix}1.pt").exists()

    class _NanLoss(fake_loss):
        """Loss double returning NaN."""

        def __call__(self, *unused_args: Any) -> Any:
            del unused_args
            return fake_tensor(float("nan"))

    saved_weights.clear()
    script_calls.clear()
    nan_model = fake_model()
    nan_prefix = str(tmp_path / "ckpt" / "nan_")
    with pytest.raises(ValueError, match="Non-finite training loss"):
        train_net.train(
            trainset=[batch],
            valset=[],
            model=nan_model,
            loss_fn=_NanLoss(),
            optimizer=fake_optimizer(nan_model),
            save_name=nan_prefix,
            logger=None,
            epochs=1,
            samples_per_epoch=5,
            device="cpu",
        )
    assert saved_weights == []
    assert script_calls == []
    assert not pathlib.Path(f"{nan_prefix}0.pth").exists()
    assert not pathlib.Path(f"{nan_prefix}0.pt").exists()


def test_train_net_cli_and_source_contracts() -> None:
    """Verifies train_net CLI flags and absence of hardcoded checkpoints."""
    parser = train_net.build_arg_parser()
    parsed = parser.parse_args(
        [
            "--data-dir",
            "/tmp/data",
            "--save-name",
            "/tmp/ckpt/model",
            "--epochs",
            "3",
            "--lambda-score",
            "0.75",
            "--augment",
        ]
    )
    assert parsed.data_dir == "/tmp/data"
    assert parsed.save_name == "/tmp/ckpt/model"
    assert parsed.checkpoint is None
    assert parsed.epochs == 3
    assert parsed.lambda_score == pytest.approx(0.75)
    assert parsed.augment is True
    assert parsed.amp is False
    assert parsed.export_onnx is False
    amp_parsed = parser.parse_args(
        [
            "--data-dir",
            "/tmp/d",
            "--save-name",
            "/tmp/m",
            "--amp",
            "--export-onnx",
        ]
    )
    assert amp_parsed.amp is True
    assert amp_parsed.export_onnx is True

    train_source = pathlib.Path(train_net.__file__).read_text(encoding="utf-8")
    assert "net10.pth" not in train_source
    assert "next(iterator)" in train_source
    assert "torch.jit.script" in train_source


def test_skip_after_pass_omits_passes_ge_one_targets(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies skip_after_pass drops passes >= 1 rows in save/read/CLI."""
    sgf_dir = tmp_path / "sgfs"
    sgf_dir.mkdir()
    sgf_path = sgf_dir / "0.sgf"
    sgf_path.write_text(
        "(;GM[1]SZ[9]KM[0]\n"
        ";B[cc]C[20 50,]\n"
        ";W[]C[81 50,]\n"
        ";B[ee]C[40 50,]\n"
        ";W[]C[81 50,]\n"
        ";B[]C[81 50,]\n"
        "RE[B+81])\n",
        encoding="utf-8",
    )

    # Default keeps all 5 plies (passes == 0, 0, 1, 0, 1).
    all_s, _, _, _ = generate_data.save(
        str(sgf_path), min_playouts=1, augment=False
    )
    assert all_s.shape[0] == 5

    # skip_after_pass=True omits plies 2 (;B[ee] after ;W[]) and 4 (;B[] after
    # ;W[]), keeping plies 0, 1, and 3.
    filt_s, filt_p, filt_w, filt_sc = generate_data.save(
        str(sgf_path), min_playouts=1, augment=False, skip_after_pass=True
    )
    assert filt_s.shape[0] == 3
    assert filt_p.shape[0] == 3
    assert filt_w.shape[0] == 3
    assert filt_sc.shape[0] == 3
    assert filt_p[0, 20] == pytest.approx(1.0)
    assert filt_p[1, macros.PASS_ACTION_INDEX] == pytest.approx(1.0)
    assert filt_p[2, macros.PASS_ACTION_INDEX] == pytest.approx(1.0)
    assert np.allclose(filt_p[:, 40], 0.0)

    # Both single-process and multi-process read_from_sgf honor skip_after_pass.
    for workers in (1, 2):
        out_path = tmp_path / f"shard_w{workers}.npy"
        written = generate_data.read_from_sgf(
            str(sgf_dir),
            str(out_path),
            min_playouts=1,
            augment=True,
            max_workers=workers,
            skip_after_pass=True,
        )
        assert written == 3 * 8

    # CLI --skip-after-pass wires through end-to-end.
    cli_out = tmp_path / "cli_shard.npy"
    generate_data.main(
        [
            "read_from_sgf",
            str(sgf_dir),
            str(cli_out),
            "--min-playouts",
            "1",
            "--no-augment",
            "--max-workers",
            "1",
            "--skip-after-pass",
        ]
    )
    with cli_out.open("rb") as fin:
        cli_states = np.load(fin)
    assert cli_states.shape[0] == 3


def _write_tagged_shard(
    path: pathlib.Path,
    block_sizes: Sequence[int],
    start_id: int = 0,
) -> int:
    """Writes tagged 4-tuple shard blocks and returns the next row ID."""
    next_id = start_id
    with path.open("wb") as fout:
        for size in block_sizes:
            ids = np.arange(next_id, next_id + size, dtype=np.float32)
            states = np.zeros(
                (
                    size,
                    macros.INPUT_CHANNELS,
                    macros.BOARD_SIZE,
                    macros.BOARD_SIZE,
                ),
                dtype=np.float32,
            )
            policies = np.zeros((size, macros.NUM_ACTIONS), dtype=np.float32)
            if size > 0:
                states[:, 0, 0, 0] = ids
                policies[:, 0] = ids
            wins = ids.copy()
            scores = (ids + np.float32(0.25)).astype(np.float32)
            np.save(fout, states)
            np.save(fout, policies)
            np.save(fout, wins)
            np.save(fout, scores)
            next_id += size
    return next_id


def test_load_numpy_shards_subsampling_releases_dropped_rows(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies subsampling drops unkept rows from backing array storage."""
    state_row_bytes = (
        macros.INPUT_CHANNELS * macros.BOARD_SIZE * macros.BOARD_SIZE * 4
    )
    policy_row_bytes = macros.NUM_ACTIONS * 4

    multi_dir = tmp_path / "multi"
    multi_dir.mkdir()
    _write_tagged_shard(multi_dir / "s0.npy", [50, 50])
    _write_tagged_shard(multi_dir / "s1.npy", [50, 50], start_id=100)

    train_ex, val_ex = train_net.load_numpy_shards(
        str(multi_dir),
        train_split=0.7,
        sample_include_prob=0.1,
        seed=123,
    )
    assert isinstance(train_ex, train_net.ShardExamples)
    assert isinstance(val_ex, train_net.ShardExamples)
    assert isinstance(train_ex, Sequence)
    assert 0 < len(train_ex) < 200
    assert 0 < len(val_ex) < 200
    assert len(train_ex) + len(val_ex) < 60

    for split in (train_ex, val_ex):
        assert split.states.base is None
        assert split.policies.base is None
        assert split.wins.base is None
        assert split.scores.base is None
        assert split.states.flags["C_CONTIGUOUS"]
        assert split.policies.flags["C_CONTIGUOUS"]
        assert split.wins.flags["C_CONTIGUOUS"]
        assert split.scores.flags["C_CONTIGUOUS"]
        assert split.states.dtype == np.float32
        assert split.policies.dtype == np.float32
        assert split.wins.dtype == np.float32
        assert split.scores.dtype == np.float32
        assert split.states.nbytes == len(split) * state_row_bytes
        assert split.policies.nbytes == len(split) * policy_row_bytes
        assert split.wins.nbytes == len(split) * 4
        assert split.scores.nbytes == len(split) * 4

        sample_state, sample_policy, sample_win, sample_score = split[0]
        assert sample_state.base is split.states
        assert sample_state.base.nbytes == len(split) * state_row_bytes
        assert sample_policy.base is split.policies
        assert sample_policy.base.nbytes == len(split) * policy_row_bytes
        assert isinstance(sample_win, float)
        assert isinstance(sample_score, float)

    # Single-chunk subsampling must also release dropped rows.
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    _write_tagged_shard(single_dir / "one.npy", [100])
    single_train, single_val = train_net.load_numpy_shards(
        str(single_dir),
        train_split=1.0,
        sample_include_prob=0.1,
        seed=123,
    )
    assert 0 < len(single_train) < 40
    assert len(single_val) == 0
    assert single_train.states.base is None
    assert single_train.states.nbytes == len(single_train) * state_row_bytes
    assert single_train.states.nbytes < 100 * state_row_bytes


def test_load_numpy_shards_stable_hash_split_and_filter(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies stable hash split across seeds and skips non-shard files."""
    shard_dir = tmp_path / "parity"
    shard_dir.mkdir()
    blocks_a = [4, 0, 7]
    blocks_b = [9, 5]
    mid_id = _write_tagged_shard(shard_dir / "a.npy", blocks_a, start_id=0)
    _write_tagged_shard(shard_dir / "b.npy", blocks_b, start_id=mid_id)
    # Non-.npy files and quarantined shards must be ignored.
    (shard_dir / "notes.txt").write_text("ignore me\n", encoding="utf-8")
    q_dir = shard_dir / "quarantined"
    q_dir.mkdir()
    _write_tagged_shard(q_dir / "bad.npy", [6], start_id=999)

    # Different seeds produce the exact same train/val game split at prob=1.0.
    tr_s1, val_s1 = train_net.load_numpy_shards(
        str(shard_dir), train_split=0.7, sample_include_prob=1.0, seed=123
    )
    tr_s2, val_s2 = train_net.load_numpy_shards(
        str(shard_dir), train_split=0.7, sample_include_prob=1.0, seed=999
    )
    assert [item[2] for item in tr_s1] == [item[2] for item in tr_s2]
    assert [item[2] for item in val_s1] == [item[2] for item in val_s2]

    named_blocks = [
        ("a.npy", blocks_a),
        ("b.npy", blocks_b),
    ]
    for prob in (1.0, 0.35):
        ref_rng = random.Random(123)
        ref_train_ids: list[float] = []
        ref_val_ids: list[float] = []
        next_id = 0
        for shard_name, blocks in named_blocks:
            for rec_idx, size in enumerate(blocks):
                is_train = train_net._assign_train_split(
                    shard_name, rec_idx, 0.7
                )
                target = ref_train_ids if is_train else ref_val_ids
                for offset in range(size):
                    if ref_rng.random() < prob:
                        target.append(float(next_id + offset))
                next_id += size

        train_ex, val_ex = train_net.load_numpy_shards(
            str(shard_dir),
            train_split=0.7,
            sample_include_prob=prob,
            seed=123,
        )
        assert [float(item[0][0, 0, 0]) for item in train_ex] == ref_train_ids
        assert [float(item[0][0, 0, 0]) for item in val_ex] == ref_val_ids
        assert [item[2] for item in train_ex] == ref_train_ids
        assert [item[3] for item in val_ex] == [
            row_id + 0.25 for row_id in ref_val_ids
        ]
        for item in (*train_ex, *val_ex):
            assert isinstance(item[2], float)
            assert isinstance(item[3], float)


def test_apply_batch_dihedral_matches_numpy_reference() -> None:
    """Verifies batched PyTorch D4 transforms match generate_data exactly."""
    torch_mod = pytest.importorskip("torch")
    rng = np.random.default_rng(7)
    base_state = rng.normal(
        size=(macros.INPUT_CHANNELS, macros.BOARD_SIZE, macros.BOARD_SIZE)
    ).astype(np.float32)
    base_policy = rng.random(size=(macros.NUM_ACTIONS,)).astype(np.float32)
    base_policy /= base_policy.sum()

    states_batch = torch_mod.from_numpy(np.repeat(base_state[None], 8, axis=0))
    pol_batch = torch_mod.from_numpy(np.repeat(base_policy[None], 8, axis=0))
    sym_indices = torch_mod.arange(8, dtype=torch_mod.long)
    aug_states, aug_policies = train_net.apply_batch_dihedral(
        states_batch, pol_batch, sym_indices=sym_indices
    )
    for sym_idx in range(8):
        ref_state, ref_policy = generate_data.apply_dihedral_symmetry(
            base_state, base_policy, sym_idx
        )
        np.testing.assert_allclose(
            aug_states[sym_idx].numpy(), ref_state, atol=1e-6
        )
        np.testing.assert_allclose(
            aug_policies[sym_idx].numpy(), ref_policy, atol=1e-6
        )
        pass_idx = macros.PASS_ACTION_INDEX
        coupon_idx = macros.COUPON_ACTION_INDEX
        got_pass = aug_policies[sym_idx, pass_idx].item()
        got_coupon = aug_policies[sym_idx, coupon_idx].item()
        assert got_pass == pytest.approx(float(base_policy[pass_idx]))
        assert got_coupon == pytest.approx(float(base_policy[coupon_idx]))


def test_load_numpy_shards_deduplicates_legacy_8x_shards(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies legacy_before_gen keeps identity rows [::8] for old shards."""
    shard_dir = tmp_path / "mixed"
    shard_dir.mkdir()
    # Legacy gen_0150.npy has 2 positions * 8 dihedral rows = 16 rows.
    _write_tagged_shard(shard_dir / "gen_0150.npy", [16], start_id=0)
    # New gen_0151.npy has 2 unaugmented rows.
    _write_tagged_shard(shard_dir / "gen_0151.npy", [2], start_id=100)

    train_ex, val_ex = train_net.load_numpy_shards(
        str(shard_dir),
        train_split=1.0,
        sample_include_prob=1.0,
        seed=7,
        legacy_before_gen=151,
    )
    assert len(val_ex) == 0
    assert [item[2] for item in train_ex] == [0.0, 8.0, 100.0, 101.0]
    assert train_ex.states.base is None
    assert train_ex.states.flags["C_CONTIGUOUS"]

    # Single 8-row legacy game must still release the 8-row parent array.
    single_dir = tmp_path / "single_legacy"
    single_dir.mkdir()
    _write_tagged_shard(single_dir / "gen_0005.npy", [8], start_id=10)
    single_tr, _ = train_net.load_numpy_shards(
        str(single_dir), train_split=1.0, legacy_before_gen=6
    )
    assert [item[2] for item in single_tr] == [10.0]
    assert single_tr.states.base is None
    assert single_tr.states.flags["C_CONTIGUOUS"]

    parsed = train_net.build_arg_parser().parse_args(
        [
            "--data-dir",
            "/tmp/d",
            "--save-name",
            "/tmp/m",
            "--legacy-before-gen",
            "151",
        ]
    )
    assert parsed.legacy_before_gen == 151


def test_tensor_batch_loader_slices_and_handles_empty(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies TensorBatchLoader batch counts and shuffled row coverage."""
    torch_mod = pytest.importorskip("torch")
    shard_dir = tmp_path / "tbl"
    shard_dir.mkdir()
    _write_tagged_shard(shard_dir / "g.npy", [5])
    train_ex, val_ex = train_net.load_numpy_shards(
        str(shard_dir), train_split=1.0
    )
    torch_mod.manual_seed(0)
    loader = train_net.TensorBatchLoader(
        train_ex, batch_size=2, shuffle=True, device=torch_mod.device("cpu")
    )
    assert len(loader) == 3
    seen: list[float] = []
    for states_b, pol_b, win_b, sc_b in loader:
        assert states_b.shape[1:] == (9, 9, 9)
        assert pol_b.shape[1:] == (83,)
        assert win_b.shape == sc_b.shape
        seen.extend(win_b.tolist())
    assert sorted(seen) == [0.0, 1.0, 2.0, 3.0, 4.0]

    empty_loader = train_net.TensorBatchLoader(
        val_ex, batch_size=2, shuffle=False, device=torch_mod.device("cpu")
    )
    assert len(empty_loader) == 0
    assert list(empty_loader) == []

    # start_train rejects an empty validation split when train_split < 1.0.
    val_dir = tmp_path / "no_val"
    val_dir.mkdir()
    _write_tagged_shard(val_dir / "only_train.npy", [4])
    cfg = train_net.TrainConfig(
        data_dir=str(val_dir),
        save_name=str(tmp_path / "out_"),
        train_split=0.999999999,
        epochs=1,
        samples_per_epoch=1,
        log_dir=None,
    )
    with pytest.raises(ValueError, match="No validation examples"):
        train_net.start_train(cfg)


def _assert_empty_shard_examples(examples: train_net.ShardExamples) -> None:
    """Checks canonical empty float32 shapes and bounds on ShardExamples."""
    expected_state_shape = (
        0,
        macros.INPUT_CHANNELS,
        macros.BOARD_SIZE,
        macros.BOARD_SIZE,
    )
    assert len(examples) == 0
    assert not examples
    assert examples.states.shape == expected_state_shape
    assert examples.policies.shape == (0, macros.NUM_ACTIONS)
    assert examples.wins.shape == (0,)
    assert examples.scores.shape == (0,)
    assert examples.states.dtype == np.float32
    assert examples.policies.dtype == np.float32
    assert examples.wins.dtype == np.float32
    assert examples.scores.dtype == np.float32
    assert examples.states.nbytes == 0
    with pytest.raises(IndexError):
        _ = examples[0]
    with pytest.raises(IndexError):
        _ = examples[-1]
    sliced_empty = examples[:]
    assert len(sliced_empty) == 0
    assert sliced_empty.states.shape == expected_state_shape


def test_shard_examples_empty_splits_and_single_chunk_reuse(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies empty splits return canonical arrays and reuse 1 chunk."""
    shard_dir = tmp_path / "empty_splits"
    shard_dir.mkdir()
    _write_tagged_shard(shard_dir / "one.npy", [5])

    full_train, empty_val = train_net.load_numpy_shards(
        str(shard_dir), train_split=1.0, seed=123
    )
    assert len(full_train) == 5
    _assert_empty_shard_examples(empty_val)

    empty_train, full_val = train_net.load_numpy_shards(
        str(shard_dir), train_split=0.0, seed=123
    )
    _assert_empty_shard_examples(empty_train)
    assert len(full_val) == 5

    zero_train, zero_val = train_net.load_numpy_shards(
        str(shard_dir), train_split=0.5, sample_include_prob=0.0, seed=123
    )
    _assert_empty_shard_examples(zero_train)
    _assert_empty_shard_examples(zero_val)

    # Single-chunk construction reuses contiguous float32 arrays directly.
    raw_states = np.zeros(
        (3, macros.INPUT_CHANNELS, macros.BOARD_SIZE, macros.BOARD_SIZE),
        dtype=np.float32,
    )
    raw_policies = np.zeros((3, macros.NUM_ACTIONS), dtype=np.float32)
    raw_wins = np.array([1.0, -1.0, 0.0], dtype=np.float32)
    raw_scores = np.array([0.5, -0.5, 0.0], dtype=np.float32)
    reused = train_net.ShardExamples.from_chunks(
        [(raw_states, raw_policies, raw_wins, raw_scores)]
    )
    assert reused.states is raw_states
    assert reused.policies is raw_policies
    assert reused.wins is raw_wins
    assert reused.scores is raw_scores


def test_shard_examples_negative_slice_and_bounds_indexing(
    tmp_path: pathlib.Path,
) -> None:
    """Verifies negative, slice, out-of-bounds indexing, and float targets."""
    shard_dir = tmp_path / "indexing"
    shard_dir.mkdir()
    _write_tagged_shard(shard_dir / "one.npy", [5])
    examples, _ = train_net.load_numpy_shards(
        str(shard_dir), train_split=1.0, seed=123
    )

    first_s, first_p, first_w, first_sc = examples[-5]
    last_s, last_p, last_w, last_sc = examples[-1]
    assert float(first_s[0, 0, 0]) == pytest.approx(0.0)
    assert float(first_p[0]) == pytest.approx(0.0)
    assert first_w == pytest.approx(0.0)
    assert first_sc == pytest.approx(0.25)
    assert isinstance(first_w, float)
    assert isinstance(first_sc, float)
    assert float(last_s[0, 0, 0]) == pytest.approx(4.0)
    assert float(last_p[0]) == pytest.approx(4.0)
    assert last_w == pytest.approx(4.0)
    assert last_sc == pytest.approx(4.25)
    assert isinstance(last_w, float)
    assert isinstance(last_sc, float)

    with pytest.raises(IndexError):
        _ = examples[5]
    with pytest.raises(IndexError):
        _ = examples[-6]

    mid = examples[1:4]
    assert isinstance(mid, train_net.ShardExamples)
    assert len(mid) == 3
    assert mid.states.base is None
    assert mid.states.flags["C_CONTIGUOUS"]
    assert [item[2] for item in mid] == [1.0, 2.0, 3.0]
    assert all(
        isinstance(item[2], float) and isinstance(item[3], float)
        for item in mid
    )

    reversed_ex = examples[::-1]
    assert len(reversed_ex) == 5
    assert reversed_ex.states.base is None
    assert reversed_ex.states.flags["C_CONTIGUOUS"]
    assert [item[2] for item in reversed_ex] == [4.0, 3.0, 2.0, 1.0, 0.0]

    _assert_empty_shard_examples(examples[10:20])

    with pytest.raises(ValueError, match="Mismatched example counts"):
        train_net.ShardExamples(
            examples.states,
            examples.policies[:2],
            examples.wins,
            examples.scores,
        )


def test_start_train_rejects_empty_train_split(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checks start_train rejects empty train splits and 0% subsampling."""
    shard_dir = tmp_path / "empty_train"
    shard_dir.mkdir()
    _write_tagged_shard(shard_dir / "g.npy", [3])

    fake_torch = types.SimpleNamespace(
        manual_seed=lambda _seed: None,
        cuda=types.SimpleNamespace(is_available=lambda: False),
        device=lambda name: types.SimpleNamespace(type=name),
    )
    monkeypatch.setattr(train_net, "torch", fake_torch)
    monkeypatch.setattr(train_net, "net", object())

    for train_split, include_prob, seed in (
        (0.0, 1.0, 7),
        (0.85, 0.0, 1),
    ):
        cfg = train_net.TrainConfig(
            data_dir=str(shard_dir),
            save_name=str(tmp_path / "out_"),
            train_split=train_split,
            sample_include_prob=include_prob,
            seed=seed,
            epochs=1,
            samples_per_epoch=1,
            log_dir=None,
        )
        with pytest.raises(ValueError, match="No training examples"):
            train_net.start_train(cfg)


def test_build_optimizer_skips_weight_decay_on_1d_params() -> None:
    """Checks Conv2d/Linear weights decay while biases and BN weights do not."""
    torch_mod = pytest.importorskip("torch")
    net_mod = pytest.importorskip("net")

    model = net_mod.Net(macros.BOARD_SIZE, num_filters=8, num_blocks=1)
    model.conv_block.conv1.bias.requires_grad = False
    optimizer = train_net.build_optimizer(
        model, lr=1e-3, weight_decay=3e-5, momentum=0.9
    )

    assert len(optimizer.param_groups) == 2
    decay_group, no_decay_group = optimizer.param_groups
    assert decay_group["weight_decay"] == pytest.approx(3e-5)
    assert no_decay_group["weight_decay"] == pytest.approx(0.0)
    assert decay_group["lr"] == pytest.approx(1e-3)
    assert decay_group["momentum"] == pytest.approx(0.9)

    decay_ids = {id(p) for p in decay_group["params"]}
    no_decay_ids = {id(p) for p in no_decay_group["params"]}
    assert decay_ids.isdisjoint(no_decay_ids)
    assert id(model.conv_block.conv1.bias) not in no_decay_ids

    for mod in model.modules():
        if isinstance(mod, (torch_mod.nn.Conv2d, torch_mod.nn.Linear)):
            assert id(mod.weight) in decay_ids
            if mod.bias is not None and mod.bias.requires_grad:
                assert id(mod.bias) in no_decay_ids
        if isinstance(mod, torch_mod.nn.BatchNorm2d):
            assert id(mod.weight) in no_decay_ids
            assert id(mod.bias) in no_decay_ids

    with pytest.raises(ValueError, match="weight_decay"):
        train_net.build_optimizer(model, lr=1e-3, weight_decay=-1e-4)


def test_max_grad_norm_validation_and_disable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checks max_grad_norm default, validation, and 0 disable."""
    default_clip = train_net.DEFAULT_MAX_GRAD_NORM
    assert default_clip == pytest.approx(50.0)

    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_grad_norm"):
            train_net.train(
                trainset=[],
                valset=[],
                model=object(),
                loss_fn=object(),
                optimizer=object(),
                save_name="/tmp/m",
                logger=None,
                epochs=0,
                max_grad_norm=bad,
            )
        with pytest.raises(ValueError, match="max_grad_norm"):
            train_net.start_train(
                train_net.TrainConfig(
                    data_dir="/tmp/d",
                    save_name="/tmp/m",
                    max_grad_norm=bad,
                )
            )
        with pytest.raises(SystemExit, match="max_grad_norm"):
            train_net.main(
                [
                    "--data-dir",
                    "/tmp/d",
                    "--save-name",
                    "/tmp/m",
                    f"--max-grad-norm={bad}",
                ]
            )

    events: list[tuple[str, float | None]] = []

    class _LossDouble:
        def backward(self) -> None:
            events.append(("backward", None))

    class _ModelDouble:
        def parameters(self) -> list[object]:
            return []

    class _OptDouble:
        def step(self) -> None:
            events.append(("opt_step", None))

    class _ScalerDouble:
        def scale(self, loss: _LossDouble) -> _LossDouble:
            events.append(("scale", None))
            return loss

        def unscale_(self, unused_opt: object) -> None:
            del unused_opt
            events.append(("unscale", None))

        def step(self, unused_opt: object) -> None:
            del unused_opt
            events.append(("scaler_step", None))

        def update(self) -> None:
            events.append(("scaler_update", None))

    def _fake_clip(unused_params: object, max_norm: float) -> None:
        del unused_params
        events.append(("clip", float(max_norm)))

    fake_torch = types.SimpleNamespace(
        nn=types.SimpleNamespace(
            utils=types.SimpleNamespace(clip_grad_norm_=_fake_clip)
        )
    )
    monkeypatch.setattr(train_net, "torch", fake_torch)

    # Positive max_grad_norm clips gradients (after unscale_ under GradScaler).
    train_net._optimizer_step(
        _LossDouble(), _ModelDouble(), _OptDouble(), None, max_grad_norm=12.5
    )
    assert events == [
        ("backward", None),
        ("clip", 12.5),
        ("opt_step", None),
    ]

    events.clear()
    train_net._optimizer_step(
        _LossDouble(),
        _ModelDouble(),
        _OptDouble(),
        _ScalerDouble(),
        max_grad_norm=12.5,
    )
    assert events == [
        ("scale", None),
        ("backward", None),
        ("unscale", None),
        ("clip", 12.5),
        ("scaler_step", None),
        ("scaler_update", None),
    ]

    # max_grad_norm == 0.0 skips clipping in both plain and AMP paths.
    events.clear()
    train_net._optimizer_step(
        _LossDouble(), _ModelDouble(), _OptDouble(), None, max_grad_norm=0.0
    )
    assert events == [("backward", None), ("opt_step", None)]

    events.clear()
    train_net._optimizer_step(
        _LossDouble(),
        _ModelDouble(),
        _OptDouble(),
        _ScalerDouble(),
        max_grad_norm=0.0,
    )
    assert events == [
        ("scale", None),
        ("backward", None),
        ("scaler_step", None),
        ("scaler_update", None),
    ]


def test_max_grad_norm_forwards_from_main_to_train_epoch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checks max_grad_norm flows from main through start_train to epoch."""

    class _StubModel:
        def to(self, unused_device: Any) -> "_StubModel":
            del unused_device
            return self

        def state_dict(self) -> dict[str, Any]:
            return {}

    fake_torch = types.SimpleNamespace(
        device=lambda name: types.SimpleNamespace(type=name),
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )
    fake_net = types.SimpleNamespace(
        build_net=lambda *_args: _StubModel(),
        AlphaLoss=lambda **_kwargs: object(),
    )
    real_start_train = train_net.start_train
    seen_cfg: list[float] = []
    seen_epoch: list[float] = []

    def _spy_start_train(config: train_net.TrainConfig) -> None:
        seen_cfg.append(config.max_grad_norm)
        real_start_train(config)

    def _spy_epoch(*unused_args: Any, **kwargs: Any) -> float:
        del unused_args
        seen_epoch.append(float(kwargs["max_grad_norm"]))
        return 0.5

    monkeypatch.setattr(train_net, "torch", fake_torch)
    monkeypatch.setattr(train_net, "net", fake_net)
    monkeypatch.setattr(train_net, "tensorboard", None)
    monkeypatch.setattr(train_net, "start_train", _spy_start_train)
    monkeypatch.setattr(train_net, "_run_train_epoch", _spy_epoch)
    monkeypatch.setattr(
        train_net, "load_numpy_shards", lambda **_kwargs: ([1], [1])
    )
    monkeypatch.setattr(
        train_net, "TensorBatchLoader", lambda examples, **_kwargs: examples
    )
    monkeypatch.setattr(
        train_net, "build_optimizer", lambda *_args, **_kwargs: object()
    )
    monkeypatch.setattr(train_net, "val", lambda *_args, **_kwargs: 0.5)
    monkeypatch.setattr(
        train_net, "save_trace", lambda *_args, **_kwargs: ("p.pth", "p.pt")
    )

    base_argv = [
        "--data-dir",
        str(tmp_path),
        "--save-name",
        str(tmp_path / "m_"),
        "--epochs",
        "1",
    ]
    train_net.main(base_argv)
    train_net.main([*base_argv, "--max-grad-norm", "0"])
    train_net.main([*base_argv, "--max-grad-norm", "12.5"])

    expected = [train_net.DEFAULT_MAX_GRAD_NORM, 0.0, 12.5]
    assert seen_cfg == pytest.approx(expected)
    assert seen_epoch == pytest.approx(expected)


def test_save_trace_and_save_onnx_clean_temp_files_on_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checks save_trace and save_onnx write atomically and clean .tmp."""
    devices: list[str] = []

    class _Model:
        def __init__(self) -> None:
            self.training = True

        def eval(self) -> None:
            self.training = False

        def train(self) -> None:
            self.training = True

        def to(self, dev: str) -> "_Model":
            devices.append(dev)
            return self

        def state_dict(self) -> dict[str, int]:
            return {"w": 1}

    class _FailScripted:
        def save(self, path: str) -> None:
            pathlib.Path(path).write_text("partial-pt", encoding="utf-8")
            raise RuntimeError("pt write failed")

    def _fake_save(unused_sd: object, path: str) -> None:
        del unused_sd
        assert path.endswith(".pth.tmp")
        pathlib.Path(path).write_text("new-pth", encoding="utf-8")

    def _fake_onnx_export(
        unused_model: object,
        unused_args: object,
        path: str,
        **unused_kw: Any,
    ) -> None:
        del unused_model, unused_args, unused_kw
        assert path.endswith(".onnx.tmp")
        pathlib.Path(path).write_text("partial-onnx", encoding="utf-8")
        raise RuntimeError("onnx write failed")

    fake_torch = types.SimpleNamespace(
        device=lambda name: name,
        float32="f32",
        zeros=lambda shape, dtype=None: (shape, dtype),
        no_grad=contextlib.nullcontext,
        save=_fake_save,
        jit=types.SimpleNamespace(script=lambda _m: _FailScripted()),
        onnx=types.SimpleNamespace(export=_fake_onnx_export),
    )
    monkeypatch.setattr(train_net, "torch", fake_torch)
    monkeypatch.setattr(train_net.importlib.util, "find_spec", lambda _n: True)

    prefix = str(tmp_path / "m_")
    pth_path = tmp_path / "m_0.pth"
    pt_path = tmp_path / "m_0.pt"
    pth_path.write_text("old-pth", encoding="utf-8")
    pt_path.write_text("old-pt", encoding="utf-8")
    model = _Model()
    with pytest.raises(RuntimeError, match="pt write failed"):
        train_net.save_trace(model, prefix, 0, device="cuda")
    assert model.training is True
    assert devices == ["cpu", "cuda"]
    assert pth_path.read_text(encoding="utf-8") == "old-pth"
    assert pt_path.read_text(encoding="utf-8") == "old-pt"
    assert list(tmp_path.glob("*.tmp")) == []

    onnx_path = tmp_path / "m_0.onnx"
    onnx_path.write_text("old-onnx", encoding="utf-8")
    with pytest.raises(RuntimeError, match="onnx write failed"):
        train_net.save_onnx(model, str(onnx_path), device="cuda")
    assert model.training is True
    assert onnx_path.read_text(encoding="utf-8") == "old-onnx"
    assert list(tmp_path.glob("*.tmp*")) == []


def test_subsample_chunk_skips_rng_and_from_chunks_preallocates() -> None:
    """Checks prob >= 1 skips RNG and from_chunks merges and consumes lists."""

    class _ForbidRng(random.Random):
        def random(self) -> float:
            raise AssertionError("random() must not run when prob >= 1.0")

    def _chunk(start: float, count: int) -> train_net.ShardChunk:
        vals = np.arange(start, start + count, dtype=np.float32)
        states = np.broadcast_to(vals[:, None, None, None], (count, 9, 9, 9))
        policies = np.broadcast_to(vals[:, None], (count, 83))
        return states.copy(), policies.copy(), vals.copy(), vals + 0.5

    c0 = _chunk(0.0, 2)
    c1 = _chunk(2.0, 3)
    kept = train_net._subsample_chunk(c0, 1.0, _ForbidRng())
    assert kept is not None and kept[0] is c0
    assert train_net._subsample_chunk(_chunk(0.0, 0), 1.0, _ForbidRng()) is None

    own1 = np.ones((3, 9, 9), dtype=np.int8)
    chunks = [c0, c1]
    owns: list[Any | None] = [None, own1]
    merged = train_net.ShardExamples.from_chunks(chunks, owns, consume=True)
    assert chunks == []
    assert owns == []
    assert [item[2] for item in merged] == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert merged.ownership is not None
    assert np.all(merged.ownership[:2] == generate_data.OWNERSHIP_UNKNOWN)
    assert np.all(merged.ownership[2:] == 1)


def test_lambda_score_validation_rejects_negative_and_non_finite(
    tmp_path: pathlib.Path,
) -> None:
    """Checks lambda_score rejects negative and non-finite values."""
    for bad in (-0.1, float("nan"), float("inf")):
        cfg = train_net.TrainConfig(
            data_dir=str(tmp_path),
            save_name=str(tmp_path / "m_"),
            lambda_score=bad,
        )
        with pytest.raises(ValueError, match="lambda_score"):
            train_net.start_train(cfg)
        with pytest.raises(SystemExit, match="lambda_score"):
            train_net.main(
                [
                    "--data-dir",
                    str(tmp_path),
                    "--save-name",
                    str(tmp_path / "m_"),
                    f"--lambda-score={bad}",
                ]
            )


def test_read_from_sgf_passes_positive_chunksize(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checks ProcessPoolExecutor.map gets chunksize >= 1 and scales up."""
    chunksizes: list[int] = []

    class _FakePool:
        def __init__(self, max_workers: int | None = None) -> None:
            del max_workers

        def __enter__(self) -> "_FakePool":
            return self

        def __exit__(self, *unused_exc: object) -> None:
            del unused_exc

        def map(
            self,
            unused_fn: object,
            tasks: Sequence[object],
            chunksize: int = 1,
        ) -> list[Any]:
            del unused_fn, tasks
            chunksizes.append(chunksize)
            return []

    monkeypatch.setattr(
        generate_data.concurrent.futures, "ProcessPoolExecutor", _FakePool
    )
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    generate_data.read_from_sgf(
        str(empty_dir), str(tmp_path / "empty.npy"), max_workers=2
    )
    many_dir = tmp_path / "many"
    many_dir.mkdir()
    for idx in range(40):
        (many_dir / f"{idx}.sgf").write_text("(;GM[1])\n", encoding="utf-8")
    generate_data.read_from_sgf(
        str(many_dir), str(tmp_path / "many.npy"), max_workers=2
    )
    assert chunksizes[0] == 1
    assert chunksizes[1] > 1
