"""Phase 4 pipeline tests: SGF parsing, 8-fold symmetry, Match, and shards."""

import contextlib
import pathlib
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


def test_train_net_exports_after_training_and_handles_empty_val(
    tmp_path: pathlib.Path, monkeypatch: Any
) -> None:
    """Verifies epochs=1 exports post-update weights and empty val works."""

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

    saved_weights: list[float] = []

    class _FakeJit:
        """Minimal torch.jit namespace double."""

        @staticmethod
        def script(unused_model: _FakeModel) -> Any:
            """Returns a fake scripted module handle."""
            del unused_model

            class _Scripted:
                """Minimal scripted module double writing a marker file."""

                def save(self, path: str) -> None:
                    pathlib.Path(path).write_text("pt", encoding="utf-8")

            return _Scripted()

    class _FakeTorch:
        """Minimal torch namespace double for testing train_net."""

        jit = _FakeJit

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

    def _fake_data_loader(
        dataset: Any, shuffle: bool, batch_size: int
    ) -> list[Any]:
        del batch_size
        if shuffle and len(dataset) == 0:
            raise ValueError("num_samples should be positive")
        return list(dataset.examples)

    monkeypatch.setattr(train_net, "torch", _FakeTorch)
    monkeypatch.setattr(
        train_net,
        "torch_data",
        types.SimpleNamespace(DataLoader=_fake_data_loader),
    )

    # 1. Empty val_examples (train_split=1.0) must not crash make_datasets.
    shard_dir = tmp_path / "one_game"
    shard_dir.mkdir()
    with open(shard_dir / "g.npy", "wb") as fout:
        np.save(fout, np.zeros((2, 9, 9, 9), dtype=np.float32))
        np.save(fout, np.zeros((2, 83), dtype=np.float32))
        np.save(fout, np.ones((2,), dtype=np.float32))
        np.save(fout, np.zeros((2,), dtype=np.float32))
    train_loader, val_loader = train_net.make_datasets(
        str(shard_dir), batch_size=2, train_split=1.0, seed=7
    )
    assert len(train_loader) == 2
    assert len(val_loader) == 0

    # Empty train_examples (train_split=0.0) raises explicit ValueError.
    with pytest.raises(ValueError, match="No training examples"):
        train_net.make_datasets(str(shard_dir), train_split=0.0, seed=7)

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
    assert pathlib.Path(f"{save_prefix}0.pth").exists()
    assert pathlib.Path(f"{save_prefix}0.pt").exists()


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
        ]
    )
    assert parsed.data_dir == "/tmp/data"
    assert parsed.save_name == "/tmp/ckpt/model"
    assert parsed.checkpoint is None
    assert parsed.epochs == 3
    assert parsed.lambda_score == pytest.approx(0.75)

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
