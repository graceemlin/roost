"""Differential tests for Tromp-Taylor ownership and .own.npy shard output."""

import pathlib
import random

import numpy as np
import pytest

import game
import generate_data
import macros
import train_net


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
    single_own = single.ownership()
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


def test_ownership_path_for_handles_npy_and_tmp() -> None:
    assert generate_data.ownership_path_for("gen_0001.npy") == pathlib.Path(
        "gen_0001.own.npy"
    )
    assert generate_data.ownership_path_for(
        pathlib.Path("/tmp/gen_0001.npy.tmp")
    ) == pathlib.Path("/tmp/gen_0001.own.npy.tmp")
    assert generate_data.ownership_path_for("custom_shard") == pathlib.Path(
        "custom_shard.own.npy"
    )


def test_read_from_sgf_with_ownership_alignment_and_resign(
    tmp_path: pathlib.Path,
) -> None:
    sgf_dir = tmp_path / "sgfs"
    sgf_dir.mkdir()
    # Game 0: Black plays (0, 1) -> entire board is Black (+1), 3 plies.
    (sgf_dir / "g0_scored.sgf").write_text(
        "(;GM[1]SZ[9]KM[0]\n"
        ";B[ab]C[1 20,]\n"
        ";W[]C[81 20,]\n"
        ";B[]C[81 20,]\n"
        "RE[B+81])\n",
        encoding="utf-8",
    )
    # Game 1: Resignation game -> OWNERSHIP_UNKNOWN (-128) when included.
    (sgf_dir / "g1_resign.sgf").write_text(
        "(;GM[1]SZ[9]KM[0]\n;B[cd]C[21 20,]\n;W[ef]C[41 20,]\nRE[B+R])\n",
        encoding="utf-8",
    )

    # Default with_ownership=False writes no .own.npy companion file.
    no_own_shard = tmp_path / "no_own.npy"
    written_plain = generate_data.read_from_sgf(
        str(sgf_dir),
        str(no_own_shard),
        min_playouts=1,
        augment=False,
        max_workers=1,
    )
    assert written_plain == 3
    assert not generate_data.ownership_path_for(no_own_shard).exists()

    # Check --no-augment and augment=True with resignation included.
    for augment, mult in ((False, 1), (True, 8)):
        shard = tmp_path / f"shard_aug_{int(augment)}.npy"
        written = generate_data.read_from_sgf(
            str(sgf_dir),
            str(shard),
            min_playouts=1,
            augment=augment,
            skip_resign=False,
            max_workers=1,
            with_ownership=True,
        )
        assert written == 5 * mult
        own_path = generate_data.ownership_path_for(shard)
        assert own_path.exists()

        shard_counts: list[int] = []
        with shard.open("rb") as fin:
            while fin.peek(1):
                st = np.load(fin, allow_pickle=False)
                _ = np.load(fin, allow_pickle=False)
                _ = np.load(fin, allow_pickle=False)
                _ = np.load(fin, allow_pickle=False)
                shard_counts.append(int(st.shape[0]))

        own_records: list[np.ndarray] = []
        with own_path.open("rb") as own_fin:
            while own_fin.peek(1):
                arr = np.load(own_fin, allow_pickle=False)
                assert arr.dtype == np.int8
                assert arr.shape[1:] == (9, 9)
                own_records.append(arr)

        assert [int(rec.shape[0]) for rec in own_records] == shard_counts
        assert shard_counts == [3 * mult, 2 * mult]
        assert np.all(own_records[0] == 1)
        assert np.all(own_records[1] == generate_data.OWNERSHIP_UNKNOWN)


def test_save_return_ownership_matches_dihedral_alignment(
    tmp_path: pathlib.Path,
) -> None:
    sgf_path = tmp_path / "asym.sgf"
    # Black plays (0, 1) and White plays (8, 7) -> asymmetric ownership map:
    # (0, 1) == +1, (8, 7) == -1, all other points == 0 (dame).
    sgf_path.write_text(
        "(;GM[1]SZ[9]KM[0]\n"
        ";B[ab]C[1 20,]\n"
        ";W[ih]C[79 20,]\n"
        ";B[]C[81 20,]\n"
        ";W[]C[81 20,]\n"
        "RE[0])\n",
        encoding="utf-8",
    )
    states, _, _, _, ownership = generate_data.save(
        str(sgf_path), min_playouts=1, augment=True, return_ownership=True
    )
    assert states.shape == (32, macros.INPUT_CHANNELS, 9, 9)
    assert ownership.shape == (32, 9, 9)
    assert ownership.dtype == np.int8
    # On ply 2 (Black to move, rows 16..23), ch 0 is Black stone and ch 1 is
    # White stone. Every dihedral symmetry must align stone planes with +1/-1.
    for sym_idx in range(8):
        row = 16 + sym_idx
        b_pos = np.argwhere(states[row, 0] == 1.0)
        w_pos = np.argwhere(states[row, 1] == 1.0)
        assert len(b_pos) == 1 and len(w_pos) == 1
        br, bc = int(b_pos[0, 0]), int(b_pos[0, 1])
        wr, wc = int(w_pos[0, 0]), int(w_pos[0, 1])
        assert int(ownership[row, br, bc]) == 1
        assert int(ownership[row, wr, wc]) == -1
        assert int(np.count_nonzero(ownership[row] == 0)) == 79


def test_read_from_sgf_with_ownership_skip_after_pass_alignment(
    tmp_path: pathlib.Path,
) -> None:
    sgf_dir = tmp_path / "sgfs_skip"
    sgf_dir.mkdir()
    # 6 plies total; 2 plies occur with passes == 1 and are skipped.
    (sgf_dir / "pass_resume.sgf").write_text(
        "(;GM[1]SZ[9]KM[0]\n"
        ";B[ab]C[1 20,]\n"
        ";W[ih]C[79 20,]\n"
        ";B[]C[81 20,]\n"
        ";W[cd]C[21 20,]\n"
        ";B[]C[81 20,]\n"
        ";W[]C[81 20,]\n"
        "RE[W+1])\n",
        encoding="utf-8",
    )

    for augment, mult in ((False, 1), (True, 8)):
        shard = tmp_path / f"skip_aug_{int(augment)}.npy"
        written = generate_data.read_from_sgf(
            str(sgf_dir),
            str(shard),
            min_playouts=1,
            augment=augment,
            skip_after_pass=True,
            max_workers=1,
            with_ownership=True,
        )
        assert written == 4 * mult
        own_path = generate_data.ownership_path_for(shard)
        with shard.open("rb") as fin:
            states = np.load(fin, allow_pickle=False)
        with own_path.open("rb") as own_fin:
            own = np.load(own_fin, allow_pickle=False)
        assert states.shape[0] == 4 * mult
        assert own.shape == (4 * mult, 9, 9)
        assert own.dtype == np.int8
        # Last kept ply (ply index 3, Black to move) has all 3 stones on board.
        start = 3 * mult
        for offset in range(mult):
            row = start + offset
            b_pts = np.argwhere(states[row, 0] == 1.0)
            w_pts = np.argwhere(states[row, 1] == 1.0)
            assert len(b_pts) == 1 and len(w_pts) == 2
            assert int(own[row, int(b_pts[0, 0]), int(b_pts[0, 1])]) == 1
            for pt in w_pts:
                assert int(own[row, int(pt[0]), int(pt[1])]) == -1
            assert int(np.count_nonzero(own[row] == 0)) == 78


def test_load_numpy_shards_mixed_ownership_and_legacy_dedup(
    tmp_path: pathlib.Path,
) -> None:
    shard_dir = tmp_path / "mixed"
    shard_dir.mkdir()

    # Legacy shard gen_0001.npy has 8 rows and NO companion .own.npy.
    with (shard_dir / "gen_0001.npy").open("wb") as fout:
        np.save(fout, np.zeros((8, 9, 9, 9), dtype=np.float32))
        np.save(fout, np.full((8, 83), 1.0 / 83.0, dtype=np.float32))
        np.save(fout, np.ones((8,), dtype=np.float32))
        np.save(fout, np.zeros((8,), dtype=np.float32))

    # Newer shard gen_0002.npy has 3 rows WITH companion gen_0002.own.npy.
    with (shard_dir / "gen_0002.npy").open("wb") as fout:
        np.save(fout, np.zeros((3, 9, 9, 9), dtype=np.float32))
        np.save(fout, np.full((3, 83), 1.0 / 83.0, dtype=np.float32))
        np.save(fout, np.full((3,), -1.0, dtype=np.float32))
        np.save(fout, np.zeros((3,), dtype=np.float32))
    own_vals = np.zeros((3, 9, 9), dtype=np.int8)
    own_vals[0].fill(1)
    own_vals[1].fill(-1)
    own_vals[2].fill(0)
    with (shard_dir / "gen_0002.own.npy").open("wb") as own_fout:
        np.save(own_fout, own_vals)

    train_ex, val_ex = train_net.load_numpy_shards(
        str(shard_dir),
        train_split=1.0,
        sample_include_prob=1.0,
        seed=7,
        legacy_before_gen=2,
    )
    assert len(val_ex) == 0
    assert len(train_ex) == 4
    assert train_ex.ownership is not None
    assert train_ex.ownership.shape == (4, 9, 9)
    assert train_ex.ownership.dtype == np.int8
    assert np.all(train_ex.ownership[0] == generate_data.OWNERSHIP_UNKNOWN)
    assert np.all(train_ex.ownership[1] == 1)
    assert np.all(train_ex.ownership[2] == -1)
    assert np.all(train_ex.ownership[3] == 0)

    sliced = train_ex[1:3]
    assert sliced.ownership is not None
    assert sliced.ownership.shape == (2, 9, 9)
    assert np.all(sliced.ownership[0] == 1)

    torch_mod = pytest.importorskip("torch")
    loader = train_net.TensorBatchLoader(
        train_ex, batch_size=2, shuffle=False, device=torch_mod.device("cpu")
    )
    batches = list(loader)
    assert len(batches) == 2
    assert len(batches[0]) == 5
    assert tuple(batches[0][4].shape) == (2, 9, 9)
