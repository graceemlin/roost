"""Phase 1 C++/Python Environmental Go parity and differential fuzz tests."""

import json
import math
import os
import pathlib
import random
import subprocess
from typing import Any

import pytest

import game
import macros

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _find_oracle_binary() -> pathlib.Path:
    """Locates the most recently modified compiled C++ roost_oracle binary."""
    env_override = os.environ.get("ROOST_ORACLE_BIN")
    if env_override:
        override_path = pathlib.Path(env_override)
        if override_path.is_file():
            return override_path
        raise FileNotFoundError(
            f"ROOST_ORACLE_BIN does not point to a file: {override_path}"
        )
    candidates = list((_REPO_ROOT / "cpp").glob("build*/roost_oracle"))
    existing = [path for path in candidates if path.is_file()]
    if not existing:
        raise FileNotFoundError(
            "roost_oracle binary not found; build target `roost_oracle` first."
        )
    return max(existing, key=lambda path: path.stat().st_mtime)


class CppOracle:
    """Persistent subprocess wrapper around the C++ roost_oracle binary."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[str] | None = None

    def __enter__(self) -> "CppOracle":
        binary = _find_oracle_binary()
        # pylint: disable=consider-using-with
        self._proc = subprocess.Popen(
            [str(binary)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _send(self, command: str) -> dict[str, Any]:
        """Sends one line command to roost_oracle and parses its JSON reply."""
        assert self._proc is not None
        assert self._proc.stdin is not None
        assert self._proc.stdout is not None
        self._proc.stdin.write(command + "\n")
        self._proc.stdin.flush()
        raw = self._proc.stdout.readline()
        if not raw:
            raise RuntimeError("roost_oracle terminated unexpectedly.")
        parsed: dict[str, Any] = json.loads(raw)
        if "error" in parsed:
            raise RuntimeError(f"roost_oracle error: {parsed['error']}")
        return parsed

    def new_game(
        self,
        komi: float,
        coupon_config: game.CouponConfig,
    ) -> dict[str, Any]:
        """Initializes a new C++ GameState and returns its state snapshot."""
        return self._send(
            f"NEW {komi:.9g} {coupon_config.top_coupon:.9g} "
            f"{coupon_config.coupon_step:.9g} {coupon_config.num_coupons}"
        )

    def move(self, action_idx: int) -> dict[str, Any]:
        """Applies an action index to the C++ GameState and returns snapshot."""
        return self._send(f"MOVE {action_idx}")

    def encode(self) -> list[float]:
        """Returns flattened 9x9x9 float32 features from C++ EncodeFeatures."""
        resp = self._send("ENCODE")
        features: list[float] = resp["features"]
        return features

    def close(self) -> None:
        """Cleanly shuts down the oracle subprocess."""
        if self._proc is None:
            return
        if self._proc.stdin is not None:
            try:
                self._proc.stdin.write("QUIT\n")
                self._proc.stdin.flush()
            except BrokenPipeError:
                pass
            self._proc.stdin.close()
        if self._proc.stdout is not None:
            self._proc.stdout.close()
        self._proc.wait(timeout=5)
        self._proc = None


def _assert_states_equal(py_game: game.Game, cpp_state: dict[str, Any]) -> None:
    """Asserts bit-for-bit parity between Python Game and C++ GameState."""
    assert py_game.done == cpp_state["done"]
    if not py_game.done:
        assert py_game.turn == cpp_state["turn"]
    assert py_game.winner == cpp_state["winner"]
    assert py_game.turns == cpp_state["turns"]
    assert py_game.passes == cpp_state["passes"]
    assert py_game.remaining_coupons == cpp_state["remaining"]
    assert math.isclose(
        py_game.top_coupon, cpp_state["top"], rel_tol=0.0, abs_tol=1e-6
    )
    assert math.isclose(
        py_game.coupon_step, cpp_state["step"], rel_tol=0.0, abs_tol=1e-6
    )
    assert math.isclose(
        py_game.coupon_score_diff,
        cpp_state["coupon_diff"],
        rel_tol=0.0,
        abs_tol=1e-5,
    )
    assert math.isclose(
        py_game.score(), cpp_state["score"], rel_tol=0.0, abs_tol=1e-5
    )
    assert list(py_game.ko_point) == cpp_state["ko"]
    flat_board = [cell for row in py_game.board for cell in row]
    assert flat_board == cpp_state["board"]
    assert py_game.action_idxs() == cpp_state["legal"]


def test_python_four_stone_chain_is_legal() -> None:
    state = game.Game(board_size=9, komi=0.0, gui=False)
    state.move(game.Action(macros.BLACK, macros.PLAY, 0, 0))
    state.move(game.Action(macros.WHITE, macros.PLAY, 8, 8))
    state.move(game.Action(macros.BLACK, macros.PLAY, 0, 1))
    state.move(game.Action(macros.WHITE, macros.PLAY, 8, 7))
    state.move(game.Action(macros.BLACK, macros.PLAY, 0, 2))
    state.move(game.Action(macros.WHITE, macros.PLAY, 8, 6))
    fourth_stone = game.Action(macros.BLACK, macros.PLAY, 0, 3)
    assert state.is_legal_action(fourth_stone)
    state.move(fourth_stone)
    assert state.board[0][3] == macros.BLACK


def test_python_envgo_rules_and_ko_lifted_by_coupon() -> None:
    cfg = game.CouponConfig(top_coupon=4.0, coupon_step=0.5, num_coupons=6)
    state = game.Game(board_size=9, komi=0.0, gui=False, coupon_config=cfg)

    assert not state.is_legal_action(game.Action(macros.BLACK, macros.PASS))
    assert state.is_legal_action(game.Action(macros.BLACK, macros.COUPON))

    # Set up a simple corner ko where Black captures White at (0, 1).
    state.move(game.Action(macros.BLACK, macros.PLAY, 0, 2))
    state.move(game.Action(macros.WHITE, macros.PLAY, 0, 1))
    state.move(game.Action(macros.BLACK, macros.PLAY, 0, 0))
    state.move(game.Action(macros.WHITE, macros.PLAY, 1, 0))
    state.move(game.Action(macros.BLACK, macros.PLAY, 1, 1))
    state.move(game.Action(macros.WHITE, macros.PLAY, 8, 8))
    state.move(game.Action(macros.BLACK, macros.PLAY, 0, 0))

    recapture = game.Action(macros.WHITE, macros.PLAY, 0, 1)
    assert not state.is_legal_action(recapture)
    assert state.ko_point == (0, 1)

    # Environmental coupon exchange lifts simple ko.
    state.move(game.Action(macros.WHITE, macros.COUPON))
    assert state.ko_point == (-1, -1)
    state.move(game.Action(macros.BLACK, macros.COUPON))
    assert state.is_legal_action(recapture)
    state.move(recapture)
    assert state.board[0][1] == macros.WHITE


def test_python_invalid_coupon_config_raises() -> None:
    with pytest.raises(ValueError, match="num_coupons"):
        game.Game(coupon_config=game.CouponConfig(5.0, 0.5, -1))
    with pytest.raises(ValueError, match="num_coupons"):
        game.Game(
            coupon_config=game.CouponConfig(5.0, 0.5, macros.MAX_COUPONS + 1)
        )
    with pytest.raises(ValueError, match="non-negative"):
        game.Game(coupon_config=game.CouponConfig(-1.0, 0.5, 2))
    with pytest.raises(ValueError, match="non-negative"):
        game.Game(coupon_config=game.CouponConfig(5.0, -0.5, 2))
    with pytest.raises(ValueError, match="finite"):
        game.Game(komi=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        game.Game(coupon_config=game.CouponConfig(float("inf"), 0.5, 2))


def test_float32_drift_parity_with_cpp() -> None:
    with CppOracle() as oracle:
        # 50 subtractions of 0.1f from 5.0f must unlock PASS in both engines.
        cfg = game.CouponConfig(top_coupon=5.0, coupon_step=0.1, num_coupons=51)
        py_game = game.Game(
            board_size=macros.BOARD_SIZE,
            komi=0.0,
            gui=False,
            coupon_config=cfg,
        )
        cpp_state = oracle.new_game(0.0, cfg)
        _assert_states_equal(py_game, cpp_state)
        for _ in range(50):
            py_game.move(game.Action(py_game.turn, macros.COUPON))
            cpp_state = oracle.move(macros.COUPON_ACTION_INDEX)
            _assert_states_equal(py_game, cpp_state)
        assert py_game.top_coupon == 0.0
        assert macros.PASS_ACTION_INDEX in py_game.action_idxs()


def test_cpp_python_differential_fuzz_1000_games() -> None:
    rng = random.Random(20261210)
    with CppOracle() as oracle:
        # Include empty stack, fractional steps, zero-value coupons, and large
        # stacks across 1,000+ seeded games.
        num_games = 1000
        for game_idx in range(num_games):
            komi = rng.choice([0.0, 0.5, 5.5, 6.5, 7.5])
            if game_idx % 5 == 0:
                cfg = game.CouponConfig(0.0, 0.0, 0)
            elif game_idx % 5 == 1:
                cfg = game.CouponConfig(
                    top_coupon=rng.choice([0.5, 2.0, 6.0, 10.0]),
                    coupon_step=rng.choice([0.0, 0.25, 0.5, 1.0]),
                    num_coupons=rng.randint(1, 12),
                )
            elif game_idx % 5 == 2:
                # Deliberately exercise step > top/count clamping to 0.0.
                cfg = game.CouponConfig(
                    top_coupon=rng.choice([0.5, 1.0, 2.5]),
                    coupon_step=rng.choice([0.5, 1.0, 2.0]),
                    num_coupons=rng.randint(2, 8),
                )
            elif game_idx % 5 == 3:
                # Large stack up to MAX_COUPONS.
                cfg = game.CouponConfig(
                    top_coupon=rng.choice([8.0, 12.0, 15.0]),
                    coupon_step=0.25,
                    num_coupons=rng.choice([20, 40, macros.MAX_COUPONS]),
                )
            else:
                # Non-binary-exact step to test float32 rounding parity.
                cfg = game.CouponConfig(
                    top_coupon=rng.choice([3.0, 5.0]),
                    coupon_step=0.1,
                    num_coupons=rng.randint(5, 20),
                )

            py_game = game.Game(
                board_size=macros.BOARD_SIZE,
                komi=komi,
                gui=False,
                coupon_config=cfg,
            )
            cpp_state = oracle.new_game(komi, cfg)
            _assert_states_equal(py_game, cpp_state)

            # Cap moves per game on some seeds so all 1,000 games finish fast,
            # while still running many games to full termination (pass/max).
            step_cap = macros.MAX_GAME_LENGTH if game_idx < 120 else 35
            for _ in range(step_cap):
                if py_game.done:
                    break
                legal = py_game.action_idxs()
                # Bias toward coupons and captures/board moves; occasionally
                # pass when legal so termination paths are heavily tested.
                if macros.COUPON_ACTION_INDEX in legal and rng.random() < 0.25:
                    chosen = macros.COUPON_ACTION_INDEX
                elif macros.PASS_ACTION_INDEX in legal and rng.random() < 0.15:
                    chosen = macros.PASS_ACTION_INDEX
                else:
                    chosen = rng.choice(legal)

                py_game.move(game.Action.from_index(py_game.turn, chosen))
                cpp_state = oracle.move(chosen)
                _assert_states_equal(py_game, cpp_state)


def test_game_from_other_complete_attributes_and_zero_aliasing() -> None:
    """Verifies Game.from_other copies all 24 attributes with zero aliasing."""
    cfg = game.CouponConfig(top_coupon=6.5, coupon_step=0.5, num_coupons=5)
    orig = game.Game(
        board_size=9, handi=2, komi=5.5, gui=False, coupon_config=cfg
    )

    # Initial state with most_recent_action=None also clones cleanly.
    initial_clone = game.Game.from_other(orig)
    assert set(initial_clone.__dict__) == set(orig.__dict__)
    assert len(orig.__dict__) == 24
    assert initial_clone.most_recent_action is None
    assert initial_clone.prev_game_state.most_recent_action is None

    # Advance state so board, prev_board, ko_point, coupons, and actions differ.
    for action in (
        game.Action(macros.BLACK, macros.COUPON),
        game.Action(macros.WHITE, macros.PLAY, 0, 1),
        game.Action(macros.BLACK, macros.PLAY, 0, 2),
        game.Action(macros.WHITE, macros.PLAY, 1, 0),
        game.Action(macros.BLACK, macros.PLAY, 1, 1),
        game.Action(macros.WHITE, macros.PLAY, 8, 8),
        game.Action(macros.BLACK, macros.PLAY, 0, 0),
    ):
        orig.move(action)
    assert orig.ko_point == (0, 1)
    assert orig.most_recent_action is not None
    assert orig.prev_game_state.most_recent_action is not None

    # Populate scratch buffers and simulate a GUI-backed source instance.
    orig.score()
    orig._start_dfs(0, 0, macros.BLACK)  # pylint: disable=protected-access
    orig.gui = True
    orig.viewer = object()  # type: ignore[assignment]

    clone = game.Game.from_other(orig)
    assert set(clone.__dict__) == set(orig.__dict__)
    assert len(clone.__dict__) == 24
    assert clone.gui is False
    assert clone.viewer is None

    # Scalar and board fields match source state.
    for attr in (
        "board_size",
        "komi",
        "handi",
        "top_coupon",
        "coupon_step",
        "remaining_coupons",
        "coupon_score_diff",
        "done",
        "winner",
        "turn",
        "turns",
        "passes",
        "ko_point",
        "board",
        "prev_board",
        "prev_game_state",
    ):
        assert getattr(clone, attr) == getattr(orig, attr)
    assert clone.prev_game_state is not orig.prev_game_state
    for clone_act, orig_act in (
        (clone.most_recent_action, orig.most_recent_action),
        (
            clone.prev_game_state.most_recent_action,
            orig.prev_game_state.most_recent_action,
        ),
    ):
        assert clone_act is not None
        assert orig_act is not None
        assert clone_act is not orig_act
        assert clone_act.get_info() == orig_act.get_info()
        orig_x = orig_act.x
        clone_act.x = 7
        assert orig_act.x == orig_x

    # Scratch containers are fresh, empty/False, and unaliased per row.
    assert clone._liberties == 0  # pylint: disable=protected-access
    for set_attr in ("_chain", "_visited"):
        clone_set = getattr(clone, set_attr)
        assert clone_set == set()
        assert clone_set is not getattr(orig, set_attr)
    for grid_attr in ("_white_reachable", "_black_reachable"):
        clone_grid = getattr(clone, grid_attr)
        orig_grid = getattr(orig, grid_attr)
        orig_grid_snap = [row[:] for row in orig_grid]
        assert clone_grid is not orig_grid
        assert len({id(row) for row in clone_grid}) == orig.board_size
        assert all(not cell for row in clone_grid for cell in row)
        clone_grid[0][0] = True
        assert clone_grid[1][0] is False
        assert orig_grid == orig_grid_snap

    # Mutating board copies on clone must not mutate orig.
    for clone_b, orig_b in (
        (clone.board, orig.board),
        (clone.prev_board, orig.prev_board),
        (clone.prev_game_state.board, orig.prev_game_state.board),
    ):
        snap = [row[:] for row in orig_b]
        clone_b[4][4] = macros.WHITE
        assert orig_b == snap


def test_simple_ko_multi_chain_capture_recapture_and_max_turns(
    monkeypatch: Any,
) -> None:
    """Tests multi-chain capture, snapback/recapture, and MAX_GAME_LENGTH ko."""
    # 1. Multi-chain capture: Black (2, 2) captures White (1, 2) and (2, 1).
    multi_cap = game.Game(board_size=9, komi=0.0, gui=False)
    for action in (
        game.Action(macros.BLACK, macros.PLAY, 1, 1),
        game.Action(macros.WHITE, macros.PLAY, 1, 2),
        game.Action(macros.BLACK, macros.PLAY, 0, 2),
        game.Action(macros.WHITE, macros.PLAY, 2, 1),
        game.Action(macros.BLACK, macros.PLAY, 1, 3),
        game.Action(macros.WHITE, macros.PLAY, 8, 8),
        game.Action(macros.BLACK, macros.PLAY, 2, 0),
        game.Action(macros.WHITE, macros.PLAY, 8, 7),
        game.Action(macros.BLACK, macros.PLAY, 3, 1),
        game.Action(macros.WHITE, macros.PLAY, 8, 6),
    ):
        multi_cap.move(action)
    probe = game.Game.from_other(multi_cap)
    probe.board[2][2] = macros.BLACK
    captured_count, last_xy = probe._remove_neighbor_dead(  # pylint: disable=protected-access
        2, 2, macros.BLACK
    )
    assert captured_count == 2
    assert last_xy in {(1, 2), (2, 1)}

    def _forbid_ko_check(candidate: tuple[int, int]) -> tuple[int, int]:
        raise AssertionError(f"Unexpected ko check at {candidate}")

    with monkeypatch.context() as patcher:
        patcher.setattr(multi_cap, "_check_ko_point", _forbid_ko_check)
        multi_cap.move(game.Action(macros.BLACK, macros.PLAY, 2, 2))
    assert multi_cap.board[1][2] == macros.EMPTY
    assert multi_cap.board[2][1] == macros.EMPTY
    assert multi_cap.ko_point == (-1, -1)

    # 2. Snapback: 1-stone capture followed by 3-stone immediate recapture.
    snapback = game.Game(board_size=9, komi=0.0, gui=False)
    for action in (
        game.Action(macros.BLACK, macros.PLAY, 1, 0),
        game.Action(macros.WHITE, macros.PLAY, 2, 0),
        game.Action(macros.BLACK, macros.PLAY, 1, 1),
        game.Action(macros.WHITE, macros.PLAY, 2, 1),
        game.Action(macros.BLACK, macros.PLAY, 0, 2),
        game.Action(macros.WHITE, macros.PLAY, 1, 2),
        game.Action(macros.BLACK, macros.PLAY, 8, 8),
        game.Action(macros.WHITE, macros.PLAY, 0, 1),
    ):
        snapback.move(action)
    snapback.move(game.Action(macros.BLACK, macros.PLAY, 0, 0))
    assert snapback.board[0][1] == macros.EMPTY
    assert snapback.ko_point == (-1, -1)
    recap_action = game.Action(macros.WHITE, macros.PLAY, 0, 1)
    assert snapback.is_legal_action(recap_action)
    snapback.move(recap_action)
    assert snapback.board[0][0] == macros.EMPTY
    assert snapback.board[1][0] == macros.EMPTY
    assert snapback.board[1][1] == macros.EMPTY
    assert snapback.ko_point == (-1, -1)

    # 3. Multi-chain recapture: candidate recapture removes two separate chains.
    recap = game.Game(board_size=9, komi=0.0, gui=False)
    for wx, wy in ((0, 0), (0, 2), (1, 3), (2, 2)):
        recap.board[wx][wy] = macros.WHITE
    recap.board[0][1] = macros.BLACK
    recap.board[1][2] = macros.BLACK
    recap.prev_board = [row[:] for row in recap.board]
    recap.prev_board[1][1] = macros.WHITE
    recap.prev_board[1][2] = macros.EMPTY
    recap.turn = macros.WHITE
    before_board = [row[:] for row in recap.board]
    assert recap._check_ko_point((1, 1)) == (  # pylint: disable=protected-access
        -1,
        -1,
    )
    assert recap.board == before_board
    assert recap._is_legal_move(  # pylint: disable=protected-access
        1, 1, macros.WHITE
    )

    # Removing the extra chain turns the same candidate into an exact simple ko.
    for wx, wy in ((0, 1), (1, 0), (2, 1)):
        recap.board[wx][wy] = macros.WHITE
        recap.prev_board[wx][wy] = macros.WHITE
    assert recap._check_ko_point((1, 1)) == (  # pylint: disable=protected-access
        1,
        1,
    )

    # 4. Single-stone ko capture on final turn skips ko check and clears ko.
    final_ko = game.Game(board_size=9, komi=0.0, gui=False)
    for action in (
        game.Action(macros.BLACK, macros.PLAY, 0, 2),
        game.Action(macros.WHITE, macros.PLAY, 0, 1),
        game.Action(macros.BLACK, macros.PLAY, 0, 0),
        game.Action(macros.WHITE, macros.PLAY, 1, 0),
        game.Action(macros.BLACK, macros.PLAY, 1, 1),
        game.Action(macros.WHITE, macros.PLAY, 8, 8),
    ):
        final_ko.move(action)
    final_ko.turns = macros.MAX_GAME_LENGTH - 1
    monkeypatch.setattr(final_ko, "_check_ko_point", _forbid_ko_check)
    final_ko.move(game.Action(macros.BLACK, macros.PLAY, 0, 0))
    assert final_ko.done is True
    assert final_ko.ko_point == (-1, -1)


def test_is_legal_move_empty_neighbor_fast_path_and_ko_guard(
    monkeypatch: Any,
) -> None:
    """Checks _is_legal_move order: bounds, empty, ko, then empty neighbor."""
    state = game.Game(board_size=9, komi=0.0, gui=False)
    for action in (
        game.Action(macros.BLACK, macros.PLAY, 0, 2),
        game.Action(macros.WHITE, macros.PLAY, 0, 1),
        game.Action(macros.BLACK, macros.PLAY, 0, 0),
        game.Action(macros.WHITE, macros.PLAY, 1, 0),
        game.Action(macros.BLACK, macros.PLAY, 1, 1),
        game.Action(macros.WHITE, macros.PLAY, 8, 8),
        game.Action(macros.BLACK, macros.PLAY, 0, 0),
    ):
        state.move(action)
    assert state.ko_point == (0, 1)
    assert state.turn == macros.WHITE

    def _forbid_slow_path(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"Slow path invoked: {args}, {kwargs}")

    # Fast paths (bounds, occupied, ko_point, empty neighbor) avoid DFS/copy.
    fast_probe = game.Game.from_other(state)
    monkeypatch.setattr(fast_probe, "_remove_neighbor_dead", _forbid_slow_path)
    monkeypatch.setattr(fast_probe, "_start_dfs", _forbid_slow_path)

    assert not fast_probe._is_legal_move(-1, 0)  # pylint: disable=protected-access
    assert not fast_probe._is_legal_move(0, 9)  # pylint: disable=protected-access
    assert not fast_probe._is_legal_move(0, 0)  # pylint: disable=protected-access
    assert not fast_probe._is_legal_move(0, 1)  # pylint: disable=protected-access
    assert fast_probe._is_legal_move(4, 4)  # pylint: disable=protected-access

    # Ko guard must run strictly before the empty-neighbor fast path.
    fast_probe.ko_point = (4, 4)
    assert not fast_probe._is_legal_move(  # pylint: disable=protected-access
        4, 4, fast_probe.turn
    )
    assert fast_probe._is_legal_move(  # pylint: disable=protected-access
        4, 4, -fast_probe.turn
    )

    # Slow path rejects suicide and allows legal capture into a surrounded eye.
    eye_game = game.Game(board_size=9, komi=0.0, gui=False)
    eye_game.move(game.Action(macros.BLACK, macros.PLAY, 0, 1))
    eye_game.move(game.Action(macros.WHITE, macros.PLAY, 8, 8))
    eye_game.move(game.Action(macros.BLACK, macros.PLAY, 1, 0))
    assert not eye_game._is_legal_move(  # pylint: disable=protected-access
        0, 0, macros.WHITE
    )

    cap_eye = game.Game(board_size=9, komi=0.0, gui=False)
    for action in (
        game.Action(macros.BLACK, macros.PLAY, 0, 1),
        game.Action(macros.WHITE, macros.PLAY, 0, 2),
        game.Action(macros.BLACK, macros.PLAY, 8, 8),
        game.Action(macros.WHITE, macros.PLAY, 1, 1),
        game.Action(macros.BLACK, macros.PLAY, 8, 7),
        game.Action(macros.WHITE, macros.PLAY, 1, 0),
        game.Action(macros.BLACK, macros.PLAY, 8, 6),
    ):
        cap_eye.move(action)
    assert cap_eye._is_legal_move(  # pylint: disable=protected-access
        0, 0, macros.WHITE
    )
