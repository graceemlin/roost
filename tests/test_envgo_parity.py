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
