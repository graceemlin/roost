"""Shared constants for the Python Roost Go engine and training scripts."""

import os
import pathlib

# Definitions allow BLACK == -WHITE and vice versa.
BLACK: int = 1
WHITE: int = -1
EMPTY: int = 0

PLAY: int = 0
PASS: int = 1
COUPON: int = 2
RESIGN: int = 3

NEGINF: float = -1e9
INF: float = 1e9

BOARD_SIZE: int = 9
NUM_BOARD_POINTS: int = BOARD_SIZE * BOARD_SIZE
PASS_ACTION_INDEX: int = NUM_BOARD_POINTS
COUPON_ACTION_INDEX: int = NUM_BOARD_POINTS + 1
NUM_ACTIONS: int = NUM_BOARD_POINTS + 2
RESIGN_ACTION_INDEX: int = NUM_BOARD_POINTS + 2
INPUT: int = NUM_ACTIONS

MAX_COUPONS: int = 64
MAX_GAME_LENGTH: int = 2 * NUM_BOARD_POINTS + MAX_COUPONS + 1

INPUT_CHANNELS: int = 9
COUPON_SCALE: float = 15.0
SCORE_SCALE: float = 20.0
SCORE_CLIP_LIMIT: float = 3.0
VALID_ARCHES: tuple[str, ...] = ("v1", "v2")


def ownership_path_for(shard_path: str | os.PathLike[str]) -> pathlib.Path:
    """Returns the companion ``.own.npy`` path for ``shard_path``."""
    path = pathlib.Path(shard_path)
    if path.name.endswith(".npy.tmp"):
        stem = path.name[: -len(".npy.tmp")]
        return path.with_name(f"{stem}.own.npy.tmp")
    if path.suffix == ".npy":
        return path.with_suffix(".own.npy")
    return path.with_name(f"{path.name}.own.npy")
