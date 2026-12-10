"""Shared constants for the Python Roost Go engine and training scripts."""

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
