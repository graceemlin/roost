"""Shared constants for the Python Roost Go engine and training scripts."""

# Definitions allow BLACK == -WHITE and vice versa.
BLACK: int = 1
WHITE: int = -1
EMPTY: int = 0

PLAY: int = 0
PASS: int = 1
RESIGN: int = 2

NEGINF: float = -1e9
INF: float = 1e9

BOARD_SIZE: int = 9
INPUT: int = BOARD_SIZE * BOARD_SIZE + 1
MAX_GAME_LENGTH: int = 2 * BOARD_SIZE * BOARD_SIZE + 1
