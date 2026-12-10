"""Optional Pygame board viewer for interactive Roost games."""

import time
from typing import Any

import macros

try:
    import pygame
except ImportError:
    pygame = None

HALF_BOX_SIZE: int = 20
BOX_SIZE: int = 2 * HALF_BOX_SIZE
COLOR_BLACK: tuple[int, int, int] = (0, 0, 0)
COLOR_WHITE: tuple[int, int, int] = (255, 255, 255)
COLOR_RED: tuple[int, int, int] = (255, 0, 0)
COLOR_BACKGROUND: tuple[int, int, int] = (244, 148, 25)


class GameViewer:
    """Renders a Go board and stone placements in a Pygame window."""

    def __init__(self, board_size: int = 15) -> None:
        self.board_size = board_size
        self.screen: Any = None

    def _init_render(self) -> None:
        """Draws the empty board grid."""
        self.screen.fill(COLOR_BACKGROUND)
        start = HALF_BOX_SIZE
        end = (2 * self.board_size - 1) * HALF_BOX_SIZE
        for idx in range(self.board_size):
            coord = (2 * idx + 1) * HALF_BOX_SIZE
            pygame.draw.line(
                self.screen, COLOR_BLACK, (coord, start), (coord, end)
            )
            pygame.draw.line(
                self.screen, COLOR_BLACK, (start, coord), (end, coord)
            )
        pygame.display.flip()

    def _put_stone(self, color: int, x: int, y: int) -> None:
        """Draws a single stone at grid intersection (x, y)."""
        coord = ((2 * x + 1) * HALF_BOX_SIZE, (2 * y + 1) * HALF_BOX_SIZE)
        if color == macros.WHITE:
            pygame.draw.circle(
                self.screen, COLOR_WHITE, coord, HALF_BOX_SIZE - 1
            )
        elif color == macros.BLACK:
            pygame.draw.circle(
                self.screen, COLOR_BLACK, coord, HALF_BOX_SIZE - 1
            )

    def _mark_square(self, x: int, y: int) -> None:
        """Draws a red marker on the most recently played intersection."""
        coord = ((2 * x + 1) * HALF_BOX_SIZE, (2 * y + 1) * HALF_BOX_SIZE)
        pygame.draw.circle(self.screen, COLOR_RED, coord, HALF_BOX_SIZE // 2)

    def start(self) -> None:
        """Initializes Pygame and opens the board window."""
        if pygame is None:
            raise ImportError(
                "pygame is required when running with GUI enabled."
            )
        pygame.init()
        self.screen = pygame.display.set_mode(
            (self.board_size * BOX_SIZE, self.board_size * BOX_SIZE)
        )
        self._init_render()

    def update_board(
        self,
        board: list[list[int]],
        flip: bool = True,
    ) -> None:
        """Redraws all stones on the board.

        Args:
            board: 2D board array of stone colors.
            flip: Whether to flush the display buffer immediately.
        """
        pygame.event.pump()
        self._init_render()
        for x in range(self.board_size):
            for y in range(self.board_size):
                self._put_stone(board[x][y], x, y)
        if flip:
            pygame.display.flip()

    def update_from_state(self, state: Any) -> None:
        """Updates the display from a GameState snapshot.

        Args:
            state: GameState object containing board and most_recent_action.
        """
        self.update_board(state.board, flip=False)
        if state.most_recent_action is not None:
            _, action_type, x, y = state.most_recent_action.get_info()
            if action_type == macros.PLAY and x is not None and y is not None:
                self._mark_square(x, y)
        pygame.display.flip()


def main() -> None:
    """Runs a short visual smoke test of the board viewer."""
    viewer = GameViewer(board_size=macros.BOARD_SIZE)
    viewer.start()
    empty_board = [
        [macros.EMPTY for _ in range(macros.BOARD_SIZE)]
        for _ in range(macros.BOARD_SIZE)
    ]
    empty_board[3][4] = macros.BLACK
    empty_board[3][3] = macros.WHITE
    viewer.update_board(empty_board)
    time.sleep(2)


if __name__ == "__main__":
    main()
