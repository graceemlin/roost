"""Abstract and baseline player implementations for Python Roost."""

import abc
import random

import game
import macros


class Player(abc.ABC):
    """Base interface for Python Go players."""

    def __init__(self, board_size: int, color: int) -> None:
        self.board_size = board_size
        self.color = color

    @abc.abstractmethod
    def get_move(self, state: game.Game) -> game.Action:
        """Selects a legal action for the current game state.

        Args:
            state: Current game state.

        Returns:
            Selected legal Action.
        """


class RandomPlayer(Player):
    """Player that selects uniformly among legal actions."""

    def get_move(self, state: game.Game) -> game.Action:
        """Returns a random legal action."""
        return random.choice(state.get_legal_moves())


class InputPlayer(Player):
    """Interactive terminal player reading moves from stdin."""

    def get_move(self, state: game.Game) -> game.Action:
        """Prompts until a valid legal action is entered."""
        while True:
            tokens = input().strip().split()
            if not tokens:
                continue
            cmd = tokens[0].upper()
            if cmd == "PASS":
                candidate = game.Action(self.color, macros.PASS)
                if not state.is_legal_action(candidate):
                    print("pass is illegal while positive coupons remain")
                    continue
                return candidate
            if cmd == "COUPON":
                candidate = game.Action(self.color, macros.COUPON)
                if not state.is_legal_action(candidate):
                    print("no coupons remaining")
                    continue
                return candidate
            if cmd == "RESIGN":
                return game.Action(self.color, macros.RESIGN)
            if cmd == "PLAY":
                if len(tokens) < 3:
                    print("bad format, try again")
                    continue
                try:
                    candidate_action = game.Action(
                        self.color,
                        macros.PLAY,
                        int(tokens[1]),
                        int(tokens[2]),
                    )
                except ValueError:
                    print("bad format, try again")
                    continue
                if not state.is_legal_action(candidate_action):
                    print("illegal move, try again")
                    continue
                return candidate_action
            print("bad format, try again")
