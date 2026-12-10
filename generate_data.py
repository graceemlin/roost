"""Training dataset generation from SGF logs or Python self-play."""

import concurrent.futures
import os
import random
import re
from typing import Any

import fire
import numpy as np
import tqdm

import game
import macros
import match
import nn_player

SAMPLE_PLAYOUT_NUM: int = 599


def save(filename: str) -> tuple[list[Any], list[list[float]], int]:
    """Parses one C++-generated SGF file into training arrays.

    Args:
        filename: Path to the SGF file.

    Returns:
        Tuple of ``(states, policy_distributions, winner_color)``.
    """
    with open(filename, encoding="utf-8") as file_object:
        state = game.Game(macros.BOARD_SIZE, handi=0, komi=7.5, gui=False)
        states: list[Any] = []
        actions: list[list[float]] = []
        winner = macros.EMPTY
        for line in file_object:
            if not line:
                break
            if line[0] == ";":
                color = macros.BLACK if line[1] == "B" else macros.WHITE
                if line[3] == "]":
                    action = game.Action(color, macros.PASS)
                else:
                    action = game.Action(
                        color,
                        macros.PLAY,
                        x=ord(line[3]) - ord("a"),
                        y=ord(line[4]) - ord("a"),
                    )
                if not state.done:
                    action_dist = [0.0] * (
                        macros.BOARD_SIZE * macros.BOARD_SIZE + 1
                    )
                    nums = re.findall(r"\d+", line)
                    num_playouts = 0
                    if len(nums) % 2 != 0:
                        raise ValueError(
                            f"Malformed playout comment in {filename}: {line}"
                        )
                    for idx in range(len(nums) // 2):
                        move_idx = int(nums[idx * 2])
                        visits = int(nums[idx * 2 + 1])
                        action_dist[move_idx] = float(visits)
                        num_playouts += visits
                    if num_playouts > SAMPLE_PLAYOUT_NUM:
                        states.append(nn_player.get_nn_input(state))
                        action_dist = [
                            val / num_playouts for val in action_dist
                        ]
                        actions.append(action_dist)
                    state.move(action)
            elif "RE[" in line:
                winner = macros.WHITE if "RE[W" in line else macros.BLACK
    return states, actions, winner


def read_from_sgf(game_dir: str, save_file: str) -> None:
    """Converts a directory of SGF files into appended NumPy training shards.

    Args:
        game_dir: Root directory containing SGF files.
        save_file: Output binary file path.
    """
    with open(save_file, "ab+") as fout:
        for root, _, files in os.walk(game_dir, topdown=False):
            with concurrent.futures.ProcessPoolExecutor() as executor:
                futures = [
                    executor.submit(save, os.path.join(root, name))
                    for name in tqdm.tqdm(files)
                ]
                for future in tqdm.tqdm(
                    concurrent.futures.as_completed(futures)
                ):
                    states, actions, winner = future.result()
                    np.save(fout, states)
                    np.save(fout, actions)
                    np.save(fout, winner)


def generate_training_data(
    num_games: int,
    save_train_file: str,
    save_val_file: str,
    train_split: float = 0.8,
    playouts: int = 50,
) -> None:
    """Runs Python NN self-play games and writes train/val NumPy files.

    Args:
        num_games: Number of self-play games to generate.
        save_train_file: Output path for training shard.
        save_val_file: Output path for validation shard.
        train_split: Probability of assigning a game to the training split.
        playouts: MCTS simulations per move.
    """
    black = nn_player.NNPlayer(macros.BOARD_SIZE, macros.BLACK, playouts)
    white = nn_player.NNPlayer(macros.BOARD_SIZE, macros.WHITE, playouts)
    with (
        open(save_train_file, "ab+") as train_file,
        open(save_val_file, "ab+") as val_file,
    ):
        for _ in tqdm.tqdm(range(num_games)):
            current_match = match.Match(black, white, gui=False, save_data=True)
            current_match.play()
            states, actions, winner = current_match.get_train_data()
            target = train_file if random.random() < train_split else val_file
            np.save(target, states)
            np.save(target, actions)
            np.save(target, winner)


def main() -> None:
    """Dispatches CLI subcommands via Python Fire."""
    fire.Fire(
        {
            "read_from_sgf": read_from_sgf,
            "generate_training_data": generate_training_data,
        }
    )


if __name__ == "__main__":
    main()
