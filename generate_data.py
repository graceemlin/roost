"""Training dataset generation, SGF parsing, and 8-fold dihedral symmetry."""

import argparse
from collections.abc import Iterable
import concurrent.futures
import contextlib
import math
import os
import pathlib
import random
import re
from typing import Any
from typing import cast
from typing import Literal
from typing import overload

import numpy as np

import game
import macros
import match
import nn_player

try:
    import tqdm
except ImportError:
    tqdm = None

SAMPLE_PLAYOUT_NUM: int = 599
NUM_DIHEDRAL_SYMMETRIES: int = 8
OWNERSHIP_UNKNOWN: int = -128

_COMMENT_RE = re.compile(r"(?<![A-Z])C\[[^\]]*\]")
_MOVE_RE = re.compile(r";([BW])\[([^\]]*)\](?:\s*C\[([^\]]*)\])?")
_RESULT_RE = re.compile(r"(?<![A-Z])RE\[([^\]]+)\]")
_PAIR_RE = re.compile(r"^\s*(\d+)\s+(\d+)\s*$")


def _progress(items: Iterable[Any]) -> Iterable[Any]:
    """Wraps ``items`` in a tqdm progress bar when tqdm is installed."""
    if tqdm is None:
        return items
    return cast(Iterable[Any], tqdm.tqdm(items))


# Keep companion .own.npy naming in sync with tools/train_loop.py and
# tools/kaggle_session.py.
def ownership_path_for(shard_path: str | os.PathLike[str]) -> pathlib.Path:
    """Returns the companion ``.own.npy`` path for ``shard_path``."""
    path = pathlib.Path(shard_path)
    if path.name.endswith(".npy.tmp"):
        stem = path.name[: -len(".npy.tmp")]
        return path.with_name(f"{stem}.own.npy.tmp")
    if path.suffix == ".npy":
        return path.with_suffix(".own.npy")
    return path.with_name(f"{path.name}.own.npy")


def _empty_dataset() -> tuple[Any, Any, Any, Any]:
    """Returns empty 4-tuple of float32 dataset arrays with canonical shapes."""
    return (
        np.zeros(
            (0, macros.INPUT_CHANNELS, macros.BOARD_SIZE, macros.BOARD_SIZE),
            dtype=np.float32,
        ),
        np.zeros((0, macros.NUM_ACTIONS), dtype=np.float32),
        np.zeros((0,), dtype=np.float32),
        np.zeros((0,), dtype=np.float32),
    )


def _empty_save_result(
    return_ownership: bool,
) -> tuple[Any, Any, Any, Any] | tuple[Any, Any, Any, Any, Any]:
    """Returns empty 4-tuple or 5-tuple matching ``return_ownership``."""
    base = _empty_dataset()
    if return_ownership:
        empty_own = np.zeros(
            (0, macros.BOARD_SIZE, macros.BOARD_SIZE), dtype=np.int8
        )
        return (*base, empty_own)
    return base


def apply_dihedral_ownership(ownership: Any, sym_idx: int) -> Any:
    """Applies dihedral symmetry ``sym_idx`` to a ``(9, 9)`` ownership map."""
    if not 0 <= sym_idx < NUM_DIHEDRAL_SYMMETRIES:
        raise ValueError(f"sym_idx must be in [0, 7], got {sym_idx}.")
    own_arr = np.asarray(ownership, dtype=np.int8)
    expected = (macros.BOARD_SIZE, macros.BOARD_SIZE)
    if own_arr.shape != expected:
        raise ValueError(
            f"Expected ownership shape {expected}, got {own_arr.shape}."
        )
    aug = np.rot90(own_arr, k=sym_idx % 4)
    if sym_idx >= 4:
        aug = np.flip(aug, axis=1)
    return np.array(aug, dtype=np.int8, copy=True, order="C")


def _build_ownership_batch(
    state: game.Game,
    final_score: float | None,
    num_plies: int,
    augment: bool,
) -> Any:
    """Builds aligned ``[N, 9, 9]`` ``int8`` ownership targets for one game."""
    if final_score is None:
        final_own = np.full(
            (macros.BOARD_SIZE, macros.BOARD_SIZE),
            OWNERSHIP_UNKNOWN,
            dtype=np.int8,
        )
    else:
        final_own = state.ownership()
    if augment:
        own_syms = np.stack(
            [
                apply_dihedral_ownership(final_own, sym_idx)
                for sym_idx in range(NUM_DIHEDRAL_SYMMETRIES)
            ],
            axis=0,
        )
        return np.ascontiguousarray(
            np.tile(own_syms, (num_plies, 1, 1)), dtype=np.int8
        )
    return np.ascontiguousarray(
        np.broadcast_to(
            final_own, (num_plies, macros.BOARD_SIZE, macros.BOARD_SIZE)
        ).copy(),
        dtype=np.int8,
    )


def apply_dihedral_symmetry(
    state: Any,
    policy: Any,
    sym_idx: int,
) -> tuple[Any, Any]:
    """Applies one of the 8 dihedral symmetries to ``(state, policy)``.

    Rotates/reflects all 9 spatial planes ``(9, 9, 9)`` and board policy entries
    ``0..80`` identically while keeping ``PASS`` (81) and ``COUPON`` (82)
    strictly invariant. Returns contiguous copies safe for ``torch.from_numpy``.

    Args:
        state: Spatial state tensor of shape ``(9, 9, 9)``.
        policy: Policy distribution vector of shape ``(83,)``.
        sym_idx: Symmetry index in ``[0, 7]`` (``rot = sym_idx % 4``,
            ``flip = sym_idx >= 4``).

    Returns:
        Tuple of ``(transformed_state, transformed_policy)`` as float32 arrays.

    Raises:
        ValueError: If ``sym_idx`` is outside ``[0, 7]`` or shapes are invalid.
    """
    if not 0 <= sym_idx < NUM_DIHEDRAL_SYMMETRIES:
        raise ValueError(f"sym_idx must be in [0, 7], got {sym_idx}.")
    state_arr = np.asarray(state, dtype=np.float32)
    policy_arr = np.asarray(policy, dtype=np.float32)
    expected_state_shape = (
        macros.INPUT_CHANNELS,
        macros.BOARD_SIZE,
        macros.BOARD_SIZE,
    )
    if state_arr.shape != expected_state_shape:
        raise ValueError(
            f"Expected state shape {expected_state_shape}, "
            f"got {state_arr.shape}."
        )
    if policy_arr.shape != (macros.NUM_ACTIONS,):
        raise ValueError(
            f"Expected policy shape ({macros.NUM_ACTIONS},), "
            f"got {policy_arr.shape}."
        )

    rot = sym_idx % 4
    flip = sym_idx >= 4

    aug_state = np.rot90(state_arr, k=rot, axes=(1, 2))
    board_policy = np.rot90(
        policy_arr[: macros.NUM_BOARD_POINTS].reshape(
            macros.BOARD_SIZE, macros.BOARD_SIZE
        ),
        k=rot,
    )
    if flip:
        aug_state = np.flip(aug_state, axis=2)
        board_policy = np.flip(board_policy, axis=1)

    aug_policy = np.empty((macros.NUM_ACTIONS,), dtype=np.float32)
    aug_policy[: macros.NUM_BOARD_POINTS] = board_policy.reshape(-1)
    aug_policy[macros.PASS_ACTION_INDEX] = policy_arr[macros.PASS_ACTION_INDEX]
    aug_policy[macros.COUPON_ACTION_INDEX] = policy_arr[
        macros.COUPON_ACTION_INDEX
    ]
    return np.array(aug_state, dtype=np.float32, copy=True, order="C"), (
        aug_policy
    )


def augment_dihedral(state: Any, policy: Any) -> list[tuple[Any, Any]]:
    """Expands one ``(state, policy)`` sample into all 8 dihedral symmetries.

    Args:
        state: Spatial state tensor of shape ``(9, 9, 9)``.
        policy: Policy distribution vector of shape ``(83,)``.

    Returns:
        List of 8 ``(transformed_state, transformed_policy)`` pairs.
    """
    return [
        apply_dihedral_symmetry(state, policy, sym_idx)
        for sym_idx in range(NUM_DIHEDRAL_SYMMETRIES)
    ]


def parse_sgf_metadata(header: str) -> tuple[float, game.CouponConfig]:
    """Extracts komi and Environmental Go coupon stack metadata from SGF header.

    Args:
        header: SGF root node text preceding the first move node.

    Returns:
        Tuple of ``(komi, CouponConfig)``.

    Raises:
        ValueError: If board size is unsupported or metadata values are invalid.
    """
    sz_match = re.search(r"(?<![A-Z])SZ\[([^\]]+)\]", header)
    if sz_match is not None and int(sz_match.group(1)) != macros.BOARD_SIZE:
        raise ValueError(
            f"Unsupported board size SZ[{sz_match.group(1)}]; "
            f"expected {macros.BOARD_SIZE}."
        )

    def _get_float(tag: str, default: float) -> float:
        match_obj = re.search(rf"(?<![A-Z]){tag}\[([^\]]+)\]", header)
        if match_obj is None:
            return default
        val = float(match_obj.group(1))
        if not math.isfinite(val):
            raise ValueError(f"Non-finite SGF tag {tag}[{match_obj.group(1)}].")
        return val

    def _get_int(tag: str, default: int) -> int:
        match_obj = re.search(rf"(?<![A-Z]){tag}\[([^\]]+)\]", header)
        if match_obj is None:
            return default
        return int(match_obj.group(1))

    komi = _get_float("KM", 7.5)
    top_coupon = _get_float("CT", 0.0)
    coupon_step = _get_float("CD", 0.5)
    num_coupons = _get_int("CN", 0)
    return komi, game.CouponConfig(
        top_coupon=top_coupon,
        coupon_step=coupon_step,
        num_coupons=num_coupons,
    )


def parse_sgf_result(sgf_text: str) -> tuple[float, float | None]:
    """Parses ``RE[...]`` outside comments into ``(win_target, final_score)``.

    Args:
        sgf_text: Full SGF file contents.

    Returns:
        Tuple of ``(win_target, final_score)`` where ``win_target`` is in
        ``{-1.0, 0.0, +1.0}`` (Black perspective) and ``final_score`` is a
        signed float for numeric/draw results or ``None`` for resignations.

    Raises:
        ValueError: If ``RE[...]`` is missing or malformed.
    """
    stripped = _COMMENT_RE.sub("", sgf_text)
    result_matches = _RESULT_RE.findall(stripped)
    if not result_matches:
        raise ValueError("SGF is missing RE[...] result tag.")
    token = result_matches[-1].strip()
    upper = token.upper()
    if upper in {"0", "DRAW", "VOID"}:
        return 0.0, 0.0
    if upper in {"B+R", "B+RESIGN", "B+T", "B+TIME"}:
        return 1.0, None
    if upper in {"W+R", "W+RESIGN", "W+T", "W+TIME"}:
        return -1.0, None
    num_match = re.fullmatch(r"([BW])\+([0-9]+(?:\.[0-9]+)?)", upper)
    if num_match is None:
        raise ValueError(f"Unsupported SGF result tag RE[{token}].")
    margin = float(num_match.group(2))
    if not math.isfinite(margin):
        raise ValueError(f"Non-finite SGF result margin RE[{token}].")
    if margin == 0.0:
        return 0.0, 0.0
    if num_match.group(1) == "B":
        return 1.0, margin
    return -1.0, -margin


def parse_playout_comment(comment: str) -> tuple[Any, int]:
    """Parses MCTS visit counts strictly from an SGF ``C[...]`` comment body.

    Args:
        comment: Contents inside ``C[...]`` formatted as comma-separated
            ``<move_idx> <visits>`` pairs.

    Returns:
        Tuple of ``(counts_array_83, total_visits)``.

    Raises:
        ValueError: If any token is malformed, out of range, or duplicated.
    """
    counts = np.zeros((macros.NUM_ACTIONS,), dtype=np.float32)
    seen: set[int] = set()
    total_visits = 0
    for raw_entry in comment.split(","):
        entry = raw_entry.strip()
        if not entry:
            continue
        pair_match = _PAIR_RE.match(entry)
        if pair_match is None:
            raise ValueError(f"Malformed playout comment entry: {entry!r}")
        move_idx = int(pair_match.group(1))
        visits = int(pair_match.group(2))
        if not 0 <= move_idx < macros.NUM_ACTIONS:
            raise ValueError(
                f"Move index {move_idx} out of range [0, {macros.NUM_ACTIONS})."
            )
        if move_idx in seen:
            raise ValueError(f"Duplicate move index {move_idx} in comment.")
        seen.add(move_idx)
        counts[move_idx] = float(visits)
        total_visits += visits
    return counts, total_visits


def _parse_sgf_action(color_ch: str, coord: str) -> game.Action:
    """Converts an SGF color and coordinate token into a ``game.Action``."""
    color = macros.BLACK if color_ch == "B" else macros.WHITE
    if coord == "":
        return game.Action(color, macros.PASS)
    if coord == "zz":
        return game.Action(color, macros.COUPON)
    if len(coord) == 2:
        row = ord(coord[0]) - ord("a")
        col = ord(coord[1]) - ord("a")
        if 0 <= row < macros.BOARD_SIZE and 0 <= col < macros.BOARD_SIZE:
            return game.Action(color, macros.PLAY, x=row, y=col)
    raise ValueError(f"Invalid SGF move token: ;{color_ch}[{coord}]")


@overload
def save(
    filename: str,
    min_playouts: int = ...,
    augment: bool = ...,
    skip_resign: bool = ...,
    skip_after_pass: bool = ...,
    return_ownership: Literal[False] = ...,
) -> tuple[Any, Any, Any, Any]: ...


@overload
def save(
    filename: str,
    min_playouts: int,
    augment: bool,
    skip_resign: bool,
    skip_after_pass: bool,
    return_ownership: Literal[True],
) -> tuple[Any, Any, Any, Any, Any]: ...


@overload
def save(
    filename: str,
    min_playouts: int = ...,
    augment: bool = ...,
    skip_resign: bool = ...,
    skip_after_pass: bool = ...,
    *,
    return_ownership: Literal[True],
) -> tuple[Any, Any, Any, Any, Any]: ...


def save(
    filename: str,
    min_playouts: int = SAMPLE_PLAYOUT_NUM + 1,
    augment: bool = False,
    skip_resign: bool = True,
    skip_after_pass: bool = False,
    return_ownership: bool = False,
) -> tuple[Any, Any, Any, Any] | tuple[Any, Any, Any, Any, Any]:
    """Parses one C++-generated Environmental Go SGF file into training arrays.

    Args:
        filename: Path to the SGF file.
        min_playouts: Minimum total visit count in ``C[...]`` required to keep
            a training example (must be ``>= 1``).
        augment: If True, expands every retained example into all 8 dihedral
            symmetries.
        skip_resign: If True, returns empty arrays when ``RE[...]`` is a
            resignation (lacking an exact numeric score target).
        skip_after_pass: If True, omits positions where ``state.passes >= 1``
            (opponent just passed). Because the 9-channel NN input lacks a
            pass-count plane while MCTS already evaluates a game-ending second
            pass exactly, excluding these prevents ``passes == 1`` winning
            pass targets from leaking high PASS priors onto ``passes == 0``.
        return_ownership: If True, appends ``ownership`` of shape ``(N, 9, 9)``
            (``int8``, values in ``{-1, 0, +1}`` or ``OWNERSHIP_UNKNOWN`` on
            resignations) as a 5th return element.

    Returns:
        4-tuple ``(states, policies, wins, remaining_scores)`` by default, or
        5-tuple with ``ownership`` when ``return_ownership=True``.

    Raises:
        ValueError: If ``min_playouts < 1`` or the SGF contains invalid tags,
            coordinates, comments, or illegal moves.
    """
    if min_playouts < 1:
        raise ValueError(f"min_playouts must be >= 1, got {min_playouts}.")

    with open(filename, encoding="utf-8") as file_object:
        sgf_text = file_object.read()

    win_target, final_score = parse_sgf_result(sgf_text)
    if final_score is None and skip_resign:
        return _empty_save_result(return_ownership)

    first_move = _MOVE_RE.search(sgf_text)
    header = sgf_text[: first_move.start()] if first_move else sgf_text
    moves_text = sgf_text[first_move.start() :] if first_move else ""

    komi, coupon_config = parse_sgf_metadata(header)
    state = game.Game(
        macros.BOARD_SIZE,
        handi=0,
        komi=komi,
        gui=False,
        coupon_config=coupon_config,
    )

    states: list[Any] = []
    policies: list[Any] = []
    scores: list[float] = []
    num_plies = 0

    for move_match in _MOVE_RE.finditer(moves_text):
        color_ch, coord, comment = move_match.groups()
        action = _parse_sgf_action(color_ch, coord)
        if state.done or not state.is_legal_action(action):
            raise ValueError(
                f"Illegal move ;{color_ch}[{coord}] in {filename} "
                f"at turn {state.turns}."
            )
        if comment is not None and not (skip_after_pass and state.passes >= 1):
            counts, num_playouts = parse_playout_comment(comment)
            if num_playouts >= min_playouts:
                num_plies += 1
                encoded = nn_player.get_nn_input(state)
                policy = counts / np.float32(num_playouts)
                rem_score = (
                    0.0
                    if final_score is None
                    else (final_score - (state.coupon_score_diff - state.komi))
                    / macros.SCORE_SCALE
                )
                if augment:
                    for aug_state, aug_policy in augment_dihedral(
                        encoded, policy
                    ):
                        states.append(aug_state)
                        policies.append(aug_policy)
                        scores.append(rem_score)
                else:
                    states.append(encoded)
                    policies.append(policy)
                    scores.append(rem_score)
        state.move(action)

    if not states:
        return _empty_save_result(return_ownership)

    states_arr = np.stack(states, axis=0).astype(np.float32)
    policies_arr = np.stack(policies, axis=0).astype(np.float32)
    wins_arr = np.full((len(states),), win_target, dtype=np.float32)
    scores_arr = np.array(scores, dtype=np.float32)
    if return_ownership:
        own_arr = _build_ownership_batch(state, final_score, num_plies, augment)
        return states_arr, policies_arr, wins_arr, scores_arr, own_arr
    return states_arr, policies_arr, wins_arr, scores_arr


def _save_for_shard(
    filepath: str,
    min_playouts: int,
    augment: bool,
    skip_resign: bool,
    skip_after_pass: bool,
    with_ownership: bool,
) -> tuple[Any, Any, Any, Any, Any | None]:
    """Runs ``save`` and normalizes output to a 5-tuple for sharding."""
    if with_ownership:
        return save(
            filepath,
            min_playouts=min_playouts,
            augment=augment,
            skip_resign=skip_resign,
            skip_after_pass=skip_after_pass,
            return_ownership=True,
        )
    states, policies, wins, scores = save(
        filepath,
        min_playouts=min_playouts,
        augment=augment,
        skip_resign=skip_resign,
        skip_after_pass=skip_after_pass,
        return_ownership=False,
    )
    return states, policies, wins, scores, None


def _save_worker(
    args: tuple[str, int, bool, bool, bool, bool],
) -> tuple[Any, Any, Any, Any, Any | None]:
    """Process-pool worker wrapper for ``_save_for_shard``."""
    return _save_for_shard(*args)


def _write_shard_records(
    fout: Any,
    own_fout: Any | None,
    records: Iterable[tuple[Any, Any, Any, Any, Any | None]],
) -> int:
    """Writes non-empty game records to the shard and optional ownership."""
    total_written = 0
    for states, policies, wins, scores, ownership in records:
        if len(states) == 0:
            continue
        np.save(fout, states)
        np.save(fout, policies)
        np.save(fout, wins)
        np.save(fout, scores)
        if own_fout is not None and ownership is not None:
            np.save(own_fout, ownership)
        total_written += len(states)
    return total_written


def read_from_sgf(
    game_dir: str,
    save_file: str,
    min_playouts: int = SAMPLE_PLAYOUT_NUM + 1,
    augment: bool = True,
    skip_resign: bool = True,
    max_workers: int | None = None,
    skip_after_pass: bool = False,
    with_ownership: bool = False,
) -> int:
    """Converts a directory of SGF files into appended 4-tuple NumPy shards.

    Args:
        game_dir: Root directory containing ``.sgf`` files.
        save_file: Output binary shard file path.
        min_playouts: Minimum visits required per move to include a sample.
        augment: Whether to apply 8-fold dihedral symmetry augmentation.
        skip_resign: Whether to skip games ending by resignation.
        max_workers: Optional worker count; ``1`` runs in-process.
        skip_after_pass: Whether to skip ``state.passes >= 1`` positions.
        with_ownership: Whether to write aligned companion ``.own.npy`` maps.

    Returns:
        Total number of training examples written across all SGF files.
    """
    sgf_paths: list[str] = []
    for root, _, files in os.walk(game_dir, topdown=False):
        for name in sorted(files):
            if name.endswith(".sgf"):
                sgf_paths.append(os.path.join(root, name))
    sgf_paths.sort()

    parent_dir = os.path.dirname(save_file)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    with contextlib.ExitStack() as stack:
        fout = stack.enter_context(open(save_file, "ab+"))
        own_fout = (
            stack.enter_context(open(ownership_path_for(save_file), "ab+"))
            if with_ownership
            else None
        )
        if max_workers == 1:
            records: Iterable[tuple[Any, Any, Any, Any, Any | None]] = (
                _save_for_shard(
                    path,
                    min_playouts,
                    augment,
                    skip_resign,
                    skip_after_pass,
                    with_ownership,
                )
                for path in _progress(sgf_paths)
            )
            return _write_shard_records(fout, own_fout, records)
        tasks = [
            (
                path,
                min_playouts,
                augment,
                skip_resign,
                skip_after_pass,
                with_ownership,
            )
            for path in sgf_paths
        ]
        executor = stack.enter_context(
            concurrent.futures.ProcessPoolExecutor(max_workers=max_workers)
        )
        return _write_shard_records(
            fout, own_fout, _progress(executor.map(_save_worker, tasks))
        )


def generate_training_data(
    num_games: int,
    save_train_file: str,
    save_val_file: str,
    train_split: float = 0.8,
    playouts: int = 50,
    augment: bool = True,
) -> None:
    """Runs Python NN self-play games and writes 4-tuple train/val shards.

    Args:
        num_games: Number of self-play games to generate.
        save_train_file: Output path for training shard.
        save_val_file: Output path for validation shard.
        train_split: Probability of assigning a game to the training split.
        playouts: MCTS simulations per move.
        augment: Whether to apply 8-fold dihedral symmetry augmentation.
    """
    black = nn_player.NNPlayer(macros.BOARD_SIZE, macros.BLACK, playouts)
    white = nn_player.NNPlayer(macros.BOARD_SIZE, macros.WHITE, playouts)
    for out_path in (save_train_file, save_val_file):
        parent_dir = os.path.dirname(out_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
    with (
        open(save_train_file, "ab+") as train_file,
        open(save_val_file, "ab+") as val_file,
    ):
        for _ in _progress(range(num_games)):
            current_match = match.Match(black, white, gui=False, save_data=True)
            current_match.play()
            states, policies, wins, scores = current_match.get_train_data()
            if len(states) == 0:
                continue
            if augment:
                aug_states = []
                aug_policies = []
                aug_wins = []
                aug_scores = []
                for idx, state_item in enumerate(states):
                    for st_sym, pol_sym in augment_dihedral(
                        state_item, policies[idx]
                    ):
                        aug_states.append(st_sym)
                        aug_policies.append(pol_sym)
                        aug_wins.append(float(wins[idx]))
                        aug_scores.append(float(scores[idx]))
                states = np.stack(aug_states, axis=0).astype(np.float32)
                policies = np.stack(aug_policies, axis=0).astype(np.float32)
                wins = np.array(aug_wins, dtype=np.float32)
                scores = np.array(aug_scores, dtype=np.float32)
            target = train_file if random.random() < train_split else val_file
            np.save(target, states)
            np.save(target, policies)
            np.save(target, wins)
            np.save(target, scores)


def build_arg_parser() -> argparse.ArgumentParser:
    """Builds the CLI argument parser for dataset generation commands."""
    parser = argparse.ArgumentParser(
        description="Generate Environmental Go training shards."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    sgf_parser = subparsers.add_parser(
        "read_from_sgf", help="Convert SGF directory into 4-tuple NumPy shards."
    )
    sgf_parser.add_argument("game_dir", help="Directory containing .sgf files.")
    sgf_parser.add_argument("save_file", help="Output .npy shard file path.")
    sgf_parser.add_argument(
        "--min-playouts",
        type=int,
        default=SAMPLE_PLAYOUT_NUM + 1,
        help="Minimum MCTS visits per move to retain.",
    )
    sgf_parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Disable 8-fold dihedral symmetry augmentation.",
    )
    sgf_parser.add_argument(
        "--include-resign",
        action="store_true",
        help="Include resignation games with 0.0 score targets.",
    )
    sgf_parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Number of worker processes (1 runs in-process).",
    )
    sgf_parser.add_argument(
        "--skip-after-pass",
        action="store_true",
        help="Omit targets when passes >= 1 (exact terminal pass).",
    )
    sgf_parser.add_argument(
        "--with-ownership",
        action="store_true",
        help="Write companion .own.npy Tromp-Taylor ownership maps.",
    )

    selfplay_parser = subparsers.add_parser(
        "generate_training_data",
        help="Generate shards via Python NN self-play.",
    )
    selfplay_parser.add_argument("num_games", type=int)
    selfplay_parser.add_argument("save_train_file")
    selfplay_parser.add_argument("save_val_file")
    selfplay_parser.add_argument("--train-split", type=float, default=0.8)
    selfplay_parser.add_argument("--playouts", type=int, default=50)
    selfplay_parser.add_argument("--no-augment", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Dispatches CLI subcommands via argparse."""
    args = build_arg_parser().parse_args(argv)
    if args.command == "read_from_sgf":
        read_from_sgf(
            game_dir=args.game_dir,
            save_file=args.save_file,
            min_playouts=args.min_playouts,
            augment=not args.no_augment,
            skip_resign=not args.include_resign,
            max_workers=args.max_workers,
            skip_after_pass=args.skip_after_pass,
            with_ownership=args.with_ownership,
        )
    elif args.command == "generate_training_data":
        generate_training_data(
            num_games=args.num_games,
            save_train_file=args.save_train_file,
            save_val_file=args.save_val_file,
            train_split=args.train_split,
            playouts=args.playouts,
            augment=not args.no_augment,
        )


if __name__ == "__main__":
    main()
