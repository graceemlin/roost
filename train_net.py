"""Dual-head PyTorch training loop and TorchScript exporter for Roost."""

import argparse
from collections.abc import Iterable
from collections.abc import Sequence
import contextlib
import dataclasses
import hashlib
import importlib.util
import inspect
import math
import operator
import os
import random
import re
from typing import Any
from typing import cast
from typing import overload
from typing import Self

import numpy as np

import generate_data
import macros

try:
    import torch

    try:
        from torch.utils import tensorboard
    except ImportError:
        tensorboard = None  # type: ignore[assignment]

    import net
except ImportError:
    torch = None  # type: ignore[assignment]
    tensorboard = None  # type: ignore[assignment]
    net = None  # type: ignore[assignment]

try:
    import tqdm
except ImportError:
    tqdm = None

DEFAULT_EPOCHS: int = 75
DEFAULT_BATCH_SIZE: int = 256
DEFAULT_TRAIN_TEST_SPLIT: float = 0.85
DEFAULT_SAMPLE_INCLUDE_PROB: float = 1.0
DEFAULT_SAMPLES_PER_EPOCH: int = 500
DEFAULT_LR: float = 1e-4
DEFAULT_WEIGHT_DECAY: float = 1e-4
DEFAULT_LAMBDA_SCORE: float = 0.5
DEFAULT_LAMBDA_OWNERSHIP: float = 0.15
DEFAULT_ARCH: str = "v1"
DEFAULT_CHANNELS: int = 64
DEFAULT_NUM_BLOCKS: int = 5
# Typical 9x9 ResNet mini-batch gradient L2 norms are 4-15; cap only spikes.
DEFAULT_MAX_GRAD_NORM: float = 50.0
DEFAULT_ONNX_OPSET: int = 17
# Keep fallback VALID_ARCHES in sync with net.py and tools/train_loop.py.
VALID_ARCHES: tuple[str, ...] = (
    net.VALID_ARCHES if net is not None else ("v1", "v2")
)
_NUM_DIHEDRAL_SYMMETRIES: int = 8
_MAX_GPU_RESIDENT_BYTES: int = 2 * 1024 * 1024 * 1024
_SHARD_GEN_RE = re.compile(r"gen_(\d+)\.npy")

ExampleTuple = tuple[Any, Any, float, float]
ShardChunk = tuple[Any, Any, Any, Any]


def _build_dihedral_perms(
    board_size: int = macros.BOARD_SIZE,
) -> tuple[list[list[int]], list[list[int]]]:
    """Builds 8 gather-index tables for D4 board and policy symmetries."""
    base = [
        [row * board_size + col for col in range(board_size)]
        for row in range(board_size)
    ]
    board_area = board_size * board_size
    board_perms: list[list[int]] = []
    policy_perms: list[list[int]] = []
    for sym_idx in range(_NUM_DIHEDRAL_SYMMETRIES):
        grid = [row[:] for row in base]
        for _ in range(sym_idx % 4):
            grid = [
                [grid[col][board_size - 1 - row] for col in range(board_size)]
                for row in range(board_size)
            ]
        if sym_idx >= 4:
            grid = [row[::-1] for row in grid]
        flat = [val for row in grid for val in row]
        board_perms.append(flat)
        policy_perms.append([*flat, board_area, board_area + 1])
    return board_perms, policy_perms


_DIHEDRAL_BOARD_PERMS, _DIHEDRAL_POLICY_PERMS = _build_dihedral_perms()


def _dihedral_tables(device: Any) -> tuple[Any, Any]:
    """Returns ``(board_perms, policy_perms)`` long tensors on ``device``."""
    if torch is None:
        raise ImportError("PyTorch is required for dihedral augmentation.")
    return (
        torch.tensor(_DIHEDRAL_BOARD_PERMS, dtype=torch.long, device=device),
        torch.tensor(_DIHEDRAL_POLICY_PERMS, dtype=torch.long, device=device),
    )


def apply_batch_dihedral(
    states: Any,
    policies: Any,
    sym_indices: Any | None = None,
    tables: tuple[Any, Any] | None = None,
) -> tuple[Any, Any]:
    """Applies per-sample D4 symmetries to batched ``(states, policies)``.

    Transforms all spatial channels and board policy entries ``0..80``
    identically while keeping ``PASS`` (81) and ``COUPON`` (82) unchanged.
    """
    if torch is None:
        raise ImportError("PyTorch is required for dihedral augmentation.")
    batch_size, channels, height, width = states.shape
    board_area = height * width
    board_perms, policy_perms = (
        tables if tables is not None else _dihedral_tables(states.device)
    )
    if sym_indices is None:
        syms = torch.randint(
            0, _NUM_DIHEDRAL_SYMMETRIES, (batch_size,), device=states.device
        )
    else:
        syms = sym_indices.to(device=states.device, dtype=torch.long)
    state_idx = board_perms[syms].unsqueeze(1).expand(-1, channels, -1)
    aug_states = (
        states.reshape(batch_size, channels, board_area)
        .gather(2, state_idx)
        .reshape(batch_size, channels, height, width)
    )
    aug_policies = policies.gather(1, policy_perms[syms])
    return aug_states, aug_policies


def apply_batch_ownership_dihedral(
    ownership: Any,
    sym_indices: Any,
    board_perms: Any,
) -> Any:
    """Applies per-sample D4 symmetries to batched ``[B, H, W]`` ownership."""
    if torch is None:
        raise ImportError("PyTorch is required for dihedral augmentation.")
    batch_size, height, width = ownership.shape
    board_area = height * width
    syms = sym_indices.to(device=ownership.device, dtype=torch.long)
    return (
        ownership.reshape(batch_size, board_area)
        .gather(1, board_perms[syms])
        .reshape(batch_size, height, width)
    )


@dataclasses.dataclass
class TrainConfig:
    """Hyperparameters and paths for dual-head Environmental Go training."""

    data_dir: str
    save_name: str
    checkpoint: str | None = None
    epochs: int = DEFAULT_EPOCHS
    batch_size: int = DEFAULT_BATCH_SIZE
    train_split: float = DEFAULT_TRAIN_TEST_SPLIT
    sample_include_prob: float = DEFAULT_SAMPLE_INCLUDE_PROB
    samples_per_epoch: int = DEFAULT_SAMPLES_PER_EPOCH
    lr: float = DEFAULT_LR
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    lambda_score: float = DEFAULT_LAMBDA_SCORE
    lambda_ownership: float = DEFAULT_LAMBDA_OWNERSHIP
    arch: str = DEFAULT_ARCH
    channels: int = DEFAULT_CHANNELS
    num_blocks: int = DEFAULT_NUM_BLOCKS
    log_dir: str | None = "runs/envgo"
    seed: int | None = None
    augment: bool = False
    legacy_before_gen: int = 0
    amp: bool = False
    export_onnx: bool = False
    max_grad_norm: float = DEFAULT_MAX_GRAD_NORM


def _progress(items: Iterable[Any]) -> Iterable[Any]:
    """Wraps ``items`` in tqdm when available."""
    if tqdm is None:
        return items
    return cast(Iterable[Any], tqdm.tqdm(items))


def _get_device() -> Any:
    """Returns the active PyTorch compute device."""
    if torch is None:
        raise ImportError("PyTorch is required for training.")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _merge_shard_chunks(
    chunks: Sequence[ShardChunk],
    ownership_chunks: Sequence[Any | None] | None,
    has_own: bool,
    consume: bool,
) -> tuple[Any, Any, Any, Any, Any | None]:
    """Copies chunks into pre-allocated contiguous arrays."""
    total = sum(int(chunk[0].shape[0]) for chunk in chunks)
    first_s, first_p = chunks[0][0], chunks[0][1]
    states = np.empty((total, *first_s.shape[1:]), dtype=np.float32)
    policies = np.empty((total, *first_p.shape[1:]), dtype=np.float32)
    wins = np.empty((total,), dtype=np.float32)
    scores = np.empty((total,), dtype=np.float32)
    own_shape = (total, macros.BOARD_SIZE, macros.BOARD_SIZE)
    merged_own: Any | None = (
        np.empty(own_shape, dtype=np.int8) if has_own else None
    )
    chunk_list = chunks if consume and isinstance(chunks, list) else None
    own_list = (
        ownership_chunks
        if consume and isinstance(ownership_chunks, list)
        else None
    )
    end = total
    for idx in range(len(chunks) - 1, -1, -1):
        chunk = chunk_list.pop() if chunk_list is not None else chunks[idx]
        c_states, c_policies, c_wins, c_scores = chunk
        del chunk
        start = end - int(c_states.shape[0])
        states[start:end] = c_states
        policies[start:end] = c_policies
        wins[start:end] = c_wins
        scores[start:end] = c_scores
        own: Any | None = None
        if own_list is not None:
            own = own_list.pop()
        elif ownership_chunks is not None:
            own = ownership_chunks[idx]
        if merged_own is not None:
            merged_own[start:end] = (
                own if own is not None else generate_data.OWNERSHIP_UNKNOWN
            )
        end = start
    return states, policies, wins, scores, merged_own


class ShardExamples(Sequence[ExampleTuple]):
    """Compact contiguous float32 storage for 4-tuple training examples."""

    def __init__(
        self,
        states: Any,
        policies: Any,
        wins: Any,
        scores: Any,
        ownership: Any | None = None,
    ) -> None:
        self.states = np.ascontiguousarray(states, dtype=np.float32)
        self.policies = np.ascontiguousarray(policies, dtype=np.float32)
        self.wins = np.ascontiguousarray(wins, dtype=np.float32)
        self.scores = np.ascontiguousarray(scores, dtype=np.float32)
        counts = (
            self.states.shape[0],
            self.policies.shape[0],
            self.wins.shape[0],
            self.scores.shape[0],
        )
        if len(set(counts)) != 1:
            raise ValueError(f"Mismatched example counts: {counts}.")
        if ownership is None:
            self.ownership: Any | None = None
        else:
            own_arr = np.ascontiguousarray(ownership, dtype=np.int8)
            expected = (
                self.states.shape[0],
                macros.BOARD_SIZE,
                macros.BOARD_SIZE,
            )
            if own_arr.shape != expected:
                raise ValueError(
                    f"Mismatched ownership shape {own_arr.shape}; "
                    f"expected {expected}."
                )
            self.ownership = own_arr

    @classmethod
    def from_chunks(
        cls,
        chunks: Sequence[ShardChunk],
        ownership_chunks: Sequence[Any | None] | None = None,
        *,
        consume: bool = False,
    ) -> Self:
        """Builds a compact ``ShardExamples`` from 4-array shard chunks."""
        if not chunks:
            empty_state_shape = (
                0,
                macros.INPUT_CHANNELS,
                macros.BOARD_SIZE,
                macros.BOARD_SIZE,
            )
            return cls(
                np.zeros(empty_state_shape, dtype=np.float32),
                np.zeros((0, macros.NUM_ACTIONS), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )
        if ownership_chunks is not None and len(ownership_chunks) != len(
            chunks
        ):
            raise ValueError(
                f"Mismatched ownership chunk count: {len(ownership_chunks)} "
                f"vs {len(chunks)}."
            )
        has_own = ownership_chunks is not None and any(
            own is not None for own in ownership_chunks
        )
        if len(chunks) == 1:
            single = chunks[0]
            own_single = (
                ownership_chunks[0]
                if has_own and ownership_chunks is not None
                else None
            )
            if consume and isinstance(chunks, list):
                chunks.clear()
            if consume and isinstance(ownership_chunks, list):
                ownership_chunks.clear()
            return cls(*single, ownership=own_single)
        states, policies, wins, scores, merged_own = _merge_shard_chunks(
            chunks, ownership_chunks, has_own=has_own, consume=consume
        )
        return cls(states, policies, wins, scores, ownership=merged_own)

    def __len__(self) -> int:
        return int(self.states.shape[0])

    @overload
    def __getitem__(self, idx: int) -> ExampleTuple: ...

    @overload
    def __getitem__(self, idx: slice) -> Self: ...

    def __getitem__(self, idx: int | slice) -> ExampleTuple | Self:
        if isinstance(idx, slice):
            return type(self)(
                self.states[idx].copy(),
                self.policies[idx].copy(),
                self.wins[idx].copy(),
                self.scores[idx].copy(),
                ownership=(
                    self.ownership[idx].copy()
                    if self.ownership is not None
                    else None
                ),
            )
        index = operator.index(idx)
        return (
            self.states[index],
            self.policies[index],
            float(self.wins[index]),
            float(self.scores[index]),
        )


def _subsample_chunk(
    chunk: ShardChunk,
    sample_include_prob: float,
    rng: random.Random,
    ownership: Any | None = None,
) -> tuple[ShardChunk, Any | None] | None:
    """Subsamples one shard block with per-row Bernoulli draws."""
    states, policies, wins, scores = chunk
    num_items = states.shape[0]
    if sample_include_prob >= 1.0:
        return (chunk, ownership) if num_items > 0 else None
    kept = [
        idx for idx in range(num_items) if rng.random() < sample_include_prob
    ]
    if not kept:
        return None
    sub_chunk: ShardChunk = (
        states[kept],
        policies[kept],
        wins[kept],
        scores[kept],
    )
    sub_own = ownership[kept] if ownership is not None else None
    return sub_chunk, sub_own


def _assign_train_split(
    shard_name: str, record_idx: int, train_split: float
) -> bool:
    """Assigns one shard game block to train or val using a stable hash."""
    if train_split <= 0.0:
        return False
    if train_split >= 1.0:
        return True
    digest = hashlib.blake2b(
        f"{shard_name}:{record_idx}".encode(), digest_size=8
    ).digest()
    unit = int.from_bytes(digest, "big") / float(1 << 64)
    return unit < train_split


def _discover_shard_paths(dataset_dir: str) -> list[str]:
    """Lists ``.npy`` shard paths under ``dataset_dir``, skipping companion."""
    shard_paths: list[str] = []
    for root, dirs, files in os.walk(dataset_dir, topdown=True):
        dirs[:] = sorted(name for name in dirs if name != "quarantined")
        for name in sorted(files):
            if name.endswith(".npy") and not name.endswith(".own.npy"):
                shard_paths.append(os.path.join(root, name))
    shard_paths.sort()
    return shard_paths


def _is_legacy_shard(shard_name: str, legacy_before_gen: int) -> bool:
    """Returns True when ``shard_name`` is a legacy 8x pre-augmented shard."""
    if legacy_before_gen <= 0:
        return False
    match = _SHARD_GEN_RE.fullmatch(shard_name)
    return match is not None and int(match.group(1)) < legacy_before_gen


def _dedup_legacy_chunk(
    chunk: ShardChunk, ownership: Any | None = None
) -> tuple[ShardChunk, Any | None]:
    """Keeps every 8th (identity) row from a legacy 8x pre-augmented block."""
    states, policies, wins, scores = chunk
    num_items = states.shape[0]
    if num_items == 0 or num_items % _NUM_DIHEDRAL_SYMMETRIES != 0:
        return chunk, ownership
    step = _NUM_DIHEDRAL_SYMMETRIES
    dedup_chunk: ShardChunk = (
        states[::step].copy(),
        policies[::step].copy(),
        wins[::step].copy(),
        scores[::step].copy(),
    )
    dedup_own = ownership[::step].copy() if ownership is not None else None
    return dedup_chunk, dedup_own


def _load_one_record(
    fin: Any,
    own_fin: Any | None,
    path: str,
    own_path: Any,
    expected_spatial: tuple[int, int, int],
) -> tuple[ShardChunk, Any | None]:
    """Reads and validates one game block from shard and optional ownership."""
    try:
        states = np.asarray(np.load(fin, allow_pickle=False), dtype=np.float32)
        policies = np.asarray(
            np.load(fin, allow_pickle=False), dtype=np.float32
        )
        wins = np.asarray(np.load(fin, allow_pickle=False), dtype=np.float32)
        scores = np.asarray(np.load(fin, allow_pickle=False), dtype=np.float32)
    except EOFError as exc:
        raise ValueError(f"Truncated 4-tuple shard record in {path}.") from exc

    if states.ndim != 4 or states.shape[1:] != expected_spatial:
        raise ValueError(
            f"Invalid states shape {states.shape} in {path}; "
            f"expected (N, {expected_spatial[0]}, "
            f"{expected_spatial[1]}, {expected_spatial[2]})."
        )
    num_items = states.shape[0]
    if policies.shape != (num_items, macros.NUM_ACTIONS):
        raise ValueError(f"Invalid policies shape {policies.shape} in {path}.")
    if wins.shape != (num_items,) or scores.shape != (num_items,):
        raise ValueError(
            f"Invalid target shapes wins={wins.shape}, "
            f"scores={scores.shape} in {path}."
        )
    ownership: Any | None = None
    if own_fin is not None:
        try:
            ownership = np.asarray(
                np.load(own_fin, allow_pickle=False), dtype=np.int8
            )
        except EOFError as exc:
            raise ValueError(
                f"Truncated ownership record in {own_path}."
            ) from exc
        expected_own = (num_items, macros.BOARD_SIZE, macros.BOARD_SIZE)
        if ownership.shape != expected_own:
            raise ValueError(
                f"Invalid ownership shape {ownership.shape} in {own_path}; "
                f"expected {expected_own}."
            )
    return (states, policies, wins, scores), ownership


def load_numpy_shards(
    dataset_dir: str,
    train_split: float = DEFAULT_TRAIN_TEST_SPLIT,
    sample_include_prob: float = DEFAULT_SAMPLE_INCLUDE_PROB,
    seed: int | None = None,
    legacy_before_gen: int = 0,
) -> tuple[ShardExamples, ShardExamples]:
    """Loads 4-tuple ``(state, policy, win, score)`` NumPy shards.

    Assigns each game block to train or validation with a stable hash of
    ``(shard_basename, record_index)`` so games never cross splits across
    generations. Loads aligned companion ``.own.npy`` files when present and
    ignores non-``.npy`` files and ``quarantined`` directories.

    Args:
        dataset_dir: Directory containing NumPy shard files written by
            ``generate_data.py``.
        train_split: Fraction of game blocks assigned to the train split.
        sample_include_prob: Subsampling probability per state.
        seed: Optional RNG seed for deterministic row subsampling.
        legacy_before_gen: Deduplicate 8x pre-augmented ``gen_NNNN.npy`` shards
            with ``NNNN < legacy_before_gen`` down to 1x identity rows.

    Returns:
        Tuple of ``(train_examples, val_examples)`` where each item is
        ``(state[9,9,9], policy[83], win_target, remaining_score_target)``.

    Raises:
        ValueError: If shard tensor shapes are invalid or mismatched.
    """
    rng = random.Random(seed)
    train_chunks: list[ShardChunk] = []
    val_chunks: list[ShardChunk] = []
    train_own_chunks: list[Any | None] = []
    val_own_chunks: list[Any | None] = []
    expected_spatial = (
        macros.INPUT_CHANNELS,
        macros.BOARD_SIZE,
        macros.BOARD_SIZE,
    )

    shard_paths = _discover_shard_paths(dataset_dir)

    for path in _progress(shard_paths):
        shard_name = os.path.basename(path)
        is_legacy = _is_legacy_shard(shard_name, legacy_before_gen)
        own_path = generate_data.ownership_path_for(path)
        record_idx = 0
        with contextlib.ExitStack() as stack:
            fin = stack.enter_context(open(path, "rb"))
            own_fin = (
                stack.enter_context(open(own_path, "rb"))
                if own_path.exists()
                else None
            )
            while fin.peek(1):
                raw_chunk, raw_own = _load_one_record(
                    fin, own_fin, path, own_path, expected_spatial
                )
                is_train = _assign_train_split(
                    shard_name, record_idx, train_split
                )
                record_idx += 1
                if is_legacy:
                    raw_chunk, raw_own = _dedup_legacy_chunk(raw_chunk, raw_own)
                sub = _subsample_chunk(
                    raw_chunk, sample_include_prob, rng, ownership=raw_own
                )
                if sub is not None:
                    sub_chunk, sub_own = sub
                    if is_train:
                        train_chunks.append(sub_chunk)
                        train_own_chunks.append(sub_own)
                    else:
                        val_chunks.append(sub_chunk)
                        val_own_chunks.append(sub_own)
            if own_fin is not None and own_fin.peek(1):
                raise ValueError(
                    f"Extra trailing ownership records in {own_path}."
                )
    train_examples = ShardExamples.from_chunks(
        train_chunks, train_own_chunks, consume=True
    )
    val_examples = ShardExamples.from_chunks(
        val_chunks, val_own_chunks, consume=True
    )
    return train_examples, val_examples


class TensorBatchLoader:
    """Vectorized batch slicer over ``ShardExamples`` with CUDA residency."""

    def __init__(
        self,
        examples: ShardExamples,
        batch_size: int,
        shuffle: bool,
        device: Any | None = None,
    ) -> None:
        if torch is None:
            raise ImportError("PyTorch is required for TensorBatchLoader.")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        self._batch_size = batch_size
        self._shuffle = shuffle
        self._num_examples = len(examples)
        states_t = torch.from_numpy(examples.states)
        policies_t = torch.from_numpy(examples.policies)
        wins_t = torch.from_numpy(examples.wins)
        scores_t = torch.from_numpy(examples.scores)
        own_t: Any | None = (
            torch.from_numpy(examples.ownership)
            if examples.ownership is not None
            else None
        )
        if self._fits_on_cuda(examples, device):
            states_t = states_t.to(device)
            policies_t = policies_t.to(device)
            wins_t = wins_t.to(device)
            scores_t = scores_t.to(device)
            if own_t is not None:
                own_t = own_t.to(device)
        self._states = states_t
        self._policies = policies_t
        self._wins = wins_t
        self._scores = scores_t
        self._ownership = own_t
        self._tensor_device = states_t.device

    @staticmethod
    def _fits_on_cuda(examples: ShardExamples, device: Any | None) -> bool:
        """Returns True when ``examples`` fits within safe CUDA RAM limits."""
        if device is None or getattr(device, "type", None) != "cuda":
            return False
        own_bytes = (
            examples.ownership.nbytes if examples.ownership is not None else 0
        )
        total_bytes = (
            examples.states.nbytes
            + examples.policies.nbytes
            + examples.wins.nbytes
            + examples.scores.nbytes
            + own_bytes
        )
        if total_bytes > _MAX_GPU_RESIDENT_BYTES:
            return False
        try:
            free_bytes, _ = torch.cuda.mem_get_info(device)
        except (AttributeError, RuntimeError):
            return False
        return total_bytes <= free_bytes // 2

    def __len__(self) -> int:
        if self._num_examples == 0:
            return 0
        return math.ceil(self._num_examples / self._batch_size)

    def __iter__(self) -> Iterable[tuple[Any, ...]]:
        if self._num_examples == 0:
            return
        indices: Any = (
            torch.randperm(self._num_examples, device=self._tensor_device)
            if self._shuffle
            else None
        )
        for start in range(0, self._num_examples, self._batch_size):
            sel: Any = (
                indices[start : start + self._batch_size]
                if indices is not None
                else slice(start, start + self._batch_size)
            )
            if self._ownership is not None:
                yield (
                    self._states[sel],
                    self._policies[sel],
                    self._wins[sel],
                    self._scores[sel],
                    self._ownership[sel],
                )
            else:
                yield (
                    self._states[sel],
                    self._policies[sel],
                    self._wins[sel],
                    self._scores[sel],
                )


def _amp_settings(device: Any, amp: bool) -> tuple[Any | None, Any | None]:
    """Returns ``(autocast_dtype, grad_scaler)`` for CUDA AMP when enabled."""
    if not amp or torch is None or getattr(device, "type", None) != "cuda":
        return None, None
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8:
        return torch.bfloat16, None
    return torch.float16, torch.amp.GradScaler("cuda")


def _autocast_context(amp_dtype: Any | None) -> Any:
    """Returns a CUDA autocast context or a null context."""
    if amp_dtype is None or torch is None:
        return contextlib.nullcontext()
    return torch.amp.autocast("cuda", dtype=amp_dtype)


def _snapshot_state_dict(model: Any) -> dict[str, Any]:
    """Captures a detached CPU snapshot of ``model.state_dict()``."""
    snap: dict[str, Any] = {}
    for key, val in model.state_dict().items():
        if hasattr(val, "detach"):
            snap[key] = val.detach().cpu().clone()
        else:
            snap[key] = val
    return snap


def _iter_train_batches(
    trainset: Any, max_passes: int, samples_per_epoch: int
) -> Iterable[tuple[Any, ...]]:
    """Yields up to ``samples_per_epoch`` batches across ``max_passes``."""
    yielded = 0
    for _ in range(max_passes):
        iterator = iter(trainset)
        pass_batches = 0
        while yielded < samples_per_epoch:
            try:
                batch = next(iterator)
            except StopIteration:
                break
            yield batch
            yielded += 1
            pass_batches += 1
        if yielded >= samples_per_epoch or pass_batches == 0:
            break


def _accumulate_tensor(acc: Any | None, tensor: Any) -> Any:
    """Sums detached scalar tensors without per-step host synchronization."""
    detached = tensor.detach() if hasattr(tensor, "detach") else tensor
    return detached if acc is None else acc + detached


def _prepare_train_batch(
    batch: tuple[Any, ...],
    target_device: Any,
    use_aux: bool,
    augment: bool,
    aug_tables: tuple[Any, Any] | None,
) -> tuple[Any, Any, Any, Any, Any | None]:
    """Moves one training batch to device and applies optional D4 symmetry."""
    raw_state, raw_policy, raw_win, raw_score = batch[:4]
    raw_own = batch[4] if len(batch) > 4 else None
    state = raw_state.to(target_device)
    policy_target = raw_policy.to(target_device)
    own_target = (
        raw_own.to(target_device) if use_aux and raw_own is not None else None
    )
    if augment:
        syms = torch.randint(
            0,
            _NUM_DIHEDRAL_SYMMETRIES,
            (state.shape[0],),
            device=target_device,
        )
        state, policy_target = apply_batch_dihedral(
            state, policy_target, sym_indices=syms, tables=aug_tables
        )
        if own_target is not None:
            perms = (
                aug_tables[0]
                if aug_tables is not None
                else _dihedral_tables(target_device)[0]
            )
            own_target = apply_batch_ownership_dihedral(own_target, syms, perms)
    return (
        state,
        policy_target,
        raw_win.to(target_device),
        raw_score.to(target_device),
        own_target,
    )


def _optimizer_step(
    loss: Any,
    model: Any,
    optimizer: Any,
    scaler: Any | None,
    max_grad_norm: float = DEFAULT_MAX_GRAD_NORM,
) -> None:
    """Runs backward, optional gradient clipping, and one optimizer step."""
    if scaler is not None:
        scaler.scale(loss).backward()
        if max_grad_norm > 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        if max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()


def _run_train_epoch(
    trainset: Any,
    model: Any,
    loss_fn: Any,
    optimizer: Any,
    target_device: Any,
    epoch: int,
    samples_per_epoch: int,
    augment: bool,
    aug_tables: tuple[Any, Any] | None,
    amp_dtype: Any | None,
    scaler: Any | None,
    max_grad_norm: float = DEFAULT_MAX_GRAD_NORM,
) -> float:
    """Runs one training epoch and returns mean training loss."""
    model.train()
    loss_sum: Any = None
    bad_loss = torch.zeros((), dtype=torch.bool, device=target_device)
    steps = 0
    max_passes = _NUM_DIHEDRAL_SYMMETRIES if augment else 1
    use_aux = hasattr(model, "forward_with_aux")
    batches = _iter_train_batches(trainset, max_passes, samples_per_epoch)
    for batch in _progress(batches):
        state, policy_target, win_target, score_target, own_target = (
            _prepare_train_batch(
                batch, target_device, use_aux, augment, aug_tables
            )
        )
        optimizer.zero_grad()
        with _autocast_context(amp_dtype):
            if own_target is not None:
                pred_policy, pred_win, pred_score, pred_own = (
                    model.forward_with_aux(state)
                )
                own_mask = (
                    own_target[:, 0, 0] != generate_data.OWNERSHIP_UNKNOWN
                )
                loss = loss_fn(
                    pred_policy,
                    policy_target,
                    pred_win,
                    win_target,
                    pred_score,
                    score_target,
                    y_ownership=pred_own,
                    ownership=own_target.to(torch.float32),
                    ownership_mask=own_mask,
                )
            else:
                pred_policy, pred_win, pred_score = model(state)
                loss = loss_fn(
                    pred_policy,
                    policy_target,
                    pred_win,
                    win_target,
                    pred_score,
                    score_target,
                )
        bad_loss = bad_loss | (~torch.isfinite(loss.detach()).all())
        loss_sum = _accumulate_tensor(loss_sum, loss)
        steps += 1
        _optimizer_step(
            loss, model, optimizer, scaler, max_grad_norm=max_grad_norm
        )
    if bool(bad_loss):
        raise ValueError(f"Non-finite training loss at epoch {epoch}.")
    if steps < samples_per_epoch:
        print(
            f"warning: train epoch {epoch} ran {steps}/"
            f"{samples_per_epoch} steps (dataset exhausted)"
        )
    total_loss = float(loss_sum.item()) if loss_sum is not None else 0.0
    return round(total_loss / max(steps, 1), 5)


def save_trace(
    model: Any,
    trace_file_name: str,
    log_iter: int,
    device: Any | None = None,
) -> tuple[str, str]:
    """Saves PyTorch state dict (``.pth``) and 3-tuple TorchScript (``.pt``).

    Args:
        model: Trained dual-head neural network.
        trace_file_name: Output filename prefix.
        log_iter: Epoch/iteration suffix.
        device: Compute device to restore ``model`` onto after CPU export.

    Returns:
        Tuple of ``(pth_path, pt_path)``.

    Raises:
        ImportError: If PyTorch is not installed.
    """
    if torch is None:
        raise ImportError("PyTorch is required to export checkpoints.")
    target_device = device if device is not None else _get_device()
    parent_dir = os.path.dirname(trace_file_name)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    pth_path = f"{trace_file_name}{log_iter}.pth"
    pt_path = f"{trace_file_name}{log_iter}.pt"
    tmp_pth = f"{pth_path}.tmp"
    tmp_pt = f"{pt_path}.tmp"

    was_training = model.training
    model.eval()
    try:
        model = model.to(torch.device("cpu"))
        torch.save(model.state_dict(), tmp_pth)
        scripted_model = torch.jit.script(model)
        scripted_model.save(tmp_pt)
        os.replace(tmp_pth, pth_path)
        os.replace(tmp_pt, pt_path)
    finally:
        for tmp_path in (tmp_pth, tmp_pt):
            with contextlib.suppress(FileNotFoundError):
                os.remove(tmp_path)
        model.to(target_device)
        if was_training:
            model.train()
    print(f"saved {pt_path} and {pth_path}")
    return pth_path, pt_path


def save_onnx(
    model: Any,
    onnx_path: str,
    device: Any | None = None,
    opset_version: int = DEFAULT_ONNX_OPSET,
) -> str:
    """Exports ``model`` to ONNX with a dynamic batch axis.

    Args:
        model: Dual-head neural network returning
            ``(policy_logits, win_value, score_mean)``.
        onnx_path: Destination ``.onnx`` file path.
        device: Compute device to restore ``model`` onto after CPU export.
        opset_version: Target ONNX opset version.

    Returns:
        The written ``onnx_path``.

    Raises:
        ImportError: If PyTorch or ``onnx`` is not installed.
        ValueError: If ``opset_version`` is less than 1.
    """
    if torch is None:
        raise ImportError("PyTorch is required to export ONNX models.")
    if importlib.util.find_spec("onnx") is None:
        raise ImportError("onnx is required to export ONNX models.")
    if opset_version < 1:
        raise ValueError(f"opset_version must be >= 1, got {opset_version}.")
    target_device = device if device is not None else _get_device()
    parent_dir = os.path.dirname(onnx_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    tmp_onnx = f"{onnx_path}.tmp"
    was_training = model.training
    model.eval()
    try:
        model = model.to(torch.device("cpu"))
        dummy_input = torch.zeros(
            (1, macros.INPUT_CHANNELS, macros.BOARD_SIZE, macros.BOARD_SIZE),
            dtype=torch.float32,
        )
        export_kwargs: dict[str, Any] = {
            "input_names": ["state"],
            "output_names": ["policy", "value", "score"],
            "dynamic_axes": {
                "state": {0: "batch"},
                "policy": {0: "batch"},
                "value": {0: "batch"},
                "score": {0: "batch"},
            },
            "opset_version": opset_version,
        }
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_kwargs["dynamo"] = False
        with torch.no_grad():
            torch.onnx.export(model, (dummy_input,), tmp_onnx, **export_kwargs)
        os.replace(tmp_onnx, onnx_path)
    finally:
        for tmp_path in (tmp_onnx, f"{tmp_onnx}.data"):
            with contextlib.suppress(FileNotFoundError):
                os.remove(tmp_path)
        model.to(target_device)
        if was_training:
            model.train()
    print(f"saved {onnx_path}")
    return onnx_path


def _log_scalar(logger: Any, tag: str, value: float, step: int) -> None:
    """Logs a scalar to TensorBoard if a logger is configured."""
    if logger is not None:
        logger.add_scalar(tag, value, step)


def _eval_val_batch(
    batch: tuple[Any, ...],
    model: Any,
    loss_fn: Any,
    target_device: Any,
    amp_dtype: Any | None,
    lambda_score: float,
) -> tuple[Any, Any, Any, Any]:
    """Evaluates one validation 4- or 5-tuple batch and returns losses.

    Ignores optional ownership targets so ``val_total`` keeps ``v1`` and
    ``v2`` runs directly comparable.
    """
    state, policy_target, win_target, score_target = batch[:4]
    state = state.to(target_device)
    policy_target = policy_target.to(target_device)
    win_target = win_target.to(target_device)
    score_target = score_target.to(target_device)
    with _autocast_context(amp_dtype):
        pred_policy, pred_win, pred_score = model(state)
        policy_loss = loss_fn.cross_entropy_loss(pred_policy, policy_target)
        win_loss = loss_fn.mse_loss(
            pred_win.reshape(-1), win_target.reshape(-1)
        )
        score_loss = loss_fn.score_loss(
            pred_score.reshape(-1), score_target.reshape(-1)
        )
        loss = policy_loss + win_loss + score_loss * lambda_score
    return loss, policy_loss, win_loss, score_loss


def val(
    valset: Any,
    model: Any,
    loss_fn: Any,
    save_name: str,
    logger: Any,
    log_iter: int = 0,
    samples_per_epoch: int = DEFAULT_SAMPLES_PER_EPOCH,
    device: Any | None = None,
    save_checkpoint: bool = True,
    amp_dtype: Any | None = None,
) -> float:
    """Evaluates validation dual-head loss and optionally exports a checkpoint.

    Accepts 4- or 5-tuple batches and omits ownership loss from ``val_total``
    so ``v1`` and ``v2`` runs stay directly comparable.

    Args:
        valset: Validation DataLoader yielding 4- or 5-tuples.
        model: Dual-head neural network returning
            ``(policy_logits, win_value, score_mean)``.
        loss_fn: ``AlphaLoss`` module.
        save_name: Filename prefix for saved checkpoints.
        logger: Optional TensorBoard SummaryWriter instance.
        log_iter: Epoch index used for scalar logging and checkpoint names.
        samples_per_epoch: Maximum mini-batches to evaluate per epoch.
        device: Target PyTorch compute device.
        save_checkpoint: Whether to export ``.pth`` and ``.pt`` immediately.
        amp_dtype: Optional CUDA autocast dtype.

    Returns:
        Mean validation loss across evaluated mini-batches.
    """
    if torch is None:
        raise ImportError("PyTorch is required for validation.")
    target_device = device if device is not None else _get_device()
    loss_sum: Any = None
    policy_sum: Any = None
    win_sum: Any = None
    score_sum: Any = None
    iterations = 0
    lambda_score = float(getattr(loss_fn, "lambda_score", DEFAULT_LAMBDA_SCORE))
    model.eval()
    with torch.no_grad():
        iterator = iter(valset)
        for _ in _progress(range(samples_per_epoch)):
            try:
                batch = next(iterator)
            except StopIteration:
                break
            loss, policy_loss, win_loss, score_loss = _eval_val_batch(
                batch, model, loss_fn, target_device, amp_dtype, lambda_score
            )
            loss_sum = _accumulate_tensor(loss_sum, loss)
            policy_sum = _accumulate_tensor(policy_sum, policy_loss)
            win_sum = _accumulate_tensor(win_sum, win_loss)
            score_sum = _accumulate_tensor(score_sum, score_loss)
            iterations += 1
    denom = max(iterations, 1)
    total_loss = float(loss_sum.item()) if loss_sum is not None else 0.0
    total_policy = float(policy_sum.item()) if policy_sum is not None else 0.0
    total_win = float(win_sum.item()) if win_sum is not None else 0.0
    total_score = float(score_sum.item()) if score_sum is not None else 0.0
    avg_loss = round(total_loss / denom, 5)
    print(
        f"val epoch {log_iter}: total={avg_loss} "
        f"policy={round(total_policy / denom, 5)} "
        f"win={round(total_win / denom, 5)} "
        f"score={round(total_score / denom, 5)}"
    )
    if not math.isfinite(avg_loss):
        raise ValueError(
            f"Non-finite validation loss at epoch {log_iter}: {avg_loss}."
        )
    _log_scalar(logger, "Val/TotalLoss", avg_loss, log_iter)
    _log_scalar(logger, "Val/PolicyLoss", total_policy / denom, log_iter)
    _log_scalar(logger, "Val/WinLoss", total_win / denom, log_iter)
    _log_scalar(logger, "Val/ScoreLoss", total_score / denom, log_iter)
    if save_checkpoint:
        save_trace(model, save_name, log_iter, device=target_device)
    return avg_loss


def train(
    trainset: Any,
    valset: Any,
    model: Any,
    loss_fn: Any,
    optimizer: Any,
    save_name: str,
    logger: Any,
    epochs: int = DEFAULT_EPOCHS,
    samples_per_epoch: int = DEFAULT_SAMPLES_PER_EPOCH,
    device: Any | None = None,
    augment: bool = False,
    amp: bool = False,
    export_onnx: bool = False,
    max_grad_norm: float = DEFAULT_MAX_GRAD_NORM,
) -> None:
    """Runs the main dual-head training and validation epoch loop.

    Exports ``.pth`` and ``.pt`` one time for the lowest-loss validation
    epoch, and writes ``.onnx`` when ``export_onnx`` is True.

    Args:
        trainset: Training iterable yielding 4- or 5-tuples.
        valset: Validation iterable yielding 4- or 5-tuples (``val()`` omits
            ownership from ``val_total``).
        model: Dual-head neural network module to optimize.
        loss_fn: Combined policy/win/score loss module.
        optimizer: Optimizer updating model parameters.
        save_name: Filename prefix for saved checkpoints.
        logger: Optional TensorBoard SummaryWriter instance.
        epochs: Number of epochs to run.
        samples_per_epoch: Maximum mini-batches per epoch.
        device: Target PyTorch compute device.
        augment: Whether to apply random D4 dihedral transforms per batch.
        amp: Whether to enable CUDA mixed precision.
        export_onnx: Whether to also export the best checkpoint to ONNX.
        max_grad_norm: Max global gradient L2 norm (``0.0`` disables clipping).

    Raises:
        ImportError: If PyTorch is missing.
        ValueError: If ``max_grad_norm`` is negative or non-finite.
    """
    _validate_max_grad_norm(max_grad_norm)
    if torch is None:
        raise ImportError("PyTorch is required for training.")
    target_device = device if device is not None else _get_device()
    aug_tables = _dihedral_tables(target_device) if augment else None
    amp_dtype, scaler = _amp_settings(target_device, amp)
    best_val_loss = math.inf
    best_epoch = -1
    best_state_dict: dict[str, Any] | None = None
    for epoch in range(epochs):
        avg_loss = _run_train_epoch(
            trainset=trainset,
            model=model,
            loss_fn=loss_fn,
            optimizer=optimizer,
            target_device=target_device,
            epoch=epoch,
            samples_per_epoch=samples_per_epoch,
            augment=augment,
            aug_tables=aug_tables,
            amp_dtype=amp_dtype,
            scaler=scaler,
            max_grad_norm=max_grad_norm,
        )
        print(f"train epoch {epoch}: total={avg_loss}")
        _log_scalar(logger, "Train/TotalLoss", avg_loss, epoch)
        val_loss = val(
            valset,
            model,
            loss_fn,
            save_name,
            logger,
            log_iter=epoch,
            samples_per_epoch=samples_per_epoch,
            device=target_device,
            save_checkpoint=False,
            amp_dtype=amp_dtype,
        )
        if best_epoch < 0 or val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = _snapshot_state_dict(model)
    if best_state_dict is not None:
        if best_epoch != epochs - 1:
            model.load_state_dict(best_state_dict)
        save_trace(model, save_name, best_epoch, device=target_device)
        if export_onnx:
            save_onnx(
                model,
                f"{save_name}{best_epoch}.onnx",
                device=target_device,
            )


def build_optimizer(
    model: Any,
    lr: float,
    weight_decay: float,
    momentum: float = 0.9,
) -> Any:
    """Builds an SGD optimizer that skips weight decay on 1D parameters.

    Applies ``weight_decay`` to trainable weights with ``ndim >= 2`` and sets
    ``weight_decay=0.0`` on biases and BatchNorm affine parameters
    (``ndim < 2``).

    Args:
        model: PyTorch module whose trainable parameters are optimized.
        lr: Optimizer learning rate.
        weight_decay: L2 penalty applied to weights with ``ndim >= 2``.
        momentum: SGD momentum factor.

    Returns:
        Configured ``torch.optim.SGD`` instance.

    Raises:
        ImportError: If PyTorch is not installed.
        ValueError: If ``weight_decay`` is negative.
    """
    if torch is None:
        raise ImportError("PyTorch is required to build an optimizer.")
    if weight_decay < 0.0:
        raise ValueError(f"weight_decay must be >= 0.0, got {weight_decay}.")
    decay_params: list[Any] = []
    no_decay_params: list[Any] = []
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)
    param_groups: list[dict[str, Any]] = []
    if decay_params:
        param_groups.append(
            {"params": decay_params, "weight_decay": weight_decay}
        )
    if no_decay_params:
        param_groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return torch.optim.SGD(param_groups, lr=lr, momentum=momentum)


def _validate_lambda_ownership(lambda_ownership: float) -> float:
    """Checks that ``lambda_ownership`` is finite and non-negative."""
    if not math.isfinite(lambda_ownership) or lambda_ownership < 0.0:
        raise ValueError(
            "lambda_ownership must be finite and >= 0.0, "
            f"got {lambda_ownership}."
        )
    return lambda_ownership


def _validate_max_grad_norm(max_grad_norm: float) -> float:
    """Checks that ``max_grad_norm`` is finite and non-negative."""
    if not math.isfinite(max_grad_norm) or max_grad_norm < 0.0:
        raise ValueError(
            f"max_grad_norm must be finite and >= 0.0, got {max_grad_norm}."
        )
    return max_grad_norm


def start_train(config: TrainConfig) -> None:
    """Loads datasets, initializes ``net.Net``, and runs training.

    Args:
        config: Training configuration specifying paths and hyperparameters.

    Raises:
        ImportError: If PyTorch is missing, or ``onnx`` is missing with
            ``config.export_onnx``.
        FileNotFoundError: If ``config.checkpoint`` is specified but missing.
        ValueError: If training or requested validation examples are empty, or
            if ``config.lambda_ownership`` or ``config.max_grad_norm`` is
            negative or non-finite.
    """
    _validate_lambda_ownership(config.lambda_ownership)
    _validate_max_grad_norm(config.max_grad_norm)
    if torch is None or net is None:
        raise ImportError("PyTorch is required to run training.")
    if config.export_onnx and importlib.util.find_spec("onnx") is None:
        raise ImportError("onnx is required when --export-onnx is enabled.")
    if config.seed is not None:
        torch.manual_seed(config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)
    device = _get_device()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    train_examples, val_examples = load_numpy_shards(
        dataset_dir=config.data_dir,
        train_split=config.train_split,
        sample_include_prob=config.sample_include_prob,
        seed=config.seed,
        legacy_before_gen=config.legacy_before_gen,
    )
    if not train_examples:
        raise ValueError(
            f"No training examples loaded from {config.data_dir!r} "
            f"(train_split={config.train_split})."
        )
    if config.train_split < 1.0 and not val_examples:
        raise ValueError(
            f"No validation examples loaded from {config.data_dir!r} "
            f"(train_split={config.train_split})."
        )
    trainset = TensorBatchLoader(
        train_examples,
        batch_size=config.batch_size,
        shuffle=True,
        device=device,
    )
    del train_examples
    valset = TensorBatchLoader(
        val_examples,
        batch_size=config.batch_size,
        shuffle=False,
        device=device,
    )
    del val_examples
    model = net.build_net(
        config.arch, macros.BOARD_SIZE, config.channels, config.num_blocks
    )
    if config.checkpoint is not None:
        if not os.path.exists(config.checkpoint):
            raise FileNotFoundError(
                f"Checkpoint not found: {config.checkpoint}"
            )
        state_dict = torch.load(
            config.checkpoint, map_location=device, weights_only=True
        )
        model.load_state_dict(state_dict)
    model = model.to(device)
    loss_fn = net.AlphaLoss(
        lambda_score=config.lambda_score,
        lambda_ownership=config.lambda_ownership,
    )
    optimizer = build_optimizer(
        model,
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    logger = (
        tensorboard.SummaryWriter(config.log_dir)
        if tensorboard is not None and config.log_dir is not None
        else None
    )
    try:
        train(
            trainset=trainset,
            valset=valset,
            model=model,
            loss_fn=loss_fn,
            optimizer=optimizer,
            save_name=config.save_name,
            logger=logger,
            epochs=config.epochs,
            samples_per_epoch=config.samples_per_epoch,
            device=device,
            augment=config.augment,
            amp=config.amp,
            export_onnx=config.export_onnx,
            max_grad_norm=config.max_grad_norm,
        )
    finally:
        if logger is not None:
            logger.close()


def build_arg_parser() -> argparse.ArgumentParser:
    """Builds the CLI argument parser for ``train_net.py``."""
    parser = argparse.ArgumentParser(
        description="Train dual-head Environmental Go ResNet and export .pt."
    )
    parser.add_argument(
        "--data-dir", required=True, help="Directory of NumPy training shards."
    )
    parser.add_argument(
        "--save-name",
        required=True,
        help="Output filename prefix for .pth/.pt checkpoints.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional existing .pth state dict to resume from.",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--train-split", type=float, default=DEFAULT_TRAIN_TEST_SPLIT
    )
    parser.add_argument(
        "--sample-include-prob",
        type=float,
        default=DEFAULT_SAMPLE_INCLUDE_PROB,
    )
    parser.add_argument(
        "--samples-per-epoch", type=int, default=DEFAULT_SAMPLES_PER_EPOCH
    )
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument(
        "--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY
    )
    parser.add_argument(
        "--lambda-score", type=float, default=DEFAULT_LAMBDA_SCORE
    )
    parser.add_argument(
        "--lambda-ownership",
        type=float,
        default=DEFAULT_LAMBDA_OWNERSHIP,
        help="Weight on auxiliary ownership MSE loss when targets exist.",
    )
    parser.add_argument(
        "--arch",
        choices=VALID_ARCHES,
        default=DEFAULT_ARCH,
        help="Model architecture version (v1 or v2).",
    )
    parser.add_argument("--channels", type=int, default=DEFAULT_CHANNELS)
    parser.add_argument("--num-blocks", type=int, default=DEFAULT_NUM_BLOCKS)
    parser.add_argument("--log-dir", default="runs/envgo")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Apply random D4 dihedral symmetry transforms during training.",
    )
    parser.add_argument(
        "--legacy-before-gen",
        type=int,
        default=0,
        help="Deduplicate 8x gen_NNNN.npy shards before this generation.",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable CUDA mixed precision (FP16 + GradScaler or BF16).",
    )
    parser.add_argument(
        "--export-onnx",
        action="store_true",
        help="Export the best checkpoint to ONNX alongside .pt and .pth.",
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=DEFAULT_MAX_GRAD_NORM,
        help="Max global gradient L2 norm (0 disables clipping).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Parses CLI flags and launches dual-head training."""
    args = build_arg_parser().parse_args(argv)
    try:
        _validate_lambda_ownership(args.lambda_ownership)
        _validate_max_grad_norm(args.max_grad_norm)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    config = TrainConfig(
        data_dir=args.data_dir,
        save_name=args.save_name,
        checkpoint=args.checkpoint,
        epochs=args.epochs,
        batch_size=args.batch_size,
        train_split=args.train_split,
        sample_include_prob=args.sample_include_prob,
        samples_per_epoch=args.samples_per_epoch,
        lr=args.lr,
        weight_decay=args.weight_decay,
        lambda_score=args.lambda_score,
        lambda_ownership=args.lambda_ownership,
        arch=args.arch,
        channels=args.channels,
        num_blocks=args.num_blocks,
        log_dir=args.log_dir,
        seed=args.seed,
        augment=args.augment,
        legacy_before_gen=args.legacy_before_gen,
        amp=args.amp,
        export_onnx=args.export_onnx,
        max_grad_norm=args.max_grad_norm,
    )
    start_train(config)


if __name__ == "__main__":
    main()
