"""Dual-head PyTorch training loop and TorchScript exporter for Roost."""

import argparse
from collections.abc import Iterable
import dataclasses
import os
import random
from typing import Any

import numpy as np

import macros

try:
    import torch
    from torch.utils import data as torch_data

    try:
        from torch.utils import tensorboard
    except ImportError:
        tensorboard = None  # type: ignore[assignment]

    import net
except ImportError:
    torch = None  # type: ignore[assignment]
    torch_data = None  # type: ignore[assignment]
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
DEFAULT_CHANNELS: int = 64
DEFAULT_NUM_BLOCKS: int = 5

ExampleTuple = tuple[Any, Any, float, float]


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
    channels: int = DEFAULT_CHANNELS
    num_blocks: int = DEFAULT_NUM_BLOCKS
    log_dir: str | None = "runs/envgo"
    seed: int | None = None


def _progress(items: Iterable[Any]) -> Iterable[Any]:
    """Wraps ``items`` in tqdm when available."""
    if tqdm is None:
        return items
    return tqdm.tqdm(items)


def _get_device() -> Any:
    """Returns the active PyTorch compute device."""
    if torch is None:
        raise ImportError("PyTorch is required for training.")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_numpy_shards(
    dataset_dir: str,
    train_split: float = DEFAULT_TRAIN_TEST_SPLIT,
    sample_include_prob: float = DEFAULT_SAMPLE_INCLUDE_PROB,
    seed: int | None = None,
) -> tuple[list[ExampleTuple], list[ExampleTuple]]:
    """Loads 4-tuple ``(state, policy, win, score)`` NumPy shards into lists.

    Args:
        dataset_dir: Directory containing NumPy shard files written by
            ``generate_data.py``.
        train_split: Probability of assigning a game block to the train split.
        sample_include_prob: Subsampling probability per state.
        seed: Optional RNG seed for deterministic splitting.

    Returns:
        Tuple of ``(train_examples, val_examples)`` where each item is
        ``(state[9,9,9], policy[83], win_target, remaining_score_target)``.

    Raises:
        ValueError: If shard tensor shapes are invalid or mismatched.
    """
    rng = random.Random(seed)
    train_examples: list[ExampleTuple] = []
    val_examples: list[ExampleTuple] = []
    expected_spatial = (
        macros.INPUT_CHANNELS,
        macros.BOARD_SIZE,
        macros.BOARD_SIZE,
    )

    shard_paths: list[str] = []
    for root, _, files in os.walk(dataset_dir, topdown=False):
        for name in sorted(files):
            shard_paths.append(os.path.join(root, name))
    shard_paths.sort()

    for path in _progress(shard_paths):
        with open(path, "rb") as fin:
            while fin.peek(1):
                try:
                    states = np.asarray(
                        np.load(fin, allow_pickle=False), dtype=np.float32
                    )
                    policies = np.asarray(
                        np.load(fin, allow_pickle=False), dtype=np.float32
                    )
                    wins = np.asarray(
                        np.load(fin, allow_pickle=False), dtype=np.float32
                    )
                    scores = np.asarray(
                        np.load(fin, allow_pickle=False), dtype=np.float32
                    )
                except EOFError as exc:
                    raise ValueError(
                        f"Truncated 4-tuple shard record in {path}."
                    ) from exc

                if states.ndim != 4 or states.shape[1:] != expected_spatial:
                    raise ValueError(
                        f"Invalid states shape {states.shape} in {path}; "
                        f"expected (N, {expected_spatial[0]}, "
                        f"{expected_spatial[1]}, {expected_spatial[2]})."
                    )
                num_items = states.shape[0]
                if policies.shape != (num_items, macros.NUM_ACTIONS):
                    raise ValueError(
                        f"Invalid policies shape {policies.shape} in {path}."
                    )
                if wins.shape != (num_items,) or scores.shape != (num_items,):
                    raise ValueError(
                        f"Invalid target shapes wins={wins.shape}, "
                        f"scores={scores.shape} in {path}."
                    )
                target = (
                    train_examples
                    if rng.random() < train_split
                    else val_examples
                )
                for idx in range(num_items):
                    if rng.random() < sample_include_prob:
                        target.append(
                            (
                                states[idx],
                                policies[idx],
                                float(wins[idx]),
                                float(scores[idx]),
                            )
                        )
    return train_examples, val_examples


class GameDataset:
    """In-memory Dataset of ``(state, policy, win, remaining_score)`` tuples."""

    def __init__(self, examples: list[ExampleTuple]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[Any, Any, Any, Any]:
        if torch is None:
            raise ImportError("PyTorch is required to index GameDataset.")
        state, policy, win_val, score_val = self.examples[idx]
        return (
            torch.from_numpy(np.ascontiguousarray(state, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(policy, dtype=np.float32)),
            torch.tensor(win_val, dtype=torch.float32),
            torch.tensor(score_val, dtype=torch.float32),
        )


def make_datasets(
    dataset_dir: str,
    batch_size: int = DEFAULT_BATCH_SIZE,
    train_split: float = DEFAULT_TRAIN_TEST_SPLIT,
    sample_include_prob: float = DEFAULT_SAMPLE_INCLUDE_PROB,
    seed: int | None = None,
) -> tuple[Any, Any]:
    """Loads 4-tuple training shards from ``dataset_dir`` into DataLoaders.

    Args:
        dataset_dir: Directory containing saved NumPy game shards.
        batch_size: Mini-batch size.
        train_split: Fraction of game records assigned to training.
        sample_include_prob: Subsampling probability per state.
        seed: Optional RNG seed for deterministic train/val split.

    Returns:
        Tuple of ``(train_loader, val_loader)``.

    Raises:
        ImportError: If PyTorch is not installed.
        ValueError: If no training examples were loaded.
    """
    if torch_data is None:
        raise ImportError("PyTorch is required to build DataLoaders.")
    train_examples, val_examples = load_numpy_shards(
        dataset_dir=dataset_dir,
        train_split=train_split,
        sample_include_prob=sample_include_prob,
        seed=seed,
    )
    if not train_examples:
        raise ValueError(
            f"No training examples loaded from {dataset_dir!r} "
            f"(train_split={train_split})."
        )
    trainset = torch_data.DataLoader(
        GameDataset(train_examples),
        shuffle=True,
        batch_size=batch_size,
    )
    valset = torch_data.DataLoader(
        GameDataset(val_examples),
        shuffle=False,
        batch_size=batch_size,
    )
    return trainset, valset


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

    was_training = model.training
    model.eval()
    model = model.to(torch.device("cpu"))
    torch.save(model.state_dict(), pth_path)
    scripted_model = torch.jit.script(model)
    scripted_model.save(pt_path)
    print(f"saved {pt_path} and {pth_path}")
    model.to(target_device)
    if was_training:
        model.train()
    return pth_path, pt_path


def _log_scalar(logger: Any, tag: str, value: float, step: int) -> None:
    """Logs a scalar to TensorBoard if a logger is configured."""
    if logger is not None:
        logger.add_scalar(tag, value, step)


def val(
    valset: Any,
    model: Any,
    loss_fn: Any,
    save_name: str,
    logger: Any,
    log_iter: int = 0,
    samples_per_epoch: int = DEFAULT_SAMPLES_PER_EPOCH,
    device: Any | None = None,
) -> float:
    """Evaluates validation dual-head loss and exports a model checkpoint.

    Args:
        valset: Validation DataLoader yielding 4-tuples.
        model: Dual-head neural network returning
            ``(policy_logits, win_value, score_mean)``.
        loss_fn: ``AlphaLoss`` module.
        save_name: Filename prefix for saved checkpoints.
        logger: Optional TensorBoard SummaryWriter instance.
        log_iter: Epoch index used for scalar logging and checkpoint names.
        samples_per_epoch: Maximum mini-batches to evaluate per epoch.
        device: Target PyTorch compute device.

    Returns:
        Mean validation loss across evaluated mini-batches.
    """
    if torch is None:
        raise ImportError("PyTorch is required for validation.")
    target_device = device if device is not None else _get_device()
    total_loss = 0.0
    total_policy = 0.0
    total_win = 0.0
    total_score = 0.0
    iterations = 0
    model.eval()
    with torch.no_grad():
        iterator = iter(valset)
        for _ in _progress(range(samples_per_epoch)):
            try:
                state, policy_target, win_target, score_target = next(iterator)
            except StopIteration:
                break
            state = state.to(target_device)
            policy_target = policy_target.to(target_device)
            win_target = win_target.to(target_device)
            score_target = score_target.to(target_device)
            pred_policy, pred_win, pred_score = model(state)
            loss = loss_fn(
                pred_policy,
                policy_target,
                pred_win,
                win_target,
                pred_score,
                score_target,
            )
            total_loss += float(loss.item())
            total_policy += float(
                loss_fn.cross_entropy_loss(pred_policy, policy_target).item()
            )
            total_win += float(
                loss_fn.mse_loss(
                    pred_win.reshape(-1), win_target.reshape(-1)
                ).item()
            )
            total_score += float(
                loss_fn.score_loss(
                    pred_score.reshape(-1), score_target.reshape(-1)
                ).item()
            )
            iterations += 1
    denom = max(iterations, 1)
    avg_loss = round(total_loss / denom, 5)
    print(
        f"val epoch {log_iter}: total={avg_loss} "
        f"policy={round(total_policy / denom, 5)} "
        f"win={round(total_win / denom, 5)} "
        f"score={round(total_score / denom, 5)}"
    )
    _log_scalar(logger, "Val/TotalLoss", avg_loss, log_iter)
    _log_scalar(logger, "Val/PolicyLoss", total_policy / denom, log_iter)
    _log_scalar(logger, "Val/WinLoss", total_win / denom, log_iter)
    _log_scalar(logger, "Val/ScoreLoss", total_score / denom, log_iter)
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
) -> None:
    """Runs the main dual-head training and validation epoch loop.

    Args:
        trainset: Training DataLoader yielding 4-tuples.
        valset: Validation DataLoader yielding 4-tuples.
        model: Dual-head neural network module to optimize.
        loss_fn: Combined policy/win/score loss module.
        optimizer: Optimizer updating model parameters.
        save_name: Filename prefix for saved checkpoints.
        logger: Optional TensorBoard SummaryWriter instance.
        epochs: Number of epochs to run.
        samples_per_epoch: Maximum mini-batches per epoch.
        device: Target PyTorch compute device.
    """
    if torch is None:
        raise ImportError("PyTorch is required for training.")
    target_device = device if device is not None else _get_device()
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        steps = 0
        iterator = iter(trainset)
        for _ in _progress(range(samples_per_epoch)):
            try:
                state, policy_target, win_target, score_target = next(iterator)
            except StopIteration:
                break
            state = state.to(target_device)
            policy_target = policy_target.to(target_device)
            win_target = win_target.to(target_device)
            score_target = score_target.to(target_device)
            pred_policy, pred_win, pred_score = model(state)
            loss = loss_fn(
                pred_policy,
                policy_target,
                pred_win,
                win_target,
                pred_score,
                score_target,
            )
            total_loss += float(loss.item())
            steps += 1
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        avg_loss = round(total_loss / max(steps, 1), 5)
        print(f"train epoch {epoch}: total={avg_loss}")
        _log_scalar(logger, "Train/TotalLoss", avg_loss, epoch)
        val(
            valset,
            model,
            loss_fn,
            save_name,
            logger,
            log_iter=epoch,
            samples_per_epoch=samples_per_epoch,
            device=target_device,
        )


def start_train(config: TrainConfig) -> None:
    """Loads datasets, initializes ``net.Net``, and runs training.

    Args:
        config: Training configuration specifying paths and hyperparameters.

    Raises:
        ImportError: If PyTorch is not installed.
        FileNotFoundError: If ``config.checkpoint`` is specified but missing.
    """
    if torch is None or net is None:
        raise ImportError("PyTorch is required to run training.")
    device = _get_device()
    trainset, valset = make_datasets(
        dataset_dir=config.data_dir,
        batch_size=config.batch_size,
        train_split=config.train_split,
        sample_include_prob=config.sample_include_prob,
        seed=config.seed,
    )
    model = net.Net(macros.BOARD_SIZE, config.channels, config.num_blocks)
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
    loss_fn = net.AlphaLoss(lambda_score=config.lambda_score)
    optimizer = torch.optim.SGD(
        model.parameters(),
        momentum=0.9,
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
    parser.add_argument("--channels", type=int, default=DEFAULT_CHANNELS)
    parser.add_argument("--num-blocks", type=int, default=DEFAULT_NUM_BLOCKS)
    parser.add_argument("--log-dir", default="runs/envgo")
    parser.add_argument("--seed", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Parses CLI flags and launches dual-head training."""
    args = build_arg_parser().parse_args(argv)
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
        channels=args.channels,
        num_blocks=args.num_blocks,
        log_dir=args.log_dir,
        seed=args.seed,
    )
    start_train(config)


if __name__ == "__main__":
    main()
