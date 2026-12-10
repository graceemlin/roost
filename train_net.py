"""PyTorch training loop and TorchScript exporter for Roost."""

import os
import random
from typing import Any

import fire
import numpy as np
import torch
from torch.utils import data as torch_data
from torch.utils import tensorboard
import tqdm

import net

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCH: int = 75
BATCH_SIZE: int = 256
TRAIN_TEST_SPLIT: float = 0.85
SAMPLE_INCLUDE_PROB: float = 1.0
SAMPLES_PER_EPOCH: int = 500


class GameDataset(torch_data.Dataset[tuple[Any, Any, Any]]):
    """In-memory PyTorch Dataset of ``(state, policy, winner)`` examples."""

    def __init__(self, examples: list[tuple[Any, Any, Any]]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[Any, Any, Any]:
        return self.examples[idx]


def make_datasets(
    dataset_dir: str,
) -> tuple[torch_data.DataLoader[Any], torch_data.DataLoader[Any]]:
    """Loads NumPy training shards from ``dataset_dir`` into DataLoaders.

    Args:
        dataset_dir: Directory containing saved NumPy game records.

    Returns:
        Tuple of ``(train_loader, val_loader)``.
    """
    train_examples: list[tuple[Any, Any, Any]] = []
    val_examples: list[tuple[Any, Any, Any]] = []
    for root, _, files in os.walk(dataset_dir, topdown=False):
        for name in tqdm.tqdm(files):
            with open(os.path.join(root, name), "rb") as fin:
                while True:
                    try:
                        states = torch.from_numpy(np.load(fin))
                        actions = torch.from_numpy(np.load(fin)).type(
                            torch.float32
                        )
                        winner = torch.from_numpy(np.load(fin)).type(
                            torch.float32
                        )
                    except (ValueError, EOFError):
                        break
                    if states.dim() == 0:
                        continue
                    if len(states) != len(actions):
                        raise ValueError("Mismatched state/action lengths.")
                    target = (
                        train_examples
                        if random.random() < TRAIN_TEST_SPLIT
                        else val_examples
                    )
                    for state, action in zip(states, actions, strict=True):
                        if random.random() < SAMPLE_INCLUDE_PROB:
                            target.append((state, action, winner))

    trainset: torch_data.DataLoader[Any] = torch_data.DataLoader(
        GameDataset(train_examples),
        shuffle=True,
        batch_size=BATCH_SIZE,
    )
    valset: torch_data.DataLoader[Any] = torch_data.DataLoader(
        GameDataset(val_examples),
        shuffle=True,
        batch_size=BATCH_SIZE,
    )
    return trainset, valset


def save_trace(
    model: torch.nn.Module,
    trace_file_name: str,
    log_iter: int,
) -> None:
    """Saves PyTorch state dict (.pth) and TorchScript model (.pt).

    Args:
        model: Trained neural network.
        trace_file_name: Output filename prefix.
        log_iter: Epoch/iteration suffix.
    """
    model = model.to(torch.device("cpu"))
    torch.save(model.state_dict(), f"{trace_file_name}{log_iter}.pth")
    scripted_model = torch.jit.script(model)
    scripted_model.save(f"{trace_file_name}{log_iter}.pt")
    print(f"saved {trace_file_name}{log_iter}.pt/.pth")
    model.to(DEVICE)


def val(
    valset: torch_data.DataLoader[Any],
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    save_name: str,
    logger: Any,
    log_iter: int = 0,
) -> None:
    """Evaluates validation loss and exports a model checkpoint.

    Args:
        valset: Validation DataLoader.
        model: Neural network module under evaluation.
        loss_fn: Loss module comparing predicted and target policy/value.
        save_name: Filename prefix for saved checkpoints.
        logger: TensorBoard SummaryWriter instance.
        log_iter: Epoch index used for scalar logging and checkpoint names.
    """
    total_loss = 0.0
    iterations = 0
    model.eval()
    with torch.no_grad():
        iterator = iter(valset)
        for _ in tqdm.tqdm(range(SAMPLES_PER_EPOCH)):
            try:
                state, action, result = next(iterator)
            except StopIteration:
                break
            state = state.to(DEVICE)
            action = action.to(DEVICE)
            result = result.to(DEVICE)
            pred_policy, pred_value = model(state)
            loss = loss_fn(pred_policy, action, pred_value, result)
            total_loss += float(loss.item())
            iterations += 1
    avg_loss = round(total_loss / max(iterations, 1), 5)
    print(" val loss: ", avg_loss)
    logger.add_scalar("Val loss", avg_loss, log_iter)
    save_trace(model, save_name, log_iter)


def train(
    trainset: torch_data.DataLoader[Any],
    valset: torch_data.DataLoader[Any],
    model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    save_name: str,
    logger: Any,
) -> None:
    """Runs the main training and validation epoch loop.

    Args:
        trainset: Training DataLoader.
        valset: Validation DataLoader.
        model: Neural network module to optimize.
        loss_fn: Combined policy/value loss module.
        optimizer: Optimizer updating model parameters.
        save_name: Filename prefix for saved checkpoints.
        logger: TensorBoard SummaryWriter instance.
    """
    for epoch in range(EPOCH):
        val(valset, model, loss_fn, save_name, logger, epoch)
        model.train()
        total_loss = 0.0
        steps = 0
        iterator = iter(trainset)
        for _ in tqdm.tqdm(range(SAMPLES_PER_EPOCH)):
            try:
                state, action, result = next(iterator)
            except StopIteration:
                break
            state = state.to(DEVICE)
            action = action.to(DEVICE)
            result = result.to(DEVICE)
            pred_policy, pred_value = model(state)
            loss = loss_fn(pred_policy, action, pred_value, result)
            total_loss += float(loss.item())
            steps += 1
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        avg_loss = round(total_loss / max(steps, 1), 5)
        print(" train loss: ", avg_loss)
        logger.add_scalar("Train loss", avg_loss, epoch)


def start_train(
    data_dir: str,
    save_name: str,
    checkpoint: str | None = None,
) -> None:
    """Entry point to load datasets, initialize Net, and run training.

    Args:
        data_dir: Directory containing training shards.
        save_name: Output checkpoint prefix.
        checkpoint: Optional path to an existing ``.pth`` checkpoint.
    """
    trainset, valset = make_datasets(data_dir)
    model = net.Net(9, 64, 5)
    if checkpoint is not None and os.path.exists(checkpoint):
        model.load_state_dict(torch.load(checkpoint))
    model = model.to(DEVICE)
    loss_fn = net.AlphaLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), momentum=0.9, lr=0.0001, weight_decay=1e-4
    )
    logger = tensorboard.SummaryWriter("runs/testrun")
    train(trainset, valset, model, loss_fn, optimizer, save_name, logger)


def main() -> None:
    """Dispatches CLI training commands via Python Fire."""
    fire.Fire({"start_train": start_train})


if __name__ == "__main__":
    main()
