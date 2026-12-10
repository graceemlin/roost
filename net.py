"""PyTorch ResNet policy/value network and AlphaZero loss for Roost."""

import torch
from torch import nn
from torch.nn import functional as nn_functional


class ConvBlock(nn.Module):
    """Initial 3x3 convolutional input stem (5 spatial input channels)."""

    def __init__(self, num_filters: int, board_size: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(5, num_filters, 3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.board_size = board_size

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Applies conv + batch norm + ReLU to input board planes."""
        out = state.view(-1, 5, self.board_size, self.board_size)
        return nn_functional.relu(self.bn1(self.conv1(out)))


class ResBlock(nn.Module):
    """Standard two-layer residual block with BatchNorm and ReLU."""

    def __init__(self, num_filters: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            num_filters,
            num_filters,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.conv2 = nn.Conv2d(
            num_filters,
            num_filters,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(num_filters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Runs residual forward pass."""
        residual = x
        out = nn_functional.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + residual
        return nn_functional.relu(out)


class OutBlock(nn.Module):
    """Policy and win/loss value output heads."""

    def __init__(self, board_size: int, num_filters: int) -> None:
        super().__init__()
        self.board_size = board_size
        self.v_conv1 = nn.Conv2d(num_filters, 1, kernel_size=1)
        self.v_bn1 = nn.BatchNorm2d(1)
        self.v_fc1 = nn.Linear(board_size * board_size, num_filters)
        self.v_fc2 = nn.Linear(num_filters, 1)

        self.p_conv1 = nn.Conv2d(num_filters, 2, kernel_size=1)
        self.p_bn1 = nn.BatchNorm2d(2)
        self.p_fc1 = nn.Linear(
            board_size * board_size * 2, board_size * board_size + 1
        )

    def forward(
        self,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Computes policy logits and scalar tanh value prediction."""
        v = nn_functional.relu(self.v_bn1(self.v_conv1(state)))
        v = v.view(-1, self.board_size * self.board_size)
        v = nn_functional.relu(self.v_fc1(v))
        v = torch.tanh(self.v_fc2(v))

        p = nn_functional.relu(self.p_bn1(self.p_conv1(state)))
        p = p.view(-1, self.board_size * self.board_size * 2)
        p = self.p_fc1(p)
        return p, v


class Net(nn.Module):
    """Full AlphaGo Zero residual network for Roost."""

    def __init__(
        self,
        board_size: int,
        num_filters: int,
        num_blocks: int,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [ConvBlock(num_filters, board_size)]
        for _ in range(num_blocks):
            layers.append(ResBlock(num_filters))
        layers.append(OutBlock(board_size, num_filters))
        self.blocks = nn.Sequential(*layers)

    def forward(
        self,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Runs stem, residual tower, and policy/value heads."""
        policy, value = self.blocks(state)
        return policy, value


class AlphaLoss(nn.Module):
    """Combined value MSE and policy cross-entropy training loss."""

    def __init__(self) -> None:
        super().__init__()
        self.mse_loss = nn.MSELoss(reduction="mean")
        self.cross_entropy_loss = nn.CrossEntropyLoss(reduction="mean")

    def forward(
        self,
        y_policy: torch.Tensor,
        policy: torch.Tensor,
        y_value: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        """Computes sum of value MSE and policy cross-entropy losses."""
        loss: torch.Tensor = self.mse_loss(
            y_value[:, 0], value
        ) + self.cross_entropy_loss(y_policy, policy)
        return loss
