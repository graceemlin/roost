"""PyTorch dual-head ResNet and AlphaZero+score loss for Environmental Go."""

import torch
from torch import nn
from torch.nn import functional as nn_functional

import macros


class ConvBlock(nn.Module):
    """Initial 3x3 convolutional input stem (9 spatial input channels)."""

    def __init__(
        self,
        num_filters: int,
        board_size: int,
        in_channels: int = macros.INPUT_CHANNELS,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.conv1 = nn.Conv2d(in_channels, num_filters, 3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.board_size = board_size

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Applies conv + batch norm + ReLU to input board planes."""
        out = state.reshape(
            -1, self.in_channels, self.board_size, self.board_size
        )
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
    """Policy (83 logits), win/loss tanh value, and score-margin heads."""

    def __init__(self, board_size: int, num_filters: int) -> None:
        super().__init__()
        self.board_size = board_size
        board_area = board_size * board_size
        # 0..board_area-1 plays, board_area PASS, board_area+1 COUPON.
        num_actions = board_area + 2

        self.v_conv1 = nn.Conv2d(num_filters, 1, kernel_size=1)
        self.v_bn1 = nn.BatchNorm2d(1)
        self.v_fc1 = nn.Linear(board_area, num_filters)
        self.v_fc2 = nn.Linear(num_filters, 1)

        self.s_conv1 = nn.Conv2d(num_filters, 1, kernel_size=1)
        self.s_bn1 = nn.BatchNorm2d(1)
        self.s_fc1 = nn.Linear(board_area, num_filters)
        self.s_fc2 = nn.Linear(num_filters, 1)

        self.p_conv1 = nn.Conv2d(num_filters, 2, kernel_size=1)
        self.p_bn1 = nn.BatchNorm2d(2)
        self.p_fc1 = nn.Linear(board_area * 2, num_actions)

    def forward(
        self,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Computes policy logits, win value, and remaining score prediction.

        Args:
            state: Residual tower feature tensor ``[batch, C, H, W]``.

        Returns:
            Tuple ``(policy_logits, win_value, score_mean)`` where
            ``policy_logits`` has shape ``[batch, 83]``, ``win_value`` has
            shape ``[batch, 1]`` in ``[-1, 1]``, and ``score_mean`` has shape
            ``[batch, 1]`` predicting normalized remaining score
            ``(final_score - (current_coupon_score_diff - komi)) /
            SCORE_SCALE``.
        """
        board_area = self.board_size * self.board_size

        v = nn_functional.relu(self.v_bn1(self.v_conv1(state)))
        v = v.reshape(-1, board_area)
        v = nn_functional.relu(self.v_fc1(v))
        v = torch.tanh(self.v_fc2(v))

        s = nn_functional.relu(self.s_bn1(self.s_conv1(state)))
        s = s.reshape(-1, board_area)
        s = nn_functional.relu(self.s_fc1(s))
        s = self.s_fc2(s)

        p = nn_functional.relu(self.p_bn1(self.p_conv1(state)))
        p = p.reshape(-1, board_area * 2)
        p = self.p_fc1(p)
        return p, v, s


class Net(nn.Module):
    """TorchScript-compatible Environmental Go dual-head residual network."""

    def __init__(
        self,
        board_size: int,
        num_filters: int,
        num_blocks: int,
        in_channels: int = macros.INPUT_CHANNELS,
    ) -> None:
        super().__init__()
        self.conv_block = ConvBlock(num_filters, board_size, in_channels)
        self.res_blocks = nn.ModuleList(
            [ResBlock(num_filters) for _ in range(num_blocks)]
        )
        self.out_block = OutBlock(board_size, num_filters)

    def forward(
        self,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs stem, residual tower, and policy/win/score heads."""
        out = self.conv_block(state)
        for block in self.res_blocks:
            out = block(out)
        policy, win_value, score_mean = self.out_block(out)
        return policy, win_value, score_mean


class AlphaLoss(nn.Module):
    """Combined policy CE, win-value MSE, and SmoothL1 score-margin loss."""

    def __init__(self, lambda_score: float = 0.5) -> None:
        super().__init__()
        self.lambda_score = lambda_score
        self.mse_loss = nn.MSELoss(reduction="mean")
        self.cross_entropy_loss = nn.CrossEntropyLoss(reduction="mean")
        self.score_loss = nn.SmoothL1Loss(reduction="mean")

    def forward(
        self,
        y_policy: torch.Tensor,
        policy: torch.Tensor,
        y_value: torch.Tensor,
        value: torch.Tensor,
        y_score: torch.Tensor | None = None,
        score: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Computes combined policy, win-value, and score-margin loss.

        Args:
            y_policy: Predicted policy logits ``[batch, 83]``.
            policy: Target policy distribution ``[batch, 83]``.
            y_value: Predicted win/loss scalar ``[batch, 1]``.
            value: Target win/loss scalar ``[batch]`` or ``[batch, 1]``.
            y_score: Optional predicted remaining score ``[batch, 1]``.
            score: Optional target remaining score ``[batch]`` or
                ``[batch, 1]``.

        Returns:
            Scalar combined loss tensor.

        Raises:
            ValueError: If only one of ``y_score``/``score`` is provided or if
                prediction and target element counts mismatch.
        """
        if (y_score is None) != (score is None):
            raise ValueError(
                "y_score and score must either both be provided or both None."
            )
        pred_win = y_value.reshape(-1)
        target_win = value.reshape(-1)
        if pred_win.numel() != target_win.numel():
            raise ValueError(
                f"Mismatched value sizes: {pred_win.numel()} vs "
                f"{target_win.numel()}."
            )
        loss: torch.Tensor = self.cross_entropy_loss(
            y_policy, policy
        ) + self.mse_loss(pred_win, target_win)
        if y_score is not None and score is not None:
            pred_score = y_score.reshape(-1)
            target_score = score.reshape(-1)
            if pred_score.numel() != target_score.numel():
                raise ValueError(
                    f"Mismatched score sizes: {pred_score.numel()} vs "
                    f"{target_score.numel()}."
                )
            loss = loss + self.lambda_score * self.score_loss(
                pred_score, target_score
            )
        return loss
