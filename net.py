"""PyTorch dual-head ResNet and AlphaZero+score loss for Environmental Go."""

from collections.abc import Mapping
import os
import re
from typing import Any

import torch
from torch import nn
from torch.nn import functional as nn_functional

import macros

VALID_ARCHES: tuple[str, ...] = macros.VALID_ARCHES
_RES_BLOCK_RE = re.compile(r"res_blocks\.\d+\.conv1\.weight")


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


class ConvBlockV2(nn.Module):
    """Bias-free 3x3 convolutional input stem for NetV2."""

    def __init__(
        self,
        num_filters: int,
        board_size: int,
        in_channels: int = macros.INPUT_CHANNELS,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.board_size = board_size
        self.conv1 = nn.Conv2d(
            in_channels,
            num_filters,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(num_filters)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Applies conv, batch norm, and ReLU to input board planes."""
        out = state.reshape(
            -1, self.in_channels, self.board_size, self.board_size
        )
        return nn_functional.relu(self.bn1(self.conv1(out)))


class GlobalPoolBiasBlock(nn.Module):
    """KataGo-style global pooling bias projection for residual trunks."""

    def __init__(self, num_filters: int, gpool_channels: int) -> None:
        super().__init__()
        self.num_filters = num_filters
        self.conv_g = nn.Conv2d(
            num_filters, gpool_channels, kernel_size=1, bias=False
        )
        self.bn_g = nn.BatchNorm2d(gpool_channels)
        self.fc_g = nn.Linear(2 * gpool_channels, num_filters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Computes per-channel global bias tensor ``[batch, C, 1, 1]``."""
        g = nn_functional.relu(self.bn_g(self.conv_g(x)))
        mean = g.mean(dim=[2, 3])
        mx = g.amax(dim=[2, 3])
        pooled = torch.cat([mean, mx], dim=1)
        bias: torch.Tensor = self.fc_g(pooled)
        return bias.reshape(-1, self.num_filters, 1, 1)


class ResBlockV2(nn.Module):
    """Two-layer residual block with KataGo-style global pooling bias."""

    def __init__(
        self,
        num_filters: int,
        gpool_channels: int = 0,
        stride: int = 1,
    ) -> None:
        super().__init__()
        resolved_gpool = (
            gpool_channels if gpool_channels > 0 else max(8, num_filters // 4)
        )
        self.conv1 = nn.Conv2d(
            num_filters,
            num_filters,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.gpool = GlobalPoolBiasBlock(num_filters, resolved_gpool)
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
        """Runs residual forward pass with per-channel global bias."""
        residual = x
        out = nn_functional.relu(self.bn1(self.conv1(x)))
        out = out + self.gpool(out)
        out = self.bn2(self.conv2(out))
        out = out + residual
        return nn_functional.relu(out)


class OutBlockV2(nn.Module):
    """D4-equivariant policy/ownership heads and D4-invariant value/score."""

    def __init__(self, board_size: int, num_filters: int) -> None:
        super().__init__()
        self.board_size = board_size
        head_mid = max(8, num_filters // 4)

        self.p_conv1 = nn.Conv2d(
            num_filters, head_mid, kernel_size=1, bias=False
        )
        self.p_bn1 = nn.BatchNorm2d(head_mid)
        self.p_board_conv = nn.Conv2d(head_mid, 1, kernel_size=1)
        self.p_gpool_fc = nn.Linear(2 * head_mid, 2)

        self.v_conv1 = nn.Conv2d(
            num_filters, head_mid, kernel_size=1, bias=False
        )
        self.v_bn1 = nn.BatchNorm2d(head_mid)
        self.v_fc1 = nn.Linear(2 * head_mid, num_filters)
        self.v_fc2 = nn.Linear(num_filters, 1)

        self.s_conv1 = nn.Conv2d(
            num_filters, head_mid, kernel_size=1, bias=False
        )
        self.s_bn1 = nn.BatchNorm2d(head_mid)
        self.s_fc1 = nn.Linear(2 * head_mid, num_filters)
        self.s_fc2 = nn.Linear(num_filters, 1)

        self.own_conv = nn.Conv2d(num_filters, 1, kernel_size=1)

    def forward(
        self,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Computes policy logits, win value, and remaining score."""
        board_area = self.board_size * self.board_size

        p = nn_functional.relu(self.p_bn1(self.p_conv1(state)))
        p_board: torch.Tensor = self.p_board_conv(p)
        p_board = p_board.reshape(-1, board_area)
        p_pool = torch.cat([p.mean(dim=[2, 3]), p.amax(dim=[2, 3])], dim=1)
        p_special: torch.Tensor = self.p_gpool_fc(p_pool)
        policy = torch.cat([p_board, p_special], dim=1)

        v = nn_functional.relu(self.v_bn1(self.v_conv1(state)))
        v = torch.cat([v.mean(dim=[2, 3]), v.amax(dim=[2, 3])], dim=1)
        v = nn_functional.relu(self.v_fc1(v))
        win = torch.tanh(self.v_fc2(v))

        s = nn_functional.relu(self.s_bn1(self.s_conv1(state)))
        s = torch.cat([s.mean(dim=[2, 3]), s.amax(dim=[2, 3])], dim=1)
        s = nn_functional.relu(self.s_fc1(s))
        score: torch.Tensor = self.s_fc2(s)
        return policy, win, score

    def forward_with_aux(
        self,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Computes policy, win, score, and training-only ownership map."""
        policy, win, score = self.forward(state)
        ownership = torch.tanh(self.own_conv(state)).reshape(
            -1, self.board_size, self.board_size
        )
        return policy, win, score, ownership


class NetV2(nn.Module):
    """KataGo-style ResNet with global pooling and equivariant heads."""

    def __init__(
        self,
        board_size: int,
        num_filters: int,
        num_blocks: int,
        in_channels: int = macros.INPUT_CHANNELS,
    ) -> None:
        super().__init__()
        self.conv_block = ConvBlockV2(num_filters, board_size, in_channels)
        gpool_channels = max(8, num_filters // 4)
        blocks: list[nn.Module] = []
        for idx in range(num_blocks):
            if idx % 2 == 1:
                blocks.append(ResBlockV2(num_filters, gpool_channels))
            else:
                blocks.append(ResBlock(num_filters))
        self.res_blocks = nn.ModuleList(blocks)
        self.out_block = OutBlockV2(board_size, num_filters)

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

    def forward_with_aux(
        self,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs forward pass plus the training-only ownership head."""
        out = self.conv_block(state)
        for block in self.res_blocks:
            out = block(out)
        return self.out_block.forward_with_aux(out)


def build_net(
    arch: str,
    board_size: int,
    num_filters: int,
    num_blocks: int,
    in_channels: int = macros.INPUT_CHANNELS,
) -> nn.Module:
    """Builds a Roost network for the requested architecture version.

    Args:
        arch: Architecture identifier (``"v1"`` or ``"v2"``).
        board_size: Square board side length.
        num_filters: Residual trunk channel width.
        num_blocks: Number of residual blocks.
        in_channels: Number of spatial input planes.

    Returns:
        Constructed ``Net`` or ``NetV2`` module.

    Raises:
        ValueError: If ``arch`` is unknown or dimensions are invalid.
    """
    if board_size < 1:
        raise ValueError(f"board_size must be >= 1, got {board_size}.")
    if num_filters < 1:
        raise ValueError(f"num_filters must be >= 1, got {num_filters}.")
    if num_blocks < 1:
        raise ValueError(f"num_blocks must be >= 1, got {num_blocks}.")
    if arch == "v1":
        return Net(board_size, num_filters, num_blocks, in_channels)
    if arch == "v2":
        return NetV2(board_size, num_filters, num_blocks, in_channels)
    raise ValueError(
        f"Unknown architecture {arch!r}; expected one of {VALID_ARCHES}."
    )


def infer_arch_spec(state_dict: Mapping[str, Any]) -> tuple[str, int, int]:
    """Infers ``(arch, num_filters, num_blocks)`` from a state dict.

    Args:
        state_dict: Mapping loaded from a Roost ``.pth`` checkpoint.

    Returns:
        Tuple ``(arch, num_filters, num_blocks)`` where ``arch`` is ``"v2"``
        when ``out_block.p_board_conv.weight`` exists, else ``"v1"``.

    Raises:
        ValueError: If stem or residual-block weight tensors are missing.
    """
    stem = state_dict.get("conv_block.conv1.weight")
    if stem is None or not hasattr(stem, "shape") or len(stem.shape) < 1:
        raise ValueError(
            "Checkpoint state dict is missing conv_block.conv1.weight."
        )
    num_filters = int(stem.shape[0])
    num_blocks = sum(
        1 for key in state_dict if _RES_BLOCK_RE.fullmatch(str(key))
    )
    if num_filters < 1 or num_blocks < 1:
        raise ValueError(
            f"Invalid inferred architecture: num_filters={num_filters}, "
            f"num_blocks={num_blocks}."
        )
    arch = "v2" if "out_block.p_board_conv.weight" in state_dict else "v1"
    return arch, num_filters, num_blocks


def load_checkpoint(
    pth_path: str | os.PathLike[str],
    *,
    arch: str | None = None,
    channels: int | None = None,
    num_blocks: int | None = None,
    board_size: int = macros.BOARD_SIZE,
    map_location: Any = "cpu",
) -> tuple[nn.Module, tuple[str, int, int]]:
    """Loads a weights-only ``.pth`` checkpoint into an eval-mode model.

    Args:
        pth_path: Path to a saved state-dict checkpoint.
        arch: Optional architecture override (inferred when omitted).
        channels: Optional filter width override (inferred when omitted).
        num_blocks: Optional residual block count override (inferred when
            omitted).
        board_size: Square board side length passed to ``build_net``.
        map_location: Device mapping passed to ``torch.load``.

    Returns:
        Tuple ``(model, (arch, channels, num_blocks))``.

    Raises:
        ValueError: If the checkpoint is not a mapping or fails spec checks.
    """
    state_dict = torch.load(
        pth_path, map_location=map_location, weights_only=True
    )
    if not isinstance(state_dict, dict):
        raise ValueError(
            f"Expected a state-dict mapping in {pth_path}, "
            f"got {type(state_dict).__name__}."
        )
    if arch is None or channels is None or num_blocks is None:
        inferred_arch, inferred_channels, inferred_blocks = infer_arch_spec(
            state_dict
        )
        resolved_arch = inferred_arch if arch is None else arch
        resolved_channels = inferred_channels if channels is None else channels
        resolved_blocks = inferred_blocks if num_blocks is None else num_blocks
    else:
        resolved_arch = arch
        resolved_channels = channels
        resolved_blocks = num_blocks
    model = build_net(
        resolved_arch, board_size, resolved_channels, resolved_blocks
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model, (resolved_arch, resolved_channels, resolved_blocks)


class AlphaLoss(nn.Module):
    """Combined policy CE, win MSE, score SmoothL1, and ownership MSE loss."""

    def __init__(
        self,
        lambda_score: float = 0.5,
        lambda_ownership: float = 0.15,
    ) -> None:
        super().__init__()
        self.lambda_score = lambda_score
        self.lambda_ownership = lambda_ownership
        self.mse_loss = nn.MSELoss(reduction="mean")
        self.cross_entropy_loss = nn.CrossEntropyLoss(reduction="mean")
        self.score_loss = nn.SmoothL1Loss(reduction="mean")

    def _ownership_loss(
        self,
        y_ownership: torch.Tensor,
        ownership: torch.Tensor,
        ownership_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Computes masked per-point MSE over rows with valid ownership."""
        batch_size = y_ownership.shape[0]
        if ownership.shape[0] != batch_size:
            raise ValueError(
                f"Mismatched ownership batch sizes: {batch_size} vs "
                f"{ownership.shape[0]}."
            )
        pred_own = y_ownership.reshape(batch_size, -1)
        target_own = ownership.reshape(batch_size, -1).to(
            device=pred_own.device, dtype=pred_own.dtype
        )
        if pred_own.shape != target_own.shape:
            raise ValueError(
                f"Mismatched ownership shapes: {tuple(y_ownership.shape)} vs "
                f"{tuple(ownership.shape)}."
            )
        if ownership_mask is None:
            result: torch.Tensor = self.mse_loss(pred_own, target_own)
            return result
        mask = ownership_mask.reshape(-1).to(
            device=pred_own.device, dtype=torch.bool
        )
        if mask.shape[0] != batch_size:
            raise ValueError(
                f"Mismatched ownership_mask size: {mask.shape[0]} vs "
                f"{batch_size}."
            )
        mask_2d = mask.unsqueeze(1)
        zeros = torch.zeros_like(pred_own)
        safe_target = torch.where(mask_2d, target_own, zeros)
        diff = torch.where(mask_2d, pred_own - safe_target, zeros)
        per_row_mse = (diff * diff).mean(dim=1)
        valid_count = mask.to(dtype=per_row_mse.dtype).sum()
        return per_row_mse.sum() / valid_count.clamp_min(1.0)

    def forward(
        self,
        y_policy: torch.Tensor,
        policy: torch.Tensor,
        y_value: torch.Tensor,
        value: torch.Tensor,
        y_score: torch.Tensor | None = None,
        score: torch.Tensor | None = None,
        y_ownership: torch.Tensor | None = None,
        ownership: torch.Tensor | None = None,
        ownership_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Computes combined policy, win, score, and optional ownership loss.

        Args:
            y_policy: Predicted policy logits ``[batch, 83]``.
            policy: Target policy distribution ``[batch, 83]``.
            y_value: Predicted win/loss scalar ``[batch, 1]``.
            value: Target win/loss scalar ``[batch]`` or ``[batch, 1]``.
            y_score: Optional predicted remaining score ``[batch, 1]``.
            score: Optional target remaining score ``[batch]`` or
                ``[batch, 1]``.
            y_ownership: Optional predicted ownership map ``[batch, H, W]``.
            ownership: Optional target ownership map ``[batch, H, W]``.
            ownership_mask: Optional boolean row mask ``[batch]`` selecting
                rows with valid ownership targets.

        Returns:
            Scalar combined loss tensor.

        Raises:
            ValueError: If paired optional arguments disagree or tensor sizes
                mismatch.
        """
        if (y_score is None) != (score is None):
            raise ValueError(
                "y_score and score must either both be provided or both None."
            )
        if (y_ownership is None) != (ownership is None):
            raise ValueError(
                "y_ownership and ownership must either both be provided or "
                "both None."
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
        if y_ownership is not None and ownership is not None:
            own_loss = self._ownership_loss(
                y_ownership, ownership, ownership_mask
            )
            loss = loss + self.lambda_ownership * own_loss
        return loss
