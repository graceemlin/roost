"""Function-preserving Net2Net expansion for v1 Roost ResNet checkpoints."""

import pathlib
import sys
from typing import Any

import macros
from tools import common


def _expand_bn_params(
    old_sd: dict[str, Any],
    new_sd: dict[str, Any],
    prefix: str,
    old_c: int,
) -> None:
    """Copies BatchNorm2d stats for ``[:old_c]`` and sets identity for new."""
    for name, fill_val in (
        ("weight", 1.0),
        ("bias", 0.0),
        ("running_mean", 0.0),
        ("running_var", 1.0),
    ):
        key = f"{prefix}.{name}"
        tensor = new_sd[key].clone()
        tensor.fill_(fill_val)
        tensor[:old_c] = old_sd[key]
        new_sd[key] = tensor
    nb_key = f"{prefix}.num_batches_tracked"
    if nb_key in old_sd and nb_key in new_sd:
        new_sd[nb_key] = old_sd[nb_key].clone()


def _expand_conv_weights(
    old_sd: dict[str, Any],
    new_sd: dict[str, Any],
    prefix: str,
    old_out: int,
    old_in: int,
    gen: Any,
    noise_std: float = 1e-4,
) -> None:
    """Expands a Conv2d weight/bias with zero outgoing and tiny incoming."""
    import torch  # noqa: PLC0415

    w_key = f"{prefix}.weight"
    weight = torch.zeros_like(new_sd[w_key])
    if weight.shape[0] > old_out:
        noise = torch.randn(
            (weight.shape[0] - old_out, *weight.shape[1:]),
            dtype=weight.dtype,
            generator=gen,
        )
        weight[old_out:] = noise * noise_std
    weight[:old_out, :old_in] = old_sd[w_key]
    new_sd[w_key] = weight
    b_key = f"{prefix}.bias"
    if b_key in old_sd and b_key in new_sd:
        bias = torch.zeros_like(new_sd[b_key])
        bias[:old_out] = old_sd[b_key]
        new_sd[b_key] = bias


def _expand_head_mlp(
    old_sd: dict[str, Any],
    new_sd: dict[str, Any],
    head_prefix: str,
    old_c: int,
    gen: Any,
    noise_std: float = 1e-4,
) -> None:
    """Expands a value or score head (1x1 conv, BN, fc1, fc2) identically."""
    import torch  # noqa: PLC0415

    _expand_conv_weights(
        old_sd, new_sd, f"{head_prefix}_conv1", 1, old_c, gen, noise_std=0.0
    )
    _expand_bn_params(old_sd, new_sd, f"{head_prefix}_bn1", 1)

    fc1_w_key = f"{head_prefix}_fc1.weight"
    fc1_w = torch.zeros_like(new_sd[fc1_w_key])
    if fc1_w.shape[0] > old_c:
        noise = torch.randn(
            (fc1_w.shape[0] - old_c, fc1_w.shape[1]),
            dtype=fc1_w.dtype,
            generator=gen,
        )
        fc1_w[old_c:] = noise * noise_std
    fc1_w[:old_c] = old_sd[fc1_w_key]
    new_sd[fc1_w_key] = fc1_w

    fc1_b_key = f"{head_prefix}_fc1.bias"
    fc1_b = torch.zeros_like(new_sd[fc1_b_key])
    fc1_b[:old_c] = old_sd[fc1_b_key]
    new_sd[fc1_b_key] = fc1_b

    fc2_w_key = f"{head_prefix}_fc2.weight"
    fc2_w = torch.zeros_like(new_sd[fc2_w_key])
    fc2_w[:, :old_c] = old_sd[fc2_w_key]
    new_sd[fc2_w_key] = fc2_w
    fc2_b_key = f"{head_prefix}_fc2.bias"
    new_sd[fc2_b_key] = old_sd[fc2_b_key].clone()


def expand_checkpoint_net2net(
    old_pth: pathlib.Path,
    out_pth: pathlib.Path,
    out_pt: pathlib.Path,
    old_channels: int,
    old_blocks: int,
    new_channels: int,
    new_blocks: int,
    seed: int = 42,
) -> None:
    """Expands a ``.pth`` checkpoint to a larger ResNet preserving outputs.

    Copies old weights into the first ``old_channels`` channels, sets outgoing
    weights from new channels to zero, adds small random incoming weights for
    symmetry breaking, and initializes extra residual blocks with zero ``bn2``
    scale/bias so each extra block starts as an exact identity.
    """
    if new_channels < old_channels or new_blocks < old_blocks:
        raise ValueError(
            "Net2Net expansion requires non-decreasing channels and blocks."
        )
    if str(common.REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(common.REPO_ROOT))
    import torch  # noqa: PLC0415

    import net  # noqa: PLC0415

    old_sd = torch.load(old_pth, map_location="cpu", weights_only=True)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = net.Net(macros.BOARD_SIZE, new_channels, new_blocks)
    new_sd = model.state_dict()

    # Stem conv + BN.
    _expand_conv_weights(
        old_sd,
        new_sd,
        "conv_block.conv1",
        old_channels,
        macros.INPUT_CHANNELS,
        gen,
    )
    _expand_bn_params(old_sd, new_sd, "conv_block.bn1", old_channels)

    # Existing residual blocks: widen while keeping [:old_channels] exact.
    for idx in range(old_blocks):
        blk = f"res_blocks.{idx}"
        _expand_conv_weights(
            old_sd, new_sd, f"{blk}.conv1", old_channels, old_channels, gen
        )
        _expand_bn_params(old_sd, new_sd, f"{blk}.bn1", old_channels)
        _expand_conv_weights(
            old_sd, new_sd, f"{blk}.conv2", old_channels, old_channels, gen
        )
        _expand_bn_params(old_sd, new_sd, f"{blk}.bn2", old_channels)

    # Extra residual blocks: zero bn2 scale/bias for exact identity at step 0.
    for idx in range(old_blocks, new_blocks):
        blk = f"res_blocks.{idx}"
        new_sd[f"{blk}.bn2.weight"] = torch.zeros_like(
            new_sd[f"{blk}.bn2.weight"]
        )
        new_sd[f"{blk}.bn2.bias"] = torch.zeros_like(new_sd[f"{blk}.bn2.bias"])

    # Value, score, and policy heads.
    _expand_head_mlp(old_sd, new_sd, "out_block.v", old_channels, gen)
    _expand_head_mlp(old_sd, new_sd, "out_block.s", old_channels, gen)
    _expand_conv_weights(
        old_sd, new_sd, "out_block.p_conv1", 2, old_channels, gen, noise_std=0.0
    )
    _expand_bn_params(old_sd, new_sd, "out_block.p_bn1", 2)
    new_sd["out_block.p_fc1.weight"] = old_sd["out_block.p_fc1.weight"].clone()
    new_sd["out_block.p_fc1.bias"] = old_sd["out_block.p_fc1.bias"].clone()

    model.load_state_dict(new_sd)
    model.eval()
    common.save_checkpoint_pair(torch, model, out_pth, out_pt)
