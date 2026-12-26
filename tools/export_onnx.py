"""Standalone CLI to convert a Roost ``.pth`` checkpoint to ONNX."""

import argparse
import pathlib
import re
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import macros  # noqa: E402
import train_net  # noqa: E402

# Keep weight-key parsing in sync with tools/train_loop.py and
# tools/kaggle_session.py.
_RES_BLOCK_RE = re.compile(r"res_blocks\.\d+\.conv1\.weight")


def infer_arch_from_state_dict(state_dict: dict[str, Any]) -> tuple[int, int]:
    """Infers ``(channels, num_blocks)`` from a ``net.Net`` state dict.

    Args:
        state_dict: Mapping loaded from a Roost ``.pth`` checkpoint.

    Returns:
        Tuple of ``(channels, num_blocks)``.

    Raises:
        ValueError: If stem or residual-block weight tensors are missing.
    """
    stem = state_dict.get("conv_block.conv1.weight")
    if stem is None or not hasattr(stem, "shape") or len(stem.shape) < 1:
        raise ValueError(
            "Checkpoint state dict is missing conv_block.conv1.weight."
        )
    channels = int(stem.shape[0])
    num_blocks = sum(
        1 for key in state_dict if _RES_BLOCK_RE.fullmatch(str(key))
    )
    if channels < 1 or num_blocks < 1:
        raise ValueError(
            f"Invalid inferred architecture: channels={channels}, "
            f"num_blocks={num_blocks}."
        )
    return channels, num_blocks


def export_checkpoint(
    pth_path: pathlib.Path,
    out_path: pathlib.Path | None = None,
    channels: int | None = None,
    num_blocks: int | None = None,
    opset_version: int = train_net.DEFAULT_ONNX_OPSET,
) -> pathlib.Path:
    """Loads a ``.pth`` state dict and exports it to ONNX.

    Args:
        pth_path: Source ``.pth`` state-dict checkpoint path.
        out_path: Optional output ``.onnx`` path. Defaults to
            ``pth_path.with_suffix(".onnx")``.
        channels: Optional ResNet filter count (inferred when omitted).
        num_blocks: Optional ResNet residual block count (inferred when
            omitted).
        opset_version: Target ONNX opset version.

    Returns:
        Path to the written ``.onnx`` file.

    Raises:
        FileNotFoundError: If ``pth_path`` does not exist.
        ValueError: If arguments or checkpoint tensors are invalid.
    """
    if not pth_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {pth_path}")
    if channels is not None and channels < 1:
        raise ValueError(f"--channels must be >= 1, got {channels}.")
    if num_blocks is not None and num_blocks < 1:
        raise ValueError(f"--num-blocks must be >= 1, got {num_blocks}.")
    if opset_version < 1:
        raise ValueError(f"--opset must be >= 1, got {opset_version}.")

    import torch  # noqa: PLC0415

    import net  # noqa: PLC0415

    state_dict = torch.load(pth_path, map_location="cpu", weights_only=True)
    if not isinstance(state_dict, dict):
        raise ValueError(
            f"Expected a state-dict mapping in {pth_path}, "
            f"got {type(state_dict).__name__}."
        )

    if channels is None or num_blocks is None:
        inferred_channels, inferred_blocks = infer_arch_from_state_dict(
            state_dict
        )
        resolved_channels = inferred_channels if channels is None else channels
        resolved_blocks = inferred_blocks if num_blocks is None else num_blocks
    else:
        resolved_channels = channels
        resolved_blocks = num_blocks

    model = net.Net(macros.BOARD_SIZE, resolved_channels, resolved_blocks)
    model.load_state_dict(state_dict)
    model.eval()

    target_path = (
        out_path if out_path is not None else pth_path.with_suffix(".onnx")
    )
    train_net.save_onnx(
        model,
        str(target_path),
        device=torch.device("cpu"),
        opset_version=opset_version,
    )
    return target_path


def build_arg_parser() -> argparse.ArgumentParser:
    """Builds the CLI argument parser for ``tools/export_onnx.py``."""
    parser = argparse.ArgumentParser(
        description="Convert a Roost .pth state-dict checkpoint to ONNX."
    )
    parser.add_argument(
        "--pth",
        required=True,
        help="Input .pth state-dict checkpoint path.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output .onnx file path (default: <pth stem>.onnx).",
    )
    parser.add_argument(
        "--channels",
        type=int,
        default=None,
        help="ResNet channel width (inferred from checkpoint when omitted).",
    )
    parser.add_argument(
        "--num-blocks",
        type=int,
        default=None,
        help="ResNet residual block count (inferred when omitted).",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=train_net.DEFAULT_ONNX_OPSET,
        help="Target ONNX opset version.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Parses CLI flags and exports the checkpoint to ONNX."""
    args = build_arg_parser().parse_args(argv)
    export_checkpoint(
        pth_path=pathlib.Path(args.pth),
        out_path=pathlib.Path(args.out) if args.out is not None else None,
        channels=args.channels,
        num_blocks=args.num_blocks,
        opset_version=args.opset,
    )


if __name__ == "__main__":
    main()
