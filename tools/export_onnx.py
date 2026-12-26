"""Standalone CLI to convert a Roost ``.pth`` checkpoint to ONNX."""

import argparse
import pathlib
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import macros  # noqa: E402
import train_net  # noqa: E402


def infer_arch_from_state_dict(state_dict: dict[str, Any]) -> tuple[int, int]:
    """Infers ``(channels, num_blocks)`` using ``net.infer_arch_spec``."""
    import net  # noqa: PLC0415

    _, channels, num_blocks = net.infer_arch_spec(state_dict)
    return channels, num_blocks


def export_checkpoint(
    pth_path: pathlib.Path,
    out_path: pathlib.Path | None = None,
    channels: int | None = None,
    num_blocks: int | None = None,
    opset_version: int = train_net.DEFAULT_ONNX_OPSET,
    arch: str | None = None,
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
        arch: Optional architecture version (inferred when omitted).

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
    if arch is not None and arch not in train_net.VALID_ARCHES:
        raise ValueError(
            f"--arch must be one of {train_net.VALID_ARCHES}, got {arch!r}."
        )

    import torch  # noqa: PLC0415

    import net  # noqa: PLC0415

    state_dict = torch.load(pth_path, map_location="cpu", weights_only=True)
    if not isinstance(state_dict, dict):
        raise ValueError(
            f"Expected a state-dict mapping in {pth_path}, "
            f"got {type(state_dict).__name__}."
        )

    if arch is None or channels is None or num_blocks is None:
        inferred_arch, inferred_channels, inferred_blocks = net.infer_arch_spec(
            state_dict
        )
        resolved_arch = inferred_arch if arch is None else arch
        resolved_channels = inferred_channels if channels is None else channels
        resolved_blocks = inferred_blocks if num_blocks is None else num_blocks
    else:
        resolved_arch = arch
        resolved_channels = channels
        resolved_blocks = num_blocks

    model = net.build_net(
        resolved_arch, macros.BOARD_SIZE, resolved_channels, resolved_blocks
    )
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
        "--arch",
        choices=train_net.VALID_ARCHES,
        default=None,
        help="Model architecture version (inferred when omitted).",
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
        arch=args.arch,
    )


if __name__ == "__main__":
    main()
