"""Standalone CLI to convert a Roost ``.pth`` checkpoint to ONNX."""

import argparse
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import train_net  # noqa: E402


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

    model, _ = net.load_checkpoint(
        pth_path, arch=arch, channels=channels, num_blocks=num_blocks
    )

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
