"""Shared filesystem and checkpoint helpers for scripts under ``tools/``."""

import os
import pathlib
import re
import shutil
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SHARD_GEN_RE = re.compile(r"gen_(\d+)\.npy")


def atomic_copy(src: pathlib.Path, dst: pathlib.Path) -> None:
    """Copies ``src`` to ``dst`` atomically with a temp file and os.replace."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def shard_gen(path: str | os.PathLike[str]) -> int | None:
    """Extracts the integer generation from a ``gen_NNNN.npy`` filename."""
    match = _SHARD_GEN_RE.fullmatch(pathlib.Path(path).name)
    return int(match.group(1)) if match else None


def shard_sort_key(path: pathlib.Path) -> tuple[int, int, str]:
    """Returns a sort key ordering ``gen_N.npy`` shards by integer ``N``."""
    gen = shard_gen(path)
    if gen is None:
        return (1, 0, path.name)
    return (0, gen, path.name)


def save_checkpoint_pair(
    torch_mod: Any,
    model: Any,
    out_pth: pathlib.Path,
    out_pt: pathlib.Path,
) -> None:
    """Saves a model state dict and TorchScript pair atomically."""
    out_pth.parent.mkdir(parents=True, exist_ok=True)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp_pth = out_pth.with_name(out_pth.name + ".tmp")
    tmp_pt = out_pt.with_name(out_pt.name + ".tmp")
    try:
        torch_mod.save(model.state_dict(), tmp_pth)
        torch_mod.jit.script(model).save(str(tmp_pt))
        os.replace(tmp_pth, out_pth)
        os.replace(tmp_pt, out_pt)
    finally:
        tmp_pth.unlink(missing_ok=True)
        tmp_pt.unlink(missing_ok=True)
