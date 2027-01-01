"""Shared helpers for Roost Python unit tests."""

import importlib.util
import pathlib
import sys
import types
from typing import Any

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[1]


def load_tool_module(name: str) -> types.ModuleType:
    """Loads ``tools/<name>.py`` and caches it in ``sys.modules[name]``."""
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(
        name, REPO_ROOT / "tools" / f"{name}.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load tool module {name!r}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def randomize_batch_norm(torch_mod: Any, model: Any) -> None:
    """Randomizes BatchNorm2d weights and running stats in-place."""
    with torch_mod.no_grad():
        for mod in model.modules():
            if isinstance(mod, torch_mod.nn.BatchNorm2d):
                mod.weight.uniform_(0.5, 1.5)
                mod.bias.uniform_(-0.5, 0.5)
                mod.running_mean.uniform_(-1.0, 1.0)
                mod.running_var.uniform_(0.5, 2.0)
