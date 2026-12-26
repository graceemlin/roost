"""Tests for ONNX model export and eager/TorchScript/ORT parity."""

import importlib.util
import pathlib
import sys
from typing import Any

import numpy as np
import pytest

import macros
import train_net

_EXPORT_SPEC = importlib.util.spec_from_file_location(
    "export_onnx",
    pathlib.Path(__file__).resolve().parents[1] / "tools" / "export_onnx.py",
)
assert _EXPORT_SPEC is not None and _EXPORT_SPEC.loader is not None
export_onnx = importlib.util.module_from_spec(_EXPORT_SPEC)
sys.modules["export_onnx"] = export_onnx
_EXPORT_SPEC.loader.exec_module(export_onnx)


def _make_randomized_net(
    torch_mod: Any, net_mod: Any, num_filters: int, num_blocks: int
) -> Any:
    torch_mod.manual_seed(23)
    model = net_mod.Net(
        board_size=macros.BOARD_SIZE,
        num_filters=num_filters,
        num_blocks=num_blocks,
    )
    # Randomize BatchNorm parameters and running stats so eval-mode parity
    # checks non-trivial scaling and shifting.
    with torch_mod.no_grad():
        for mod in model.modules():
            if isinstance(mod, torch_mod.nn.BatchNorm2d):
                mod.weight.uniform_(0.5, 1.5)
                mod.bias.uniform_(-0.5, 0.5)
                mod.running_mean.uniform_(-1.0, 1.0)
                mod.running_var.uniform_(0.5, 2.0)
    return model


@pytest.mark.parametrize(
    ("num_filters", "num_blocks"),
    [
        (4, 2),
        (16, 2),
    ],
)
def test_save_onnx_matches_eager_and_torchscript_across_batches(
    tmp_path: pathlib.Path,
    num_filters: int,
    num_blocks: int,
) -> None:
    torch_mod = pytest.importorskip("torch")
    net_mod = pytest.importorskip("net")
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    model = _make_randomized_net(torch_mod, net_mod, num_filters, num_blocks)
    # Pass model in train() mode to confirm save_onnx restores model.training.
    model.train()
    onnx_path = str(
        tmp_path / "nested" / f"model_b{num_blocks}c{num_filters}.onnx"
    )
    written_onnx = train_net.save_onnx(
        model, onnx_path, device=torch_mod.device("cpu")
    )
    assert written_onnx == onnx_path
    assert model.training is True

    model.eval()
    prefix = str(tmp_path / f"trace_b{num_blocks}c{num_filters}_")
    _, pt_path = train_net.save_trace(
        model, prefix, 0, device=torch_mod.device("cpu")
    )
    assert model.training is False

    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)

    scripted = torch_mod.jit.load(pt_path, map_location="cpu")
    scripted.eval()
    session = ort.InferenceSession(
        onnx_path, providers=["CPUExecutionProvider"]
    )

    rng = np.random.default_rng(101)
    for batch_size in (1, 4, 17):
        x_np = rng.standard_normal(
            (
                batch_size,
                macros.INPUT_CHANNELS,
                macros.BOARD_SIZE,
                macros.BOARD_SIZE,
            )
        ).astype(np.float32)
        x_torch = torch_mod.from_numpy(x_np)
        with torch_mod.no_grad():
            eager_out = [t.numpy() for t in model(x_torch)]
            jit_out = [t.numpy() for t in scripted(x_torch)]
        ort_out = session.run(None, {"state": x_np})

        assert len(ort_out) == 3
        assert ort_out[0].shape == (batch_size, macros.NUM_ACTIONS)
        assert ort_out[1].shape == (batch_size, 1)
        assert ort_out[2].shape == (batch_size, 1)
        for eager_arr, jit_arr, ort_arr in zip(
            eager_out, jit_out, ort_out, strict=True
        ):
            np.testing.assert_allclose(ort_arr, eager_arr, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(ort_arr, jit_arr, rtol=1e-4, atol=1e-4)


def test_train_exports_onnx_only_when_enabled(tmp_path: pathlib.Path) -> None:
    torch_mod = pytest.importorskip("torch")
    net_mod = pytest.importorskip("net")
    pytest.importorskip("onnx")

    model = _make_randomized_net(
        torch_mod, net_mod, num_filters=4, num_blocks=1
    )
    loss_fn = net_mod.AlphaLoss()
    optimizer = torch_mod.optim.SGD(model.parameters(), lr=1e-3)
    batch = (
        torch_mod.zeros(
            (2, macros.INPUT_CHANNELS, macros.BOARD_SIZE, macros.BOARD_SIZE),
            dtype=torch_mod.float32,
        ),
        torch_mod.full(
            (2, macros.NUM_ACTIONS),
            1.0 / macros.NUM_ACTIONS,
            dtype=torch_mod.float32,
        ),
        torch_mod.zeros((2,), dtype=torch_mod.float32),
        torch_mod.zeros((2,), dtype=torch_mod.float32),
    )

    off_prefix = str(tmp_path / "off" / "ckpt_")
    train_net.train(
        trainset=[batch],
        valset=[batch],
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        save_name=off_prefix,
        logger=None,
        epochs=1,
        samples_per_epoch=1,
        device=torch_mod.device("cpu"),
        export_onnx=False,
    )
    assert pathlib.Path(f"{off_prefix}0.pt").exists()
    assert not pathlib.Path(f"{off_prefix}0.onnx").exists()

    on_prefix = str(tmp_path / "on" / "ckpt_")
    train_net.train(
        trainset=[batch],
        valset=[batch],
        model=model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        save_name=on_prefix,
        logger=None,
        epochs=1,
        samples_per_epoch=1,
        device=torch_mod.device("cpu"),
        export_onnx=True,
    )
    assert pathlib.Path(f"{on_prefix}0.pt").exists()
    assert pathlib.Path(f"{on_prefix}0.onnx").exists()


def test_start_train_fails_fast_when_onnx_missing(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("net")

    monkeypatch.setattr(train_net.importlib.util, "find_spec", lambda _: None)

    def _fail_if_loaded(*unused_args: Any, **unused_kwargs: Any) -> Any:
        del unused_args, unused_kwargs
        raise AssertionError("load_numpy_shards must not run without onnx")

    monkeypatch.setattr(train_net, "load_numpy_shards", _fail_if_loaded)
    config = train_net.TrainConfig(
        data_dir=str(tmp_path),
        save_name=str(tmp_path / "ckpt_"),
        export_onnx=True,
    )
    with pytest.raises(ImportError, match="onnx"):
        train_net.start_train(config)


def test_export_onnx_cli_infers_arch_and_matches_ort(
    tmp_path: pathlib.Path,
) -> None:
    torch_mod = pytest.importorskip("torch")
    net_mod = pytest.importorskip("net")
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    with pytest.raises(ValueError, match=r"conv_block\.conv1\.weight"):
        export_onnx.infer_arch_from_state_dict({})
    with pytest.raises(FileNotFoundError):
        export_onnx.export_checkpoint(tmp_path / "missing.pth")

    model = _make_randomized_net(
        torch_mod, net_mod, num_filters=12, num_blocks=3
    )
    model.eval()
    assert export_onnx.infer_arch_from_state_dict(model.state_dict()) == (12, 3)
    pth_path = tmp_path / "ckpt_b3c12.pth"
    torch_mod.save(model.state_dict(), pth_path)

    export_onnx.main(["--pth", str(pth_path)])
    default_out = tmp_path / "ckpt_b3c12.onnx"
    assert default_out.exists()
    onnx.checker.check_model(onnx.load(str(default_out)))

    session = ort.InferenceSession(
        str(default_out), providers=["CPUExecutionProvider"]
    )
    rng = np.random.default_rng(202)
    for batch_size in (1, 5):
        x_np = rng.standard_normal(
            (
                batch_size,
                macros.INPUT_CHANNELS,
                macros.BOARD_SIZE,
                macros.BOARD_SIZE,
            )
        ).astype(np.float32)
        with torch_mod.no_grad():
            eager_out = [t.numpy() for t in model(torch_mod.from_numpy(x_np))]
        ort_out = session.run(None, {"state": x_np})
        assert len(ort_out) == 3
        for eager_arr, ort_arr in zip(eager_out, ort_out, strict=True):
            np.testing.assert_allclose(ort_arr, eager_arr, rtol=1e-4, atol=1e-4)

    custom_out = tmp_path / "custom" / "explicit.onnx"
    export_onnx.main(
        [
            "--pth",
            str(pth_path),
            "--out",
            str(custom_out),
            "--channels",
            "12",
            "--num-blocks",
            "3",
            "--opset",
            "17",
        ]
    )
    assert custom_out.exists()


def test_export_onnx_cli_infers_and_exports_net_v2(
    tmp_path: pathlib.Path,
) -> None:
    torch_mod = pytest.importorskip("torch")
    net_mod = pytest.importorskip("net")
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    torch_mod.manual_seed(31)
    model = net_mod.build_net("v2", macros.BOARD_SIZE, 12, 3)
    with torch_mod.no_grad():
        for mod in model.modules():
            if isinstance(mod, torch_mod.nn.BatchNorm2d):
                mod.weight.uniform_(0.5, 1.5)
                mod.bias.uniform_(-0.5, 0.5)
                mod.running_mean.uniform_(-1.0, 1.0)
                mod.running_var.uniform_(0.5, 2.0)
    model.eval()

    pth_path = tmp_path / "ckpt_v2_b3c12.pth"
    torch_mod.save(model.state_dict(), pth_path)

    export_onnx.main(["--pth", str(pth_path)])
    default_out = tmp_path / "ckpt_v2_b3c12.onnx"
    assert default_out.exists()
    onnx.checker.check_model(onnx.load(str(default_out)))

    session = ort.InferenceSession(
        str(default_out), providers=["CPUExecutionProvider"]
    )
    rng = np.random.default_rng(303)
    x_np = rng.standard_normal(
        (3, macros.INPUT_CHANNELS, macros.BOARD_SIZE, macros.BOARD_SIZE)
    ).astype(np.float32)
    with torch_mod.no_grad():
        eager_out = [t.numpy() for t in model(torch_mod.from_numpy(x_np))]
    ort_out = session.run(None, {"state": x_np})
    assert len(ort_out) == 3
    for eager_arr, ort_arr in zip(eager_out, ort_out, strict=True):
        np.testing.assert_allclose(ort_arr, eager_arr, rtol=1e-4, atol=1e-4)

    explicit_out = tmp_path / "explicit_v2.onnx"
    export_onnx.main(
        ["--pth", str(pth_path), "--out", str(explicit_out), "--arch", "v2"]
    )
    assert explicit_out.exists()
