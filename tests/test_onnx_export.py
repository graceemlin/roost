"""Tests for ONNX model export and eager/TorchScript/ORT parity."""

import pathlib
from typing import Any

import numpy as np
import pytest

import macros
from tests import helpers
import train_net

export_onnx: Any = helpers.load_tool_module("export_onnx")


def _make_randomized_net(
    torch_mod: Any,
    net_mod: Any,
    num_filters: int,
    num_blocks: int,
    *,
    arch: str = "v1",
    seed: int = 23,
) -> Any:
    torch_mod.manual_seed(seed)
    model = net_mod.build_net(arch, macros.BOARD_SIZE, num_filters, num_blocks)
    # Randomize BatchNorm parameters and running stats so eval-mode parity
    # checks non-trivial scaling and shifting.
    helpers.randomize_batch_norm(torch_mod, model)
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


@pytest.mark.parametrize(
    ("arch", "seed", "rng_seed", "explicit_rel", "extra_flags"),
    [
        (
            "v1",
            23,
            202,
            "custom/explicit.onnx",
            ["--channels", "12", "--num-blocks", "3", "--opset", "17"],
        ),
        ("v2", 31, 303, "explicit_v2.onnx", ["--arch", "v2"]),
    ],
)
def test_export_onnx_cli_infers_arch_and_matches_ort(
    tmp_path: pathlib.Path,
    arch: str,
    seed: int,
    rng_seed: int,
    explicit_rel: str,
    extra_flags: list[str],
) -> None:
    torch_mod = pytest.importorskip("torch")
    net_mod = pytest.importorskip("net")
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    with pytest.raises(ValueError, match=r"conv_block\.conv1\.weight"):
        net_mod.infer_arch_spec({})
    with pytest.raises(FileNotFoundError):
        export_onnx.export_checkpoint(tmp_path / "missing.pth")

    model = _make_randomized_net(
        torch_mod, net_mod, num_filters=12, num_blocks=3, arch=arch, seed=seed
    )
    model.eval()
    assert net_mod.infer_arch_spec(model.state_dict()) == (arch, 12, 3)
    pth_path = tmp_path / f"ckpt_{arch}_b3c12.pth"
    torch_mod.save(model.state_dict(), pth_path)

    export_onnx.main(["--pth", str(pth_path)])
    default_out = tmp_path / f"ckpt_{arch}_b3c12.onnx"
    assert default_out.exists()
    onnx.checker.check_model(onnx.load(str(default_out)))

    session = ort.InferenceSession(
        str(default_out), providers=["CPUExecutionProvider"]
    )
    rng = np.random.default_rng(rng_seed)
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

    explicit_out = tmp_path / explicit_rel
    export_onnx.main(
        ["--pth", str(pth_path), "--out", str(explicit_out), *extra_flags]
    )
    assert explicit_out.exists()
