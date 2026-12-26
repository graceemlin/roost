"""Unit tests for NetV2, build_net, infer_arch_spec, and export parity."""

import pathlib
from typing import Any

import numpy as np
import pytest

import generate_data
import macros
import train_net


def _randomize_bn(torch_mod: Any, model: Any) -> None:
    with torch_mod.no_grad():
        for mod in model.modules():
            if isinstance(mod, torch_mod.nn.BatchNorm2d):
                mod.weight.uniform_(0.5, 1.5)
                mod.bias.uniform_(-0.5, 0.5)
                mod.running_mean.uniform_(-1.0, 1.0)
                mod.running_var.uniform_(0.5, 2.0)


def _apply_d4_spatial(torch_mod: Any, tensor: Any, sym_idx: int) -> Any:
    out = torch_mod.rot90(tensor, k=sym_idx % 4, dims=[-2, -1])
    if sym_idx >= 4:
        out = torch_mod.flip(out, dims=[-1])
    return out


def test_net_v2_shapes_and_forward_with_aux() -> None:
    torch_mod = pytest.importorskip("torch")
    net_mod = pytest.importorskip("net")

    torch_mod.manual_seed(7)
    model = net_mod.NetV2(macros.BOARD_SIZE, num_filters=16, num_blocks=4)
    model.eval()
    assert isinstance(model.res_blocks[0], net_mod.ResBlock)
    assert isinstance(model.res_blocks[1], net_mod.ResBlockV2)
    assert isinstance(model.res_blocks[2], net_mod.ResBlock)
    assert isinstance(model.res_blocks[3], net_mod.ResBlockV2)
    assert model.conv_block.conv1.bias is None
    assert model.out_block.p_conv1.bias is None
    assert model.out_block.v_conv1.bias is None
    assert model.out_block.s_conv1.bias is None

    own_calls = 0

    def _count_own(*unused_args: Any) -> None:
        nonlocal own_calls
        del unused_args
        own_calls += 1

    handle = model.out_block.own_conv.register_forward_hook(_count_own)
    try:
        x = torch_mod.randn((3, macros.INPUT_CHANNELS, 9, 9))
        with torch_mod.no_grad():
            pol, win, score = model(x)
            assert own_calls == 0
            pol_a, win_a, score_a, own = model.forward_with_aux(x)
            assert own_calls == 1
    finally:
        handle.remove()

    assert pol.shape == (3, macros.NUM_ACTIONS)
    assert win.shape == (3, 1)
    assert score.shape == (3, 1)
    assert own.shape == (3, 9, 9)
    assert float(win.abs().max().item()) <= 1.0
    assert float(own.abs().max().item()) <= 1.0
    assert torch_mod.allclose(pol, pol_a, atol=1e-6)
    assert torch_mod.allclose(win, win_a, atol=1e-6)
    assert torch_mod.allclose(score, score_a, atol=1e-6)


def test_out_block_v2_and_gpool_strict_d4_symmetry() -> None:
    torch_mod = pytest.importorskip("torch")
    net_mod = pytest.importorskip("net")

    torch_mod.manual_seed(11)
    out_block = net_mod.OutBlockV2(macros.BOARD_SIZE, num_filters=16)
    gpool = net_mod.GlobalPoolBiasBlock(num_filters=16, gpool_channels=8)
    _randomize_bn(torch_mod, out_block)
    _randomize_bn(torch_mod, gpool)
    out_block.eval()
    gpool.eval()

    x = torch_mod.randn((2, 16, 9, 9))
    with torch_mod.no_grad():
        pol0, win0, score0, own0 = out_block.forward_with_aux(x)
        bias0 = gpool(x)
        board_pol0 = pol0[:, : macros.NUM_BOARD_POINTS].reshape(-1, 9, 9)
        for sym_idx in range(8):
            x_sym = _apply_d4_spatial(torch_mod, x, sym_idx)
            pol_s, win_s, score_s, own_s = out_block.forward_with_aux(x_sym)
            board_pol_s = pol_s[:, : macros.NUM_BOARD_POINTS].reshape(-1, 9, 9)
            exp_pol = _apply_d4_spatial(torch_mod, board_pol0, sym_idx)
            exp_own = _apply_d4_spatial(torch_mod, own0, sym_idx)
            assert torch_mod.allclose(board_pol_s, exp_pol, atol=1e-5)
            assert torch_mod.allclose(
                pol_s[:, macros.NUM_BOARD_POINTS :],
                pol0[:, macros.NUM_BOARD_POINTS :],
                atol=1e-5,
            )
            assert torch_mod.allclose(win_s, win0, atol=1e-5)
            assert torch_mod.allclose(score_s, score0, atol=1e-5)
            assert torch_mod.allclose(own_s, exp_own, atol=1e-5)
            assert torch_mod.allclose(gpool(x_sym), bias0, atol=1e-5)


def test_build_net_infer_arch_spec_and_v1_keys_unchanged() -> None:
    pytest.importorskip("torch")
    net_mod = pytest.importorskip("net")

    m_v1 = net_mod.build_net("v1", macros.BOARD_SIZE, 12, 2)
    m_v2 = net_mod.build_net("v2", macros.BOARD_SIZE, 16, 3)
    assert isinstance(m_v1, net_mod.Net)
    assert isinstance(m_v2, net_mod.NetV2)
    assert net_mod.infer_arch_spec(m_v1.state_dict()) == ("v1", 12, 2)
    assert net_mod.infer_arch_spec(m_v2.state_dict()) == ("v2", 16, 3)

    v1_keys = set(m_v1.state_dict().keys())
    assert "conv_block.conv1.weight" in v1_keys
    assert "conv_block.conv1.bias" in v1_keys
    assert "out_block.p_fc1.weight" in v1_keys
    assert "out_block.p_board_conv.weight" not in v1_keys
    assert "out_block.own_conv.weight" not in v1_keys

    with pytest.raises(ValueError, match="Unknown architecture"):
        net_mod.build_net("v9", macros.BOARD_SIZE, 8, 1)
    with pytest.raises(ValueError, match=r"conv_block\.conv1\.weight"):
        net_mod.infer_arch_spec({})


def test_net_v2_torchscript_save_trace_parity(
    tmp_path: pathlib.Path,
) -> None:
    torch_mod = pytest.importorskip("torch")
    net_mod = pytest.importorskip("net")

    torch_mod.manual_seed(29)
    model = net_mod.NetV2(macros.BOARD_SIZE, num_filters=16, num_blocks=3)
    _randomize_bn(torch_mod, model)
    model.eval()

    prefix = str(tmp_path / "net_v2_")
    _, pt_path = train_net.save_trace(
        model, prefix, 0, device=torch_mod.device("cpu")
    )
    scripted = torch_mod.jit.load(pt_path, map_location="cpu")
    scripted.eval()

    rng = np.random.default_rng(73)
    for batch_size in (1, 4, 9):
        x_np = rng.standard_normal(
            (batch_size, macros.INPUT_CHANNELS, 9, 9)
        ).astype(np.float32)
        x_torch = torch_mod.from_numpy(x_np)
        with torch_mod.no_grad():
            eager_out = [t.numpy() for t in model(x_torch)]
            jit_out = [t.numpy() for t in scripted(x_torch)]
        assert len(jit_out) == 3
        for eager_arr, jit_arr in zip(eager_out, jit_out, strict=True):
            np.testing.assert_allclose(jit_arr, eager_arr, rtol=1e-4, atol=1e-4)


def test_net_v2_onnx_dynamic_batch_parity(
    tmp_path: pathlib.Path,
) -> None:
    torch_mod = pytest.importorskip("torch")
    net_mod = pytest.importorskip("net")
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    torch_mod.manual_seed(29)
    model = net_mod.NetV2(macros.BOARD_SIZE, num_filters=16, num_blocks=3)
    _randomize_bn(torch_mod, model)
    model.eval()

    onnx_path = str(tmp_path / "net_v2.onnx")
    train_net.save_onnx(model, onnx_path, device=torch_mod.device("cpu"))
    onnx.checker.check_model(onnx.load(onnx_path))

    session = ort.InferenceSession(
        onnx_path, providers=["CPUExecutionProvider"]
    )
    rng = np.random.default_rng(73)
    for batch_size in (1, 4, 9):
        x_np = rng.standard_normal(
            (batch_size, macros.INPUT_CHANNELS, 9, 9)
        ).astype(np.float32)
        x_torch = torch_mod.from_numpy(x_np)
        with torch_mod.no_grad():
            eager_out = [t.numpy() for t in model(x_torch)]
        ort_out = session.run(None, {"state": x_np})
        assert len(ort_out) == 3
        for eager_arr, ort_arr in zip(eager_out, ort_out, strict=True):
            np.testing.assert_allclose(ort_arr, eager_arr, rtol=1e-4, atol=1e-4)


def test_alpha_loss_masked_ownership_and_all_masked_out() -> None:
    torch_mod = pytest.importorskip("torch")
    net_mod = pytest.importorskip("net")

    loss_fn = net_mod.AlphaLoss(lambda_score=0.5, lambda_ownership=0.2)
    y_pol = torch_mod.zeros((3, macros.NUM_ACTIONS), dtype=torch_mod.float32)
    pol = torch_mod.full(
        (3, macros.NUM_ACTIONS),
        1.0 / macros.NUM_ACTIONS,
        dtype=torch_mod.float32,
    )
    y_val = torch_mod.zeros((3, 1), dtype=torch_mod.float32)
    val = torch_mod.zeros((3,), dtype=torch_mod.float32)
    y_sc = torch_mod.zeros((3, 1), dtype=torch_mod.float32)
    sc = torch_mod.zeros((3,), dtype=torch_mod.float32)

    base_loss = loss_fn(y_pol, pol, y_val, val, y_sc, sc)

    y_own = torch_mod.zeros((3, 9, 9), dtype=torch_mod.float32)
    y_own.requires_grad_(True)
    own = torch_mod.zeros((3, 9, 9), dtype=torch_mod.float32)
    own[0].fill_(1.0)
    own[1].fill_(-128.0)
    own[2].fill_(-1.0)

    # All-masked-out batch stays finite and matches base_loss with zero grad.
    all_false = torch_mod.tensor([False, False, False])
    masked_loss = loss_fn(
        y_pol,
        pol,
        y_val,
        val,
        y_sc,
        sc,
        y_ownership=y_own,
        ownership=own,
        ownership_mask=all_false,
    )
    assert torch_mod.isfinite(masked_loss)
    assert float(masked_loss.item()) == pytest.approx(
        float(base_loss.item()), abs=1e-6
    )
    masked_loss.backward()
    assert y_own.grad is not None
    assert float(y_own.grad.abs().max().item()) == 0.0

    # Partial mask averages only valid rows (row 0 and row 2, each MSE == 1.0).
    y_own2 = torch_mod.zeros((3, 9, 9), dtype=torch_mod.float32)
    partial_mask = torch_mod.tensor([True, False, True])
    partial_loss = loss_fn(
        y_pol,
        pol,
        y_val,
        val,
        y_sc,
        sc,
        y_ownership=y_own2,
        ownership=own,
        ownership_mask=partial_mask,
    )
    assert float(partial_loss.item()) == pytest.approx(
        float(base_loss.item()) + 0.2 * 1.0, abs=1e-6
    )

    with pytest.raises(ValueError, match="y_ownership"):
        loss_fn(y_pol, pol, y_val, val, y_sc, sc, y_ownership=y_own2)


def test_apply_batch_ownership_dihedral_matches_numpy_reference() -> None:
    torch_mod = pytest.importorskip("torch")
    base_own = np.zeros((9, 9), dtype=np.int8)
    base_own[0, 1] = 1
    base_own[2, 5] = -1
    base_own[7, 3] = 1

    batch_own = torch_mod.from_numpy(np.repeat(base_own[None], 8, axis=0))
    syms = torch_mod.arange(8, dtype=torch_mod.long)
    board_perms, _ = train_net._dihedral_tables(torch_mod.device("cpu"))
    aug_own = train_net.apply_batch_ownership_dihedral(
        batch_own, syms, board_perms
    )

    for sym_idx in range(8):
        ref = generate_data.apply_dihedral_ownership(base_own, sym_idx)
        np.testing.assert_array_equal(aug_own[sym_idx].numpy(), ref)


def test_lambda_ownership_validation_rejects_negative_and_non_finite(
    tmp_path: pathlib.Path,
) -> None:
    for bad in (-0.1, float("nan"), float("inf")):
        cfg = train_net.TrainConfig(
            data_dir=str(tmp_path),
            save_name=str(tmp_path / "m_"),
            lambda_ownership=bad,
        )
        with pytest.raises(ValueError, match="lambda_ownership"):
            train_net.start_train(cfg)
        with pytest.raises(SystemExit):
            train_net.main(
                [
                    "--data-dir",
                    str(tmp_path),
                    "--save-name",
                    str(tmp_path / "m_"),
                    f"--lambda-ownership={bad}",
                ]
            )


def test_start_train_net_v2_mixed_ownership_shards(
    tmp_path: pathlib.Path,
) -> None:
    torch_mod = pytest.importorskip("torch")
    net_mod = pytest.importorskip("net")

    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    # Shard 1: legacy shard without .own.npy.
    with (shard_dir / "gen_0001.npy").open("wb") as fout:
        for _ in range(6):
            np.save(fout, np.zeros((2, 9, 9, 9), dtype=np.float32))
            np.save(fout, np.full((2, 83), 1.0 / 83.0, dtype=np.float32))
            np.save(fout, np.ones((2,), dtype=np.float32))
            np.save(fout, np.zeros((2,), dtype=np.float32))

    # Shard 2: new shard with companion .own.npy.
    with (shard_dir / "gen_0002.npy").open("wb") as fout:
        for _ in range(6):
            np.save(fout, np.zeros((2, 9, 9, 9), dtype=np.float32))
            np.save(fout, np.full((2, 83), 1.0 / 83.0, dtype=np.float32))
            np.save(fout, np.full((2,), -1.0, dtype=np.float32))
            np.save(fout, np.zeros((2,), dtype=np.float32))
    with (shard_dir / "gen_0002.own.npy").open("wb") as own_fout:
        for _ in range(6):
            np.save(own_fout, np.ones((2, 9, 9), dtype=np.int8))

    save_prefix = str(tmp_path / "out" / "v2_")
    cfg = train_net.TrainConfig(
        data_dir=str(shard_dir),
        save_name=save_prefix,
        epochs=1,
        batch_size=4,
        train_split=0.5,
        samples_per_epoch=4,
        lr=1e-3,
        arch="v2",
        channels=8,
        num_blocks=2,
        log_dir=None,
        seed=13,
        augment=True,
    )
    train_net.start_train(cfg)

    pth_path = pathlib.Path(f"{save_prefix}0.pth")
    pt_path = pathlib.Path(f"{save_prefix}0.pt")
    assert pth_path.exists()
    assert pt_path.exists()
    state_dict = torch_mod.load(pth_path, map_location="cpu", weights_only=True)
    assert net_mod.infer_arch_spec(state_dict) == ("v2", 8, 2)

    parsed = train_net.build_arg_parser().parse_args(
        [
            "--data-dir",
            str(shard_dir),
            "--save-name",
            save_prefix,
            "--arch",
            "v2",
            "--lambda-ownership",
            "0.25",
        ]
    )
    assert parsed.arch == "v2"
    assert parsed.lambda_ownership == pytest.approx(0.25)
