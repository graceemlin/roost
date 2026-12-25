"""Unit tests for Net2Net function-preserving ResNet expansion."""

import importlib.util
import pathlib
import sys

import pytest

import macros

_SPEC = importlib.util.spec_from_file_location(
    "train_loop",
    pathlib.Path(__file__).resolve().parents[1] / "tools" / "train_loop.py",
)
assert _SPEC is not None and _SPEC.loader is not None
train_loop = importlib.util.module_from_spec(_SPEC)
sys.modules["train_loop"] = train_loop
_SPEC.loader.exec_module(train_loop)


@pytest.mark.parametrize(
    ("new_channels", "new_blocks"),
    [
        (64, 6),
        (64, 4),
        (48, 6),
    ],
)
def test_net2net_expansion_preserves_step0_outputs_and_trains(
    tmp_path: pathlib.Path,
    new_channels: int,
    new_blocks: int,
) -> None:
    torch = pytest.importorskip("torch")
    net_mod = pytest.importorskip("net")

    torch.manual_seed(17)
    old_model = net_mod.Net(macros.BOARD_SIZE, num_filters=48, num_blocks=4)
    # Randomize all BatchNorm parameters and running stats so missing copies
    # cannot hide behind default 1/0 values.
    with torch.no_grad():
        for mod in old_model.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.weight.uniform_(0.5, 1.5)
                mod.bias.uniform_(-0.5, 0.5)
                mod.running_mean.uniform_(-1.0, 1.0)
                mod.running_var.uniform_(0.5, 2.0)
    old_model.eval()

    old_pth = tmp_path / "old_4x48.pth"
    torch.save(old_model.state_dict(), old_pth)

    out_pth = tmp_path / f"new_{new_blocks}x{new_channels}.pth"
    out_pt = tmp_path / f"new_{new_blocks}x{new_channels}.pt"
    train_loop.expand_checkpoint_net2net(
        old_pth=old_pth,
        out_pth=out_pth,
        out_pt=out_pt,
        old_channels=48,
        old_blocks=4,
        new_channels=new_channels,
        new_blocks=new_blocks,
        seed=123,
    )

    new_model = net_mod.Net(
        macros.BOARD_SIZE, num_filters=new_channels, num_blocks=new_blocks
    )
    new_model.load_state_dict(
        torch.load(out_pth, map_location="cpu", weights_only=True)
    )
    new_model.eval()
    scripted = torch.jit.load(str(out_pt), map_location="cpu")
    scripted.eval()

    test_in = torch.randn(
        (3, macros.INPUT_CHANNELS, macros.BOARD_SIZE, macros.BOARD_SIZE),
        dtype=torch.float32,
    )
    with torch.no_grad():
        old_pol, old_win, old_score = old_model(test_in)
        new_pol, new_win, new_score = new_model(test_in)
        jit_pol, jit_win, jit_score = scripted(test_in)

    assert torch.allclose(old_pol, new_pol, atol=1e-5)
    assert torch.allclose(old_win, new_win, atol=1e-5)
    assert torch.allclose(old_score, new_score, atol=1e-5)
    assert torch.allclose(old_pol, jit_pol, atol=1e-5)
    assert torch.allclose(old_win, jit_win, atol=1e-5)
    assert torch.allclose(old_score, jit_score, atol=1e-5)

    # Confirm gradients reach added blocks and wider head layers on step 1.
    new_model.train()
    pol, win, score = new_model(test_in)
    loss = pol.sum() + win.sum() + score.sum()
    loss.backward()
    if new_blocks > 4:
        bn2_grad = new_model.res_blocks[-1].bn2.weight.grad
        assert bn2_grad is not None
        assert float(bn2_grad.abs().sum().item()) > 0.0
    if new_channels > 48:
        fc2_grad = new_model.out_block.v_fc2.weight.grad
        assert fc2_grad is not None
        assert float(fc2_grad[:, 48:].abs().sum().item()) > 0.0
