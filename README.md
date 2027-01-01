# Roost (Environmental Go)

[![CI](https://github.com/graceemlin/roost/actions/workflows/ci.yml/badge.svg)](https://github.com/graceemlin/roost/actions/workflows/ci.yml)

>And soon that toil shall end,\
>Soon shalt thou find a summer home, and rest,\
>And scream among thy fellows; reeds shall bend,\
>Soon, o’er thy sheltered nest.\
>\- William Cullen Bryant

This fork of [Roost](https://github.com/jchiu342/roost) implements a 9×9 **Environmental Go** (Coupon Go) AlphaGo Zero engine in C++20 and PyTorch. It pairs dual win/score-margin residual networks (`Net` and KataGo-style `NetV2`) with GTP extensions, live terminal/browser play, and Combinatorial Game Theory (CGT) thermograph probing.

Elwyn Berlekamp devised Environmental Go by placing a descending stack of point-valued coupons ("an environment of simple gote") beside the board. Search and self-play can then estimate position temperatures and global or local thermographs directly.

---

## Quickstart

### Build and Test (Core + Python Suite)

```bash
# C++ core library, ASan/UBSan tests, and C++↔Python oracle (no LibTorch needed)
cmake -S cpp -B cpp/build-debug -DCMAKE_BUILD_TYPE=Debug
cmake --build cpp/build-debug --target core_unit_tests -j
ctest --test-dir cpp/build-debug -R core_unit_tests --output-on-failure

# Full Python suite (including 1,000-game C++↔Python differential fuzzer)
pytest -v tests/
```

For the full LibTorch or ONNX Runtime C++ engine build (`cpp/build-release/roost`), see [docs/building_and_gtp.md](docs/building_and_gtp.md).

### Play Live or Probe Temperatures

```bash
# Interactive browser Goban + clickable Coupon Stack Panel (C++ GTP engine):
python3 play_envgo.py --web \
  --engine-cmd "./cpp/build-release/roost gtp checkpoints/envgo_0.pt 400"

# Play immediately without building C++ (built-in Python MCTS fallback):
python3 play_envgo.py --playouts 60

# Probe a position's CGT thermograph (score-only MCTS):
python3 probe_temp.py \
  --engine-cmd "./cpp/build-release/roost gtp checkpoints/envgo_0.pt 250 --score-only" \
  --moves "B D4, W E5" --komi 7.5 --t-min 0 --t-max 15 --step 0.5

# Run the exact 9×9 endgame thermograph and C++ oracle verification suite:
python3 tools/eval_endgame.py --check --require-oracle --markdown
```

---

## Included Seeds and Headline Results

Two pretrained checkpoints trained from scratch on Kaggle 2× T4 GPUs are included in [`seeds/`](seeds/):

| Seed | Arch | Self-Play Games | Elo (`v1 Gen 0` = 0) | Quick Launch |
|---|---|---:|---:|---|
| [`seeds/seed_gen0062.pth`](seeds/seed_gen0062.pth) | `v2 6×64` (466K) | `28,240` (6.1 h) | `+1,794` | `SEED_GEN=62 scripts/rent_setup.sh -- --with-ownership --amp --fp16` |
| [`seeds/seed_gen0135.pth`](seeds/seed_gen0135.pth) | `v1 4×48` (192K) | `71,132` (10.5 h) | `+1,827` | `SEED_GEN=135 scripts/rent_setup.sh` |

* **Sample efficiency & throughput:** Fresh `NetV2 6×64` (with ownership targets, AMP, and FP16 self-play) averaged `5,516 games/hr` on 2× T4 and matched the `71,132`-game `v1 4×48` checkpoint within statistical noise (`43-1-52`, `-33` `[-102, +37]` across 96 paired games) in `2.5×` fewer games.
* **Exact CGT verification:** All 5 canonical 9×9 endgame positions pass bit-for-bit C++ `roost_oracle` parity and exact analytical CGT walls and mast means to `0.00` (run in [`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

---

## Documentation

| Guide | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | Environmental Go rules, 83-action space, 9-channel NN input spec, `Net`/`NetV2` heads, MCTS utility, and anti-collapse defaults |
| [docs/building_and_gtp.md](docs/building_and_gtp.md) | Full CMake build matrix (LibTorch CPU/CUDA, ONNX Runtime), GTP v2 command reference, `play_envgo.py`, and `probe_temp.py` CGT math and caveats |
| [docs/training.md](docs/training.md) | Manual 3-step pipeline, `tools/train_loop.py` flags and collapse guard, rented GPU / Docker setup, and chained Kaggle 12-hour sessions |
| [docs/benchmarks.md](docs/benchmarks.md) | Exact 9×9 endgame thermograph table and trace, multi-session Kaggle Elo ladders, opening-temperature probes, and reproduction commands |
| [kaggle/roost_train.ipynb](kaggle/roost_train.ipynb) | Ready-to-import Kaggle notebook for free chained 2× T4 training sessions |

---

## Code Style

C++20 code follows the [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html) (2-space indentation, `cpp/.clang-format`, `cpp/.clang-tidy`). Python code uses `ruff` and `mypy` (4-space indentation, 80-column limit, PEP 484 type annotations, Google-style docstrings; configured in `pyproject.toml` and `.editorconfig`).
