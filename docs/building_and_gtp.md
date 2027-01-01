# Building, Testing, GTP, and Thermograph Probing

This document covers C++ and Python builds, the GTP v2 interface, live play (`play_envgo.py`), and CGT temperature probing (`probe_temp.py`).

---

## Building and Testing

### C++ Core Build and ASan/UBSan Tests (No LibTorch Required)

[`cpp/CMakeLists.txt`](../cpp/CMakeLists.txt) separates the Torch-free core library (`roost_core`), GTest suite (`core_unit_tests`), and cross-language differential oracle (`roost_oracle`) from the optional LibTorch targets:

```bash
cmake -S cpp -B cpp/build-debug -DCMAKE_BUILD_TYPE=Debug
cmake --build cpp/build-debug --target core_unit_tests -j
ctest --test-dir cpp/build-debug -R core_unit_tests --output-on-failure
```

### Full C++ Engine Build (With LibTorch)

When LibTorch is installed, pass `-DCMAKE_PREFIX_PATH` to build the `roost` self-play/GTP executable and `nn_unit_tests`. For CPU-only LibTorch builds, also pass `-DCMAKE_CXX_FLAGS=-DUSE_CPU_ONLY` because `NNEvaluator.h` prefers CUDA at run time:

```bash
cmake -S cpp -B cpp/build-release -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/path/to/libtorch
cmake --build cpp/build-release -j
```

### Optional ONNX Runtime Backend

* Pass `-DROOST_ENABLE_ONNXRUNTIME=ON -DROOST_ONNXRUNTIME_ROOT=<dir>` to `cmake` for a manual build.
* Or run `scripts/rent_setup.sh --onnxruntime --build-only` (or set `ROOST_ONNXRUNTIME=1` with `--build-only`) to install ONNX Runtime and build.
* [`scripts/rent_setup.sh`](../scripts/rent_setup.sh) exits with code `2` if `--onnxruntime` lacks `--build-only`, because [`tools/train_loop.py`](../tools/train_loop.py) passes only `.pt` models.
* Convert any saved `.pth` checkpoint to `.onnx` with `python3 tools/export_onnx.py --pth checkpoints/envgo_0.pth`, then pass the `.onnx` file to `roost gtp` or `roost test_strength`.

### Python Test Suite

After building `roost_oracle` (built automatically with `core_unit_tests`), run the full Python suite, which includes a 1,000-game C++↔Python differential fuzzer:

```bash
pytest -v tests/
```

---

## GTP v2 Interface

Launch the C++ GTP engine with:

```bash
./cpp/build-release/roost gtp <model.pt|.onnx> <playouts> \
  [--c-score <float>] [--score-only] [--fp16] \
  [--threads <1..64>] [--symmetry <none|random|average>]
```

Supported GTP commands:

* `komi <float>` — Set komi (replaying compatible history if present).
* `set_coupons <top> <step> <count>` — Configure the descending coupon stack.
* `set_playouts <N>` — Set the MCTS playout count (`N >= 1`).
* `show_coupons` — Print `top <T> step <delta> remaining <N> diff <coupon_score_diff>`.
* `showboard` — Render the 9×9 ASCII Goban (with last-move `(X)`/`(O)` marker), live coupon stack, coupon score diff, and evaluation panel.
* `play <b|w> <coord|pass|coupon|resign>` — Play a board move, pass, coupon, or resignation.
* `genmove <b|w>` — Search and play the best move (returning `= COUPON` when taking a coupon).
* `undo` — Revert the last move and restore the prior board and coupon state.
* `eval_state` — Run a non-mutating search returning `= winrate <wr> score_mean <pts> best_move <MOVE>`.
* `final_score` — Return the exact signed score (`= B+3.5`, `= W+1.5`, `= 0`, or `B+R`/`W+R` on resignation).
* Standard GTP v2 commands: `protocol_version`, `name`, `version`, `clear_board`, `boardsize 9`, `list_commands`, `known_command`, `kgs-chat`, `quit`.

---

## Playing Live Against Roost (`play_envgo.py`)

[`play_envgo.py`](../play_envgo.py) renders a live 9×9 board and updating **Coupon Stack Panel** (top coupon card, upcoming stack values, Black/White coupon totals, coupon diff, winrate gauge, and move history). It drives either the compiled C++ GTP engine (`--engine-cmd`) or the built-in Python MCTS fallback:

```bash
# Live terminal board + coupon stack panel (C++ GTP engine):
python3 play_envgo.py \
  --engine-cmd "./cpp/build-release/roost gtp checkpoints/envgo_0.pt 400" \
  --komi 7.5 --top-coupon 12 --coupon-step 0.5 --num-coupons 24

# Local interactive browser Goban + clickable Coupon Stack Panel (--web):
python3 play_envgo.py --web \
  --engine-cmd "./cpp/build-release/roost gtp checkpoints/envgo_0.pt 400"

# Omit --engine-cmd to play immediately with the built-in Python MCTS fallback:
python3 play_envgo.py --playouts 60
```

Pass `--threads <1..64>` to `play_envgo.py` or `probe_temp.py` to forward `--threads` to `roost gtp`.

---

## Probing Temperature and Thermograph Walls (`probe_temp.py`)

[`probe_temp.py`](../probe_temp.py) sweeps or binary-searches the starting full-stack height `T` (step `delta`, default `0.5`, and `n = round(T / delta)` coupons) and subtracts the exact discrete alternating-sum stack baseline $B(T, \delta, n)$ ($T/2$ for even stack parity, $(T + \delta)/2$ for odd stack parity):

* Left wall (Black to move): $L(T) = \text{score}_B(T) - B(T, \delta, n)$
* Right wall (White to move): $R(T) = \text{score}_W(T) + B(T, \delta, n)$

Temperature estimates use two definitions:

* **Switch-point temperature:** $\min(T_B, T_W)$. This avoids upward bias on single-sente positions where one player has a score-tied sente move above $T^*$.
* **`wall_temperature` (full sweeps):** Consecutive-pair averaged convergence where $L(T)$ and $R(T)$ meet. This handles double-sente and symmetric canceling positions where both players have score-tied moves above $T^*$.

### CGT Caveats

* `score()` includes `-komi`, so $L(T)$ and $R(T)$ describe the global thermograph of $G - \text{komi}$. To measure an isolated local thermograph, construct a position with only that local subgame active.
* `mean_value` equals the CGT mean only when $T_{\max} \ge T^*$.
* Pass `--score-only` to `./roost gtp` so MCTS maximizes expected score instead of winrate.
* A finite coupon step $\delta$ adds $O(\delta)$ staircase discretization below the mast and $O(\delta)$ alternating wall oscillation above the mast for non-grid temperatures. Pair-averaging in `wall_temperature` and $\frac{1}{2}(L(T) + R(T))$ in `mean_value` cancel that oscillation.
* `--binary-search` assumes monotonicity in `T`.
* Classical loop-free thermography is approximate in positions with active ko.

### Example Commands

```bash
# Full thermograph sweep across T in [0, 15] with step 0.5 (score-only MCTS):
python3 probe_temp.py \
  --engine-cmd "./cpp/build-release/roost gtp checkpoints/envgo_0.pt 250 --score-only" \
  --moves "B D4, W E5" \
  --komi 7.5 \
  --t-min 0 --t-max 15 --step 0.5

# Fast binary search for Black and White switch temperatures (JSON output):
python3 probe_temp.py \
  --engine-cmd "./cpp/build-release/roost gtp checkpoints/envgo_0.pt 250 --score-only" \
  --moves "B D4, W E5" \
  --komi 7.5 \
  --binary-search --json
```

---

See also: [Architecture and Rules](architecture.md) · [Training Guide](training.md) · [Benchmarks and Elo History](benchmarks.md)
