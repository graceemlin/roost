# Roost (Environmental Go)

[![CI](https://github.com/graceemlin/roost/actions/workflows/ci.yml/badge.svg)](https://github.com/graceemlin/roost/actions/workflows/ci.yml)

>And soon that toil shall end,\
>Soon shalt thou find a summer home, and rest,\
>And scream among thy fellows; reeds shall bend,\
>Soon, o’er thy sheltered nest.\
>\- William Cullen Bryant

This fork of [Roost](https://github.com/jchiu342/roost) implements a 9×9 **Environmental Go** (Coupon Go) AlphaGo Zero engine in C++20 and PyTorch, with dual win/score-margin heads, GTP extensions, and Combinatorial Game Theory (CGT) temperature / thermograph probing.

Elwyn Berlekamp devised Environmental Go by adding a descending stack of point-valued coupons ("an environment of simple gote") beside the board. Self-play and search can then estimate position temperatures and global or isolated local thermographs directly.

---

## Environmental Go Rules & Representation

* **Standard 9×9 Go rules (Chinese area scoring):** No 4-stone chain ban applies. Simple ko applies to board plays.
* **Parameterized Arithmetic Coupon Stack:** Configured with `CouponConfig{top_coupon, coupon_step, num_coupons}` (with `0 <= num_coupons <= 64`, default `coupon_step = 0.5`).
* **83-Action Policy Space:**
  * `0..80`: Board intersections (`row * 9 + col`)
  * `81`: `PASS` (SGF `;B[]` / `;W[]`, GTP `PASS`)
  * `82`: `COUPON` (SGF `;B[zz]` / `;W[zz]`, GTP `COUPON`)
  * `83`: `RESIGN` (outside policy vector)
* **Coupon & Pass Semantics:**
  * `COUPON` is legal whenever `remaining_coupons > 0`. Playing `COUPON` adds `+top_coupon` (Black) or `-top_coupon` (White) to `coupon_score_diff`, decrements `top_coupon` by `coupon_step` (clamped at `0.0`), decrements `remaining_coupons` by `1`, resets consecutive passes to `0`, shifts board history, and lifts simple ko.
  * When `remaining_coupons > 0 && top_coupon > 0`, `PASS` is disallowed (taking a positive coupon strictly dominates passing and prevents pass-pass loops). When the stack is exhausted (or `top_coupon == 0`), `PASS` is legal and two consecutive passes end the game.
* **Exact Scoring:** `score() = area_score_diff + coupon_score_diff - komi` (Black perspective).

---

## Dual-Head Neural Network & MCTS Utility

* **9-Channel Spatial Input Tensor `[batch, 9, 9, 9]` (`float32`):** Identically encoded in C++ (`EncodeFeatures` in `cpp/src/include/player/Evaluator.h`, batched by `NNEvaluator.h`) and Python (`nn_player.get_nn_input`):
  1. `ch 0`: Current player stones at `t`
  2. `ch 1`: Opponent stones at `t`
  3. `ch 2`: Current player stones at `t - 1`
  4. `ch 3`: Opponent stones at `t - 1`
  5. `ch 4`: Turn color (`1.0` Black, `0.0` White)
  6. `ch 5`: `top_coupon / 15.0` if `remaining_coupons > 0`, else `0.0`
  7. `ch 6`: `coupon_step / 15.0` if `remaining_coupons > 0`, else `0.0`
  8. `ch 7`: `1.0` if `remaining_coupons > 0`, else `0.0`
  9. `ch 8`: `clip((coupon_score_diff - komi) / 20.0, -3.0, 3.0)` (Black perspective)
* **Outputs (`net.Net`, exported as a 3-tuple with `torch.jit.script`):**
  * `policy_logits`: `[batch, 83]`
  * `win_value`: `[batch, 1]` (`tanh` in `[-1, 1]`, Black perspective)
  * `score_mean`: `[batch, 1]` linear prediction of normalized remaining score from Black's perspective. It equals `(final_score - (coupon_score_diff - komi)) / 20.0`, or `(final_area_diff + future_coupon_diff) / 20.0`. Removing the realized off-board offset `coupon_score_diff - komi` prevents `komi` and past coupons from confounding training targets.
* **Dual-Utility & Score-Only MCTS (`MCTSPlayer`):** Reconstructs total score `score_mean * 20.0 + (coupon_score_diff - komi)`, backs up `win_value` and `total_score` running means separately, and evaluates KataGo-style utility during PUCT selection and visit tie-breaking:
  $$U = v_{\text{win}} + c_{\text{score}} \tanh\!\left(\frac{s_{\text{total}}}{20}\right)$$
  Here `c_score` is configurable (default `0.15`; `0.0` uses pure win/loss AlphaZero backup), with a sign flip for White. For CGT thermograph probing, `score_only` (`--score-only` in GTP) uses $U = s_{\text{total}} / 20$ and ignores `win_value`. For a fixed evaluator, this keeps PUCT selection invariant to constant `komi` shifts. A trained neural network still sees `coupon_score_diff - komi` on channel 8.

---

## Building & Testing

### C++ Core Build & ASan/UBSan Tests (No LibTorch Required)

`cpp/CMakeLists.txt` separates the Torch-free core library (`roost_core`), GTest suite (`core_unit_tests`), and cross-language differential oracle (`roost_oracle`) from the optional LibTorch targets:

```bash
cmake -S cpp -B cpp/build-debug -DCMAKE_BUILD_TYPE=Debug
cmake --build cpp/build-debug --target core_unit_tests -j
ctest --test-dir cpp/build-debug -R core_unit_tests --output-on-failure
```

### Full C++ Engine Build (With LibTorch)

When LibTorch is installed, pass `-DCMAKE_PREFIX_PATH` to also build the `roost` self-play/GTP executable and `nn_unit_tests` (for CPU-only LibTorch builds, also pass `-DCMAKE_CXX_FLAGS=-DUSE_CPU_ONLY`, as `NNEvaluator.h` defaults to CUDA):

```bash
cmake -S cpp -B cpp/build-release -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/path/to/libtorch
cmake --build cpp/build-release -j
```

Optional ONNX Runtime backend:

* Pass `-DROOST_ENABLE_ONNXRUNTIME=ON -DROOST_ONNXRUNTIME_ROOT=<dir>` to `cmake` for a manual build.
* Run `scripts/rent_setup.sh --onnxruntime --build-only` (or set `ROOST_ONNXRUNTIME=1` with `--build-only`) to install ONNX Runtime and build.
* `scripts/rent_setup.sh` exits with code `2` if `--onnxruntime` lacks `--build-only`, because `tools/train_loop.py` passes only `.pt` models.
* Pass a `.onnx` file to `roost gtp` or `roost test_strength` after an ONNX Runtime build.

### Python Test Suite (Including 1,000-Game C++↔Python Differential Fuzzer)

After building `roost_oracle` (built automatically with `core_unit_tests`), run the full Python suite:

```bash
pytest -v tests/
```

---

## Self-Play, Dataset Generation, & Training Pipeline

1. **C++ Self-Play (writes Environmental Go SGF with `KM`, `CT`, `CD`, `CN`, `;B[zz]`/`;W[zz]`, `C[...]`, and exact `RE[B+X.X]`/`RE[W+X.X]`/`RE[0]`):**
   ```bash
   ./cpp/build-release/roost generate_data model.pt 1000 32 250 sgf_dir
   # Or with Playout Cap Randomization:
   ./cpp/build-release/roost generate_data_pcr model.pt 1000 104 100 600 sgf_dir
   # Optional flags: --no-randomize (fixed default komi/coupons),
   # --min-pass-stones <N> (suppress early PASS during self-play; default 32, 0 disables),
   # and --fp16 (FP16 GPU inference).
   ```

2. **Convert SGF Logs to 4-Tuple Training Shards with 8-Fold Dihedral Augmentation:**
   ```bash
   python3 generate_data.py read_from_sgf sgf_dir shards/train.npy \
     --min-playouts 600
   ```
   All 9 spatial planes and policy indices `0..80` are transformed across the 8 dihedral symmetries while `PASS` (`81`) and `COUPON` (`82`) remain strictly invariant. Pass `--with-ownership` to also write aligned companion `.own.npy` Tromp-Taylor ownership maps; the 4-tuple `.npy` shard format stays unchanged.

3. **Train Dual-Head ResNet & Export 3-Tuple TorchScript `.pt`:**
   ```bash
   python3 train_net.py \
     --data-dir shards \
     --save-name checkpoints/envgo_ \
     --epochs 75 \
     --batch-size 256 \
     --lambda-score 0.5
   ```
   Pass `--checkpoint checkpoints/envgo_0.pth` to resume from an existing checkpoint. Optional flags include `--arch v2` (KataGo-style `NetV2` with global pooling, D4-equivariant policy head, and training-only ownership head), `--amp`, `--weight-decay`, `--max-grad-norm` (default `50.0`, `0` disables clipping), and `--export-onnx`. Convert any saved `.pth` checkpoint to `.onnx` with `python3 tools/export_onnx.py --pth checkpoints/envgo_0.pth`.

### Continuous Self-Play Training Loop (`tools/train_loop.py`)

`tools/train_loop.py` chains steps 1–3 into a resumable, indefinite
generation loop. Each generation it runs PCR self-play, writes an atomic
shard, audits health (Black win rate, pass/coupon prior mass), trains on a
sliding replay window, and promotes the best-validation epoch to
`checkpoints/<prefix>_genNNNN.pt`, `<prefix>_latest.pt`, and `envgo_0.pt`.
State lives in `<run-dir>/state.json`, so re-running the same command resumes.

```bash
python3 tools/train_loop.py --run-dir runs/gpu \
  --games-scale 4 --selfplay-procs 2
```

Key flags: `--games-scale` (games per generation and samples per epoch),
`--selfplay-procs` (parallel `generate_data_pcr` processes, to keep a GPU fed),
`--threads` (per process; must exceed `96` to fill batches of 96 without the
10 ms flush wait; rejected when `<= 96`),
`--arch` (`v1` default or `v2`), `--channels` / `--num-blocks` (ResNet
width/depth, default `48`/`4`; changing them on a resumed run warm-starts the
new network before continuing self-play, keeping `lr >= 2.5e-4` for 30
generations), `--amp`, `--fp16`, `--weight-decay`, `--with-ownership`,
`--max-gens` / `--max-hours` (0 = run forever), and `--no-promote-envgo`.

**Collapse guard.** If the self-play Black win rate stays outside
`[--collapse-min-bwin, 1 − --collapse-min-bwin]` (default 0.08) for
`--collapse-patience` consecutive generations (default 6; 0 disables), the loop
rolls `<prefix>_latest.pt/.pth` back to the last milestone checkpoint before
the drift began, quarantines shards from the collapsed streak out of the replay
window, records the event in `state.json`, and exits with code 3. Restarting
refuses to continue until you pass `--clear-collapse`, so a collapsed run
cannot silently burn compute.

To limit premature-pass collapse, self-play and GTP search apply these defaults:

* Add dynamic score utility `0.3 · tanh((score − root_score) / 10)` so moves keep a score gradient in decided games.
* Anchor FPU to `max(raw NN, running mean)` with root reduction `0.1` (instead of `0.2`) to explore siblings across turn-flip jumps.
* Score an unvisited game-ending pass reply directly from the terminal score.
* Pass `--skip-after-pass` to `generate_data.py` from `tools/train_loop.py` so `passes >= 1` targets do not leak `PASS` priors into `passes == 0` positions.

### Training on a Rented GPU

Fresh runs initialize a 4×48 network at Gen 0 automatically. Two seeds are included: `seeds/seed_gen0062.pth` (`v2 6×64`, `+1,794` Elo, 28,240 games — run `SEED_GEN=62 scripts/rent_setup.sh -- --with-ownership --amp --fp16`) and `seeds/seed_gen0135.pth` (`v1 4×48`, `+1,827` Elo, 71,132 games — run `SEED_GEN=135 scripts/rent_setup.sh`). You can also pass `--init-pth` and `--init-gen` directly to `tools/train_loop.py`. On a rented Linux GPU machine with a PyTorch **devel** CUDA image (the CUDA toolkit / `nvcc` is needed to build the engine against CUDA LibTorch):

```bash
git clone https://github.com/graceemlin/roost && cd roost
scripts/rent_setup.sh            # deps, CUDA engine build, ctest, train in tmux
tmux attach -t roost             # watch; Ctrl-b d to detach
tail -f runs/gpu/train.log
```

`scripts/rent_setup.sh` is idempotent (re-run it to resume after a reboot),
falls back to a CPU build when no GPU is present (`--cpu-only` forces it), and
forwards anything after `--` to `train_loop.py`. A `Dockerfile` wraps the
same flow: `docker build -t roost-train . && docker run --gpus all -v
$PWD/runs:/roost/runs -v $PWD/checkpoints:/roost/checkpoints roost-train`.
Copy `checkpoints/gpu_latest.pth` back to continue training elsewhere.

### Free Training on Kaggle (Chained 12-Hour Sessions)

[`kaggle/roost_train.ipynb`](kaggle/roost_train.ipynb) contains the full
Kaggle import, settings, and commit steps. It runs `tools/kaggle_session.py`,
which restores the newest `roost_state.tar.gz` under `/kaggle/input`. With no
input attached, a run starts fresh from random Gen 0 weights. To bootstrap a
fresh `v2 6×64` run without an input tarball, add
`--init-pth seeds/seed_gen0062.pth --init-gen 62` to `TRAIN_ARGS` (or use
`seeds/seed_gen0135.pth` with `--init-gen 135` and omit the `v2` flags for
`v1 4×48`). Training uses a soft limit (`--hours`, default `10.5`)
and a hard stop (`--hard-hours`, default `11.3`). The notebook sets
`HARD_HOURS = 11.2` because clone and build run before the `kaggle_session.py`
clock starts. During a run, `kaggle_session.py` mirrors `gpu_latest.pt/.pth`
after each completed generation. It packages state, metrics, recent shards
(`--keep-shards`, default `24`), and latest weights into `/kaggle/working`
periodically (`--package-interval-mins`, default `45`), on `SIGTERM`, and on
exit.

---

## GTP Extensions & Temperature / Thermograph Probing

The C++ GTP v2 interface (`./roost gtp <model.pt|.onnx> <playouts> [--c-score <float>] [--score-only] [--fp16] [--threads <1..64>] [--symmetry <none|random|average>]`) supports:

* `komi <float>` — Set komi (replaying compatible history if present).
* `set_coupons <top> <step> <count>` — Configure the descending coupon stack.
* `set_playouts <N>` — Set the MCTS playout count (`N >= 1`).
* `show_coupons` — Print `top <T> step <delta> remaining <N> diff <coupon_score_diff>`.
* `showboard` — Render the 9×9 ASCII Goban (with last-move `(X)`/`(O)` marker) alongside a live Environmental Go coupon stack, coupon score diff, and engine evaluation panel.
* `play <b|w> <coord|pass|coupon|resign>` — Play a board move, pass, coupon, or resignation.
* `genmove <b|w>` — Search and play the best move (returning `= COUPON` when taking a coupon).
* `undo` — Revert the last move and restore the previous board and coupon state.
* `eval_state` — Non-mutating search reporting `= winrate <wr> score_mean <pts> best_move <MOVE>`.
* `final_score` — Exact signed score (`= B+3.5`, `= W+1.5`, `= 0`, or `B+R`/`W+R` on resignation).
* `protocol_version`, `name`, `version`, `clear_board`, `boardsize 9`, `list_commands`, `known_command`, `kgs-chat`, `quit`.

### Playing Live Against Roost (`play_envgo.py`)

`play_envgo.py` provides a live 9×9 board display paired with an updating **Coupon Stack Panel** (top coupon card, upcoming stack values, Black/White coupon totals, coupon diff, winrate gauge, and move history), supporting either the compiled C++ GTP engine (`--engine-cmd`) or the built-in Python MCTS fallback:

```bash
# Live terminal board + coupon stack panel (drives C++ GTP engine):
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

### Probing Position Temperature & Thermograph Walls (`probe_temp.py`)

`probe_temp.py` sweeps or binary-searches the starting full-stack height `T` (with fine step `delta`, default `0.5`, and `n = round(T / delta)` coupons) for the whole board position and subtracts the exact discrete alternating-sum stack baseline $B(T, \delta, n)$ ($T/2$ for even stack parity, $(T + \delta)/2$ for odd stack parity):

* Left wall (Black to move): $L(T) = \text{score}_B(T) - B(T, \delta, n)$
* Right wall (White to move): $R(T) = \text{score}_W(T) + B(T, \delta, n)$

Temperature estimates use two definitions:

* **Switch-point temperature:** $\min(T_B, T_W)$. This avoids upward bias on single-sente positions where one player has a score-tied sente move above $T^*$.
* **`wall_temperature` (full sweeps):** Consecutive-pair averaged convergence where $L(T)$ and $R(T)$ meet. This covers double-sente and symmetric canceling positions where both players have score-tied moves above $T^*$.

**CGT caveats:**

* `score()` includes `-komi`, so $L(T)$ and $R(T)$ describe the global thermograph of $G - \text{komi}$. To measure an isolated local thermograph, build a position with only that local subgame active.
* `mean_value` equals the CGT mean only when $T_{\max} \ge T^*$.
* Pass `--score-only` to `./roost gtp` so MCTS maximizes expected score instead of winrate.
* A finite coupon step $\delta$ adds $O(\delta)$ staircase discretization below the mast and $O(\delta)$ alternating wall oscillation above the mast for non-grid temperatures. Pair-averaging in `wall_temperature` and $\frac{1}{2}(L(T) + R(T))$ in `mean_value` cancel that oscillation.
* `--binary-search` assumes monotonicity in `T`.
* Classical loop-free thermography is approximate in positions with active ko.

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

## Verification & Sample Endgame Thermograph Results

Every push and pull request runs the full check suite in [`.github/workflows/ci.yml`](.github/workflows/ci.yml). Run the exact 9×9 endgame thermograph suite with:

```bash
python3 tools/eval_endgame.py --check --require-oracle --markdown
```

Pass `--checkpoint <model.pth>` to `tools/eval_endgame.py` to probe with a saved `.pth` network instead of the default heuristic. `roost test_strength` also accepts `--output-dir <dir>` and `--symmetry <none|random|average>`; `tools/eval_elo.py` passes `--output-dir` automatically to isolate temporary match SGFs.

Each benchmark position starts legally from an empty 9×9 board. It matches C++ `roost_oracle` bit-for-bit on board, legal actions, exact score, and all 729 NN input floats. `probe_temp.sweep_thermograph` probes each position at step `0.5` with an exact memoized minimax solver on `game.Game`. It also probes with deterministic score-only MCTS (`PythonMctsProbeClient`, 160 playouts, generic area + stack-baseline leaf heuristic, no position-specific priors):

| Position (9x9) | CGT Form | Exact `T*` / `m*` | Exact Probe `T_wall` / `m` | `L(0)` / `R(0)` | Score-Only MCTS `T_wall` (160p) | C++ Oracle |
|---|---|---:|---:|---:|---:|:---:|
| Settled Board | `0` (pure number) | `0.0` / `+0.0` | `0.00` / `+0.00` | `+0.0` / `+0.0` | `0.00` | PASS |
| Single Dame | `{+1 \| -1}` | `1.0` / `+0.0` | `1.00` / `+0.00` | `+1.0` / `-1.0` | `1.00` | PASS |
| 1-Stone Atari Gote | `{+3 \| -1}` | `2.0` / `+1.0` | `2.00` / `+1.00` | `+3.0` / `-1.0` | `2.00` | PASS |
| 3-Stone Atari Gote | `{+7 \| -1}` | `4.0` / `+3.0` | `4.00` / `+3.00` | `+7.0` / `-1.0` | `3.50` | PASS |
| Black Sente | `{{+9 \| +1} \| -5}` | `5.0` / `+0.0` | `5.00` / `+0.00` | `+1.0` / `-5.0` | `4.00` | PASS |

Notes:
- With discrete coupon step $\delta = 0.5$, bracketing switches with the effective stack swing $2 B(T, \delta, n)$ keeps estimates within $\pm \delta$ (`±0.50`) of continuous $T^*$ across gote and single-sente positions; mast means $m$ and cold walls $L(0), R(0)$ match exact analytical CGT values to `0.00`.
- Score-only MCTS (with a position-agnostic leaf evaluator) hits exact temperatures through `T* = 2.0` and preserves strict temperature ordering across all five positions, with finite-playout underestimation on the deeper 3-stone capture and sente trees.
- Probing with the trained Gen 135 checkpoint (`python3 tools/eval_endgame.py --checkpoint seeds/seed_gen0135.pth`) hits exact `T_wall` through 3-stone Atari gote (`0.00 / 1.00 / 2.00 / 4.00`) and `3.50` on Black Sente.

<details>

<summary>Sample thermograph trace: Black Sente</summary>

**Black Sente** (`{{+9 | +1} | -5}`, vertical left wall `L(T) = +1.0` for `T <= 4.0`, sloped right wall `R(T) = -5 + T`, step `0.5`):

| `T` | `L(T)` | `R(T)` | Black move | White move |
|---:|---:|---:|:---:|:---:|
| `0.0` | `+1.00` | `-5.00` | `E5` | `E5` |
| `1.0` | `+1.00` | `-4.00` | `E5` | `E5` |
| `2.0` | `+1.00` | `-3.00` | `E5` | `E5` |
| `3.0` | `+1.00` | `-2.00` | `E5` | `E5` |
| `4.0` | `+1.00` | `-1.00` | `E5` | `E5` |
| `4.5` | `+0.00` | `+0.00` | `E5` | `E5` |
| `5.0` | `+0.00` | `+0.00` | `COUPON` | `COUPON` |
| `6.0` | `+0.00` | `+0.00` | `COUPON` | `COUPON` |

</details>

### Self-Play Training Progression (Kaggle 2× T4)

**Session 1 (`v1 4×48` ResNet, 10.5 h):** This zero-knowledge run started from random Gen 0 weights with `--games-scale 2 --selfplay-procs 2 --gpus 2`. It played `71,132` PCR self-play games over 135 generations (`B_win` stayed at `58–65%`; `pass_p` stayed near `0.029`). `tools/eval_elo.py --ladder` tested each milestone against the previous milestone across 48 deterministic color-paired 9×9 Environmental Go games (24 paired inner-5×5 openings and coupon stacks, `eval_mode=true`, 50 playouts/move):

| Checkpoint | Self-Play Games | Val Loss | W-D-L vs Prev (50p) | Score | Step Elo (95% CI) | Cumulative Elo |
|---|---:|---:|:---:|---:|---:|---:|
| Gen 0 | `0` | — | — | — | `0` (anchor) | `0` (anchor) |
| Gen 5 | `1,631` | `4.752` | `36-4-8` | `79.2%` | `+232` (`[+113, +351]`) | `+232` |
| Gen 20 | `7,741` | `3.816` | `47-0-1` | `97.9%` | `+669` (`[+365, +973]`) | `+901` |
| Gen 50 | `22,254` | `3.154` | `46-0-2` | `95.8%` | `+545` (`[+316, +774]`) | `+1,446` |
| Gen 90 | `44,014` | `3.002` | `43-0-5` | `89.6%` | `+374` (`[+218, +529]`) | `+1,820` |
| Gen 135 | `71,132` | `2.904` | `24-1-23` | `51.0%` | `+7` (`[-90, +104]`) | `+1,827` |

- **Direct baseline check:** Gen 135 vs Gen 0 scored `48-0-0` (`100.0%`, `>+439` single-match 95% lower bound).
- **Seed checkpoint:** Gen 135 (`v1 4×48`, 192K parameters) is stored in `seeds/seed_gen0135.pth`.
- **Learned opening temperature:** On an empty 9×9 board (`komi = 7.5`), Gen 135's raw policy prefers Tengen (`E5`: `89.6%` at `T = 10.0`, `66.3%` at `T = 11.0`) and switches sharply to `COUPON` (`90.1%` at `T = 12.0`, `97.9%` at `T = 13.0`), recovering an opening temperature near $T^* \approx 11.3$ purely from self-play.

**Sessions 2–3 (`v2 6×64` NetV2 upgrade, Gens 135–217):** Resumed from Gen 135 with `--channels 64 --num-blocks 6 --arch v2 --with-ownership --amp --fp16` (466K parameters). Session 2 shard-warm-started `v2` in `197.8 s` on 16 kept shards and ran 7 generations (`+4,200` games, `75,332` total; `~400 games/hr` before the batch-coalescing fix). After in-flight batch coalescing and a `10 ms` self-play timeout, Session 3 averaged `4,967 games/hr` (`4,121–5,641 games/hr`) and added `75` generations (`+45,000` games, `120,332` total; `B_win` `53.3–64.7%`, `pass_p` `0.034–0.044`):

| Checkpoint | Arch | Self-Play Games | Val Loss | W-D-L vs Gen 135 (`v1`) | Score | Elo vs Gen 135 (`v1`) (95% CI) | Cumulative Elo |
|---|---|---:|---:|:---:|---:|---:|---:|
| Gen 135 (`v1`) | `v1 4×48` | `71,132` | `2.904` | — | — | `0` (anchor) | `+1,827` |
| Gen 135 warm-start | `v2 6×64` | `71,132` | `3.255` | `4-0-44` | `8.3%` | `-417` (`[-587, -246]`) | `+1,410` |
| Gen 142 (Session 2) | `v2 6×64` | `75,332` | `3.285` | `6-0-42` | `12.5%` | `-338` (`[-482, -194]`) | `+1,489` |
| Gen 165 (Session 3) | `v2 6×64` | `89,132` | `3.328` | `10-0-38` | `20.8%` | `-232` (`[-351, -113]`) | `+1,595` |
| Gen 190 (Session 3) | `v2 6×64` | `104,132` | `3.138` | `14-0-34` | `29.2%` | `-154` (`[-261, -48]`) | `+1,673` |
| Gen 217 (Session 3) | `v2 6×64` | `120,332` | `3.079` | `10-0-38` | `20.8%` | `-232` (`[-351, -113]`) | `+1,595` |

- **Direct `v2` progress (`+137` then `+255` Elo):** Against `Gen 135 warm-start (v2)`, `Gen 142 (v2)` scored `33-0-15` (`68.8%`, `+137` `[+33, +241]`). Against `Gen 142 (v2)`, `Gen 217 (v2)` scored `39-0-9` (`81.2%`, `+255` `[+131, +378]`).
- **Plateau root cause and fix:** Sessions 2 and 3 ran with `DEFAULT_MAX_GRAD_NORM = 1.0`, which scaled every normal mini-batch (global L2 norm `4–9`) down by `4×–9×` while keeping `weight_decay = 1e-4` unscaled. Progress stalled in the `-154` to `-232` Elo band after `lr` dropped to `1e-4` at Gen 166. `train_net.py` now defaults to `--max-grad-norm 50.0` so normal updates run unscaled.
- **Opening temperature and endgame probes (`Gen 217 v2`):** On an empty 9×9 board (`komi = 7.5`), raw policy prefers `E5` (`49.3%` at `T = 8.0`; `34.3%` vs `COUPON` `29.9%` at `T = 8.5`) and switches to `COUPON` (`54.4%` at `T = 9.0`, `86.0%` at `T = 10.0`), sharpening the learned opening temperature to $T^* \approx 8.6$ (from `~11.4` at Gen 142). Probing `Gen 217 (v2)` with `tools/eval_endgame.py` gives strictly monotonic temperatures (`0.50 / 1.00 / 2.00 / 3.00 / 6.50`).

**Fresh `v2 6×64` Run (`DEFAULT_MAX_GRAD_NORM = 50.0`, Gens 0–62, 6.1 h):** Started fresh from random Gen 0 weights with `--games-scale 2 --selfplay-procs 2 --gpus 2 --channels 64 --num-blocks 6 --arch v2 --with-ownership --amp --fp16`. It averaged `5,516 games/hr` (`4,577–6,562 games/hr`), played `28,240` PCR self-play games over 62 generations (`B_win` `55.4–64.4%` and `pass_p` `0.031–0.037` over the last 20 gens), and matched the `71,132`-game `v1 4×48` Gen 135 checkpoint within statistical noise in `2.5×` fewer games:

| Checkpoint | Self-Play Games | Val Loss | W-D-L vs Prev (50p) | Score | Step Elo (95% CI) | Anchored Elo (`v1 Gen 0` = 0) |
|---|---:|---:|:---:|---:|---:|---:|
| Gen 0 (`v2`) | `0` | — | — | — | `0` (anchor) | — |
| Gen 5 (`v2`) | `1,600` | `4.149` | `48-0-0` | `100.0%` | `>+439` | — |
| Gen 15 (`v2`) | `5,400` | `3.788` | `46-0-2` | `95.8%` | `+545` (`[+316, +774]`) | — |
| Gen 35 (`v2`) | `14,200` | `3.327` | `48-0-0` | `100.0%` | `>+439` | `+1,539` |
| Gen 62 (`v2`) | `28,240` | `3.065` | `39-0-9` | `81.2%` | `+255` (`[+131, +378]`) | `+1,794` |

- **Cross-architecture anchor (`96` paired games vs `Gen 135 v1`):** Across two independent 48-game opening seeds (`25-0-23` and `18-1-29`), `Gen 62 (v2)` scored `43-1-52` (`45.3%`, `-33` `[-102, +37]`) against `Gen 135 (v1)` (`+1,827` Elo), placing `Gen 62 (v2)` at `+1,794` Elo and `Gen 35 (v2)` at `+1,539` Elo (`-255` behind Gen 62).
- **Direct check against old clipped `v2`:** Against `Gen 217 (v2)` from Session 3 (`120,332` games under `clip=1.0`), `Gen 62 (v2)` scored `39-1-8` (`82.3%`, `+267` `[+141, +393]`) in less than one quarter of the games.
- **Seed checkpoint:** `Gen 62 (v2 6×64, 466K parameters)` is stored in `seeds/seed_gen0062.pth` (matching `kaggle/roost_train.ipynb`'s `v2` flags out of the box), alongside `seeds/seed_gen0135.pth` (`v1 4×48`).
- **Opening temperature and endgame probes (`Gen 62 v2`):** On an empty 9×9 board (`komi = 7.5`), raw policy prefers board moves (`E5`/`E6`/`F5`) through `T = 9.0` and switches top choice to `COUPON` at `T = 9.5` (crossing `50%` near `T = 11.1`). Probing `seeds/seed_gen0062.pth` with `tools/eval_endgame.py` gives strictly monotonic temperatures (`0.50 / 1.50 / 3.00 / 5.50 / 6.50`).
- **Reproduce on your own checkpoints:**
  ```bash
  python3 tools/eval_elo.py --ladder --markdown \
    --baseline checkpoints/gpu_gen0000.pt \
    --checkpoints checkpoints/gpu_gen0005.pt checkpoints/gpu_gen0020.pt \
      checkpoints/gpu_gen0050.pt checkpoints/gpu_gen0090.pt checkpoints/gpu_gen0135.pt \
    --metrics runs/gpu/metrics.jsonl --games 48 --threads 48 --playouts 50
  ```

---

## Code Style

All C++20 code follows the [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html) (2-space indentation, `cpp/.clang-format`, `cpp/.clang-tidy`). All Python code is linted and formatted with `ruff` (4-space indentation, 80-column limit, PEP 484 type annotations, Google-style docstrings; configured in `pyproject.toml` and `.editorconfig`).
