# Verification, Endgame Thermographs, and Elo History

Every push and pull request runs the full check suite in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml). This page records the exact 9×9 endgame thermograph benchmarks and the Kaggle 2× T4 self-play Elo history.

---

## Exact 9×9 Endgame Thermograph Benchmark

Run the endgame verification suite with:

```bash
python3 tools/eval_endgame.py --check --require-oracle --markdown
```

Pass `--checkpoint <model.pth>` to [`tools/eval_endgame.py`](../tools/eval_endgame.py) to probe with a saved `.pth` network instead of the default heuristic.

Each benchmark position starts legally from an empty 9×9 board and matches C++ `roost_oracle` bit-for-bit on board, legal actions, exact score, and all 729 NN input floats. `probe_temp.sweep_thermograph` probes each position at step `0.5` with an exact memoized minimax solver on `game.Game` and with deterministic score-only MCTS (`PythonMctsProbeClient`, 160 playouts, generic area + stack-baseline leaf heuristic, no position-specific priors):

| Position (9x9) | CGT Form | Exact `T*` / `m*` | Exact Probe `T_wall` / `m` | `L(0)` / `R(0)` | Score-Only MCTS `T_wall` (160p) | C++ Oracle |
|---|---|---:|---:|---:|---:|:---:|
| Settled Board | `0` (pure number) | `0.0` / `+0.0` | `0.00` / `+0.00` | `+0.0` / `+0.0` | `0.00` | PASS |
| Single Dame | `{+1 \| -1}` | `1.0` / `+0.0` | `1.00` / `+0.00` | `+1.0` / `-1.0` | `1.00` | PASS |
| 1-Stone Atari Gote | `{+3 \| -1}` | `2.0` / `+1.0` | `2.00` / `+1.00` | `+3.0` / `-1.0` | `2.00` | PASS |
| 3-Stone Atari Gote | `{+7 \| -1}` | `4.0` / `+3.0` | `4.00` / `+3.00` | `+7.0` / `-1.0` | `3.50` | PASS |
| Black Sente | `{{+9 \| +1} \| -5}` | `5.0` / `+0.0` | `5.00` / `+0.00` | `+1.0` / `-5.0` | `4.00` | PASS |

Notes:
* With discrete coupon step $\delta = 0.5$, bracketing switches with the effective stack swing $2 B(T, \delta, n)$ keeps estimates within $\pm \delta$ (`±0.50`) of continuous $T^*$ across gote and single-sente positions; mast means $m$ and cold walls $L(0), R(0)$ match exact analytical CGT values to `0.00`.
* Score-only MCTS (position-agnostic leaf evaluator) hits exact temperatures through `T* = 2.0` and preserves strict temperature ordering across all five positions, with finite-playout underestimation on the deeper 3-stone capture and sente trees.
* Probing with [`seeds/seed_gen0135.pth`](../seeds/seed_gen0135.pth) (`v1 4×48`) hits exact `T_wall` through 3-stone Atari gote (`0.00 / 1.00 / 2.00 / 4.00`) and `3.50` on Black Sente.
* Probing with [`seeds/seed_gen0062.pth`](../seeds/seed_gen0062.pth) (`v2 6×64`) gives strictly monotonic temperatures (`0.50 / 1.50 / 3.00 / 5.50 / 6.50`).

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

---

## Self-Play Training Progression (Kaggle 2× T4)

All Elo matches below use `tools/eval_elo.py` with 48 deterministic color-paired 9×9 Environmental Go games (24 paired inner-5×5 openings and coupon stacks, `eval_mode=true`, 50 playouts/move) unless noted otherwise.

### Session 1: `v1 4×48` ResNet (Gens 0–135, 10.5 h)

Started from random Gen 0 weights with `--games-scale 2 --selfplay-procs 2 --gpus 2`. Played `71,132` PCR self-play games over 135 generations (`B_win` `58–65%`; `pass_p` near `0.029`):

| Checkpoint | Self-Play Games | Val Loss | W-D-L vs Prev (50p) | Score | Step Elo (95% CI) | Cumulative Elo |
|---|---:|---:|:---:|---:|---:|---:|
| Gen 0 | `0` | — | — | — | `0` (anchor) | `0` (anchor) |
| Gen 5 | `1,631` | `4.752` | `36-4-8` | `79.2%` | `+232` (`[+113, +351]`) | `+232` |
| Gen 20 | `7,741` | `3.816` | `47-0-1` | `97.9%` | `+669` (`[+365, +973]`) | `+901` |
| Gen 50 | `22,254` | `3.154` | `46-0-2` | `95.8%` | `+545` (`[+316, +774]`) | `+1,446` |
| Gen 90 | `44,014` | `3.002` | `43-0-5` | `89.6%` | `+374` (`[+218, +529]`) | `+1,820` |
| Gen 135 | `71,132` | `2.904` | `24-1-23` | `51.0%` | `+7` (`[-90, +104]`) | `+1,827` |

* **Direct baseline check:** Gen 135 vs Gen 0 scored `48-0-0` (`100.0%`, `>+439` single-match 95% lower bound).
* **Seed checkpoint:** Stored in [`seeds/seed_gen0135.pth`](../seeds/seed_gen0135.pth) (`v1 4×48`, 192K parameters).
* **Opening temperature:** On an empty 9×9 board (`komi = 7.5`), Gen 135's raw policy prefers Tengen (`E5`: `89.6%` at `T = 10.0`, `66.3%` at `T = 11.0`) and switches sharply to `COUPON` (`90.1%` at `T = 12.0`, `97.9%` at `T = 13.0`), recovering $T^* \approx 11.3$.

### Sessions 2–3: `v2 6×64` Warm-Start Upgrade (Gens 135–217, Pre-Clip-Fix)

Resumed from Gen 135 with `--channels 64 --num-blocks 6 --arch v2 --with-ownership --amp --fp16` (466K parameters). Session 2 shard-warm-started `v2` in `197.8 s` on 16 kept shards and ran 7 generations (`+4,200` games, `75,332` total; `~400 games/hr` before the batch-coalescing fix). After in-flight batch coalescing and a `10 ms` self-play timeout, Session 3 averaged `4,967 games/hr` (`4,121–5,641 games/hr`) and added `75` generations (`+45,000` games, `120,332` total; `B_win` `53.3–64.7%`, `pass_p` `0.034–0.044`):

| Checkpoint | Arch | Self-Play Games | Val Loss | W-D-L vs Gen 135 (`v1`) | Score | Elo vs Gen 135 (`v1`) (95% CI) | Cumulative Elo |
|---|---|---:|---:|:---:|---:|---:|---:|
| Gen 135 (`v1`) | `v1 4×48` | `71,132` | `2.904` | — | — | `0` (anchor) | `+1,827` |
| Gen 135 warm-start | `v2 6×64` | `71,132` | `3.255` | `4-0-44` | `8.3%` | `-417` (`[-587, -246]`) | `+1,410` |
| Gen 142 (Session 2) | `v2 6×64` | `75,332` | `3.285` | `6-0-42` | `12.5%` | `-338` (`[-482, -194]`) | `+1,489` |
| Gen 165 (Session 3) | `v2 6×64` | `89,132` | `3.328` | `10-0-38` | `20.8%` | `-232` (`[-351, -113]`) | `+1,595` |
| Gen 190 (Session 3) | `v2 6×64` | `104,132` | `3.138` | `14-0-34` | `29.2%` | `-154` (`[-261, -48]`) | `+1,673` |
| Gen 217 (Session 3) | `v2 6×64` | `120,332` | `3.079` | `10-0-38` | `20.8%` | `-232` (`[-351, -113]`) | `+1,595` |

* **Direct `v2` progress (`+137` then `+255` Elo):** `Gen 142 (v2)` vs `Gen 135 warm-start (v2)` scored `33-0-15` (`68.8%`, `+137` `[+33, +241]`). `Gen 217 (v2)` vs `Gen 142 (v2)` scored `39-0-9` (`81.2%`, `+255` `[+131, +378]`).
* **Plateau root cause and fix:** Sessions 2 and 3 ran with `DEFAULT_MAX_GRAD_NORM = 1.0`, which scaled every normal mini-batch (global L2 norm `4–9`) down by `4×–9×` while keeping `weight_decay = 1e-4` unscaled. Progress stalled in the `-154` to `-232` Elo band after `lr` dropped to `1e-4` at Gen 166. [`train_net.py`](../train_net.py) now defaults to `--max-grad-norm 50.0` so normal updates run unscaled.
* **Probes (`Gen 217 v2`):** On an empty 9×9 board (`komi = 7.5`), raw policy prefers `E5` (`49.3%` at `T = 8.0`; `34.3%` vs `COUPON` `29.9%` at `T = 8.5`) and switches to `COUPON` (`54.4%` at `T = 9.0`, `86.0%` at `T = 10.0`), sharpening the learned opening temperature to $T^* \approx 8.6$ (from `~11.4` at Gen 142). Endgame probe temperatures were strictly monotonic (`0.50 / 1.00 / 2.00 / 3.00 / 6.50`).

### Fresh `v2 6×64` Run (`DEFAULT_MAX_GRAD_NORM = 50.0`, Gens 0–62, 6.1 h)

Started fresh from random Gen 0 weights with `--games-scale 2 --selfplay-procs 2 --gpus 2 --channels 64 --num-blocks 6 --arch v2 --with-ownership --amp --fp16`. Averaged `5,516 games/hr` (`4,577–6,562 games/hr`), played `28,240` PCR games over 62 generations (`B_win` `55.4–64.4%` and `pass_p` `0.031–0.037` over the last 20 gens), and matched the `71,132`-game `v1 4×48` Gen 135 checkpoint within statistical noise in `2.5×` fewer games:

| Checkpoint | Self-Play Games | Val Loss | W-D-L vs Prev (50p) | Score | Step Elo (95% CI) | Anchored Elo (`v1 Gen 0` = 0) |
|---|---:|---:|:---:|---:|---:|---:|
| Gen 0 (`v2`) | `0` | — | — | — | `0` (anchor) | — |
| Gen 5 (`v2`) | `1,600` | `4.149` | `48-0-0` | `100.0%` | `>+439` | — |
| Gen 15 (`v2`) | `5,400` | `3.788` | `46-0-2` | `95.8%` | `+545` (`[+316, +774]`) | — |
| Gen 35 (`v2`) | `14,200` | `3.327` | `48-0-0` | `100.0%` | `>+439` | `+1,539` |
| Gen 62 (`v2`) | `28,240` | `3.065` | `39-0-9` | `81.2%` | `+255` (`[+131, +378]`) | `+1,794` |

* **Cross-architecture anchor (`96` paired games vs `Gen 135 v1`):** Across two independent 48-game opening seeds (`25-0-23` and `18-1-29`), `Gen 62 (v2)` scored `43-1-52` (`45.3%`, `-33` `[-102, +37]`) against `Gen 135 (v1)` (`+1,827` Elo), placing `Gen 62 (v2)` at `+1,794` Elo and `Gen 35 (v2)` at `+1,539` Elo.
* **Direct check against old clipped `v2`:** Against Session 3 `Gen 217 (v2)` (`120,332` games under `clip=1.0`), `Gen 62 (v2)` scored `39-1-8` (`82.3%`, `+267` `[+141, +393]`) in less than one quarter of the games.
* **Seed checkpoint:** Stored in [`seeds/seed_gen0062.pth`](../seeds/seed_gen0062.pth) (`v2 6×64`, 466K parameters).
* **Opening temperature and endgame probes:** Raw policy on an empty 9×9 board (`komi = 7.5`) prefers board moves (`E5`/`E6`/`F5`) through `T = 9.0` and switches top choice to `COUPON` at `T = 9.5` (crossing `50%` near `T = 11.1`). Endgame probe temperatures are strictly monotonic (`0.50 / 1.50 / 3.00 / 5.50 / 6.50`).

### Reproduce Elo Ladders

```bash
python3 tools/eval_elo.py --ladder --markdown \
  --baseline checkpoints/gpu_gen0000.pt \
  --checkpoints checkpoints/gpu_gen0005.pt checkpoints/gpu_gen0020.pt \
    checkpoints/gpu_gen0050.pt checkpoints/gpu_gen0090.pt checkpoints/gpu_gen0135.pt \
  --metrics runs/gpu/metrics.jsonl --games 48 --threads 48 --playouts 50
```

`roost test_strength` also accepts `--output-dir <dir>` and `--symmetry <none|random|average>`; [`tools/eval_elo.py`](../tools/eval_elo.py) passes `--output-dir` automatically to isolate temporary match SGFs.

---

See also: [Architecture and Rules](architecture.md) · [Building, GTP, and Probing](building_and_gtp.md) · [Training Guide](training.md)
