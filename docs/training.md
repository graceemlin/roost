# Training Pipeline, Rented GPUs, and Kaggle Sessions

This guide covers the manual 3-step training pipeline, the automated [`tools/train_loop.py`](../tools/train_loop.py) loop, rented GPU / Docker setups, and chained 12-hour Kaggle sessions.

---

## Manual 3-Step Pipeline

1. **Run C++ self-play** (writes Environmental Go SGF with `KM`, `CT`, `CD`, `CN`, `;B[zz]`/`;W[zz]`, `C[...]`, and exact `RE[B+X.X]`/`RE[W+X.X]`/`RE[0]`):

   ```bash
   ./cpp/build-release/roost generate_data model.pt 1000 32 250 sgf_dir
   # Or with Playout Cap Randomization:
   ./cpp/build-release/roost generate_data_pcr model.pt 1000 104 100 600 sgf_dir
   ```

   Optional flags: `--no-randomize` (fixed default komi/coupons), `--min-pass-stones <N>` (suppress early `PASS` during self-play; default `32`, `0` disables), and `--fp16` (FP16 GPU inference).

2. **Convert SGF logs into 4-tuple NumPy shards with 8-fold dihedral augmentation:**

   ```bash
   python3 generate_data.py read_from_sgf sgf_dir shards/train.npy \
     --min-playouts 600
   ```

   All 9 spatial planes and board policy entries `0..80` transform across the 8 dihedral symmetries while `PASS` (`81`) and `COUPON` (`82`) stay invariant. Pass `--with-ownership` to also write aligned companion `.own.npy` Tromp-Taylor ownership maps; the 4-tuple `.npy` format stays unchanged.

3. **Train the network and export 3-tuple TorchScript (`.pt`):**

   ```bash
   python3 train_net.py \
     --data-dir shards \
     --save-name checkpoints/envgo_ \
     --epochs 75 \
     --batch-size 256 \
     --lambda-score 0.5
   ```

   Defaults are `--arch v1 --channels 64 --num-blocks 5`. Pass `--checkpoint checkpoints/envgo_0.pth` to resume. Key optional flags: `--arch v2` (KataGo-style `NetV2` with global pooling, D4-equivariant policy head, and training-only ownership head), `--amp`, `--weight-decay`, `--max-grad-norm` (default `50.0`; `0` disables clipping), and `--export-onnx`. For `.pth` to `.onnx` conversion, see [Optional ONNX Runtime Backend](building_and_gtp.md#optional-onnx-runtime-backend).

---

## Continuous Self-Play Loop (`tools/train_loop.py`)

[`tools/train_loop.py`](../tools/train_loop.py) chains steps 1–3 into a resumable generation loop. Each generation runs PCR self-play, writes an atomic shard, audits shard health (Black win rate, pass and coupon prior mass), trains on a sliding replay window, and promotes the best-validation epoch to `checkpoints/<prefix>_genNNNN.pt`, `<prefix>_latest.pt`, and `envgo_0.pt`. State lives in `<run-dir>/state.json`, so re-running the same command resumes cleanly.

```bash
python3 tools/train_loop.py --run-dir runs/gpu \
  --games-scale 4 --selfplay-procs 2
```

### Key Flags

| Flag | Purpose |
|---|---|
| `--games-scale` | Scales games per generation and training samples per epoch |
| `--selfplay-procs` | Parallel `generate_data_pcr` processes to keep GPUs busy |
| `--threads` | Self-play threads per process (must exceed `96` to fill batches of 96 without the 10 ms flush wait; rejected when `<= 96`) |
| `--arch`, `--channels`, `--num-blocks` | Network spec (default `v1`, `48`, `4`); changing them on a resumed run warm-starts the new model and keeps `lr >= 2.5e-4` for 30 generations |
| `--amp`, `--fp16`, `--weight-decay`, `--max-grad-norm`, `--with-ownership` | Mixed-precision training, FP16 GPU self-play, L2 weight decay, optional gradient L2 norm cap, and companion `.own.npy` ownership targets |
| `--max-gens`, `--max-hours` | Stop budgets (`0` runs indefinitely) |
| `--no-promote-envgo` | Skip updating `checkpoints/envgo_0.*` (useful for side runs) |

Run `python3 tools/train_loop.py --help` for the full list of options.

### Collapse Guard

If the self-play Black win rate stays outside `[--collapse-min-bwin, 1 − --collapse-min-bwin]` (default `0.08`) for `--collapse-patience` consecutive generations (default `6`; `0` disables), the loop rolls `<prefix>_latest.pt/.pth` back to the last milestone before the drift began, quarantines collapsed shards out of the replay window, records the event in `state.json`, and exits with code `3`. Restarting refuses to continue until you pass `--clear-collapse`, preventing a collapsed run from burning compute.

---

## Included Seed Checkpoints

Fresh runs initialize random Gen 0 weights automatically. Two pretrained checkpoints are checked into [`seeds/`](../seeds/):

| Seed File | Arch | Params | Games | Elo | Quick Launch |
|---|---|---:|---:|---:|---|
| [`seeds/seed_gen0062.pth`](../seeds/seed_gen0062.pth) | `v2 6×64` | 466K | `28,240` | `+1,794` | `SEED_GEN=62 scripts/rent_setup.sh -- --with-ownership --amp --fp16` |
| [`seeds/seed_gen0135.pth`](../seeds/seed_gen0135.pth) | `v1 4×48` | 192K | `71,132` | `+1,827` | `SEED_GEN=135 scripts/rent_setup.sh` |

You can also pass `--init-pth` and `--init-gen` directly to [`tools/train_loop.py`](../tools/train_loop.py).

---

## Training on a Rented GPU or Docker

On a Linux GPU host with a PyTorch **devel** CUDA image (the CUDA toolkit / `nvcc` is needed to build against CUDA LibTorch):

```bash
git clone https://github.com/graceemlin/roost && cd roost
scripts/rent_setup.sh            # deps, CUDA engine build, ctest, train in tmux
tmux attach -t roost             # watch; Ctrl-b d to detach
tail -f runs/gpu/train.log
```

[`scripts/rent_setup.sh`](../scripts/rent_setup.sh) is idempotent (re-run after a reboot to resume), falls back to a CPU build when no GPU is present (`--cpu-only` forces CPU), and forwards arguments after `--` to `train_loop.py`.

A [`Dockerfile`](../Dockerfile) wraps the same flow:

```bash
docker build -t roost-train .
docker run --gpus all \
  -v "$PWD/runs:/roost/runs" \
  -v "$PWD/checkpoints:/roost/checkpoints" \
  roost-train
```

Copy `checkpoints/gpu_latest.pth` back to continue training elsewhere.

---

## Free Training on Kaggle (Chained 12-Hour Sessions)

[`kaggle/roost_train.ipynb`](../kaggle/roost_train.ipynb) contains the full Kaggle import, accelerator, and commit instructions. It calls [`tools/kaggle_session.py`](../tools/kaggle_session.py), which:

* Restores the newest `roost_state.tar.gz` under `/kaggle/input`. Pass `--min-restore-gen <N>` (set via `MIN_RESTORE_GEN` in the notebook) to fail fast before building or packaging if `/kaggle/input` lacks state at or above generation `N`. With `MIN_RESTORE_GEN = 0` and no input attached, training starts fresh from random Gen 0 weights. To bootstrap a fresh `v2 6×64` run without an input tarball, add `--init-pth seeds/seed_gen0062.pth --init-gen 62` to `TRAIN_ARGS` (or use `seeds/seed_gen0135.pth` with `--init-gen 135` and omit `--channels 64 --num-blocks 6 --arch v2 --with-ownership` for `v1 4×48`).
* Enforces a soft budget (`--hours`, default `10.5`) and a hard stop (`--hard-hours`, default `11.3`). The notebook sets `SOFT_HOURS = 9.5` and `HARD_HOURS = 10.2` so three chained sessions (`28.5 h`) fit cleanly inside Kaggle's ~30 GPU-hour weekly quota and 12 h session cap.
* Mirrors `gpu_latest.pt/.pth` into `/kaggle/working` after every completed generation, and packages state, metrics, recent shards (`--keep-shards`, default `24`), and latest weights periodically (`--package-interval-mins`, default `45`), on `SIGTERM`, and on exit.

---

See also: [Architecture and Rules](architecture.md) · [Building, GTP, and Probing](building_and_gtp.md) · [Benchmarks and Elo History](benchmarks.md)
