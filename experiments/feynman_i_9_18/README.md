# Feynman I.9.18: end-to-end regression on AxonML (CPU)

Load the data, train and evaluate an MLP, record gradients and metrics, save
checkpoints and run inference. The target is Newtonian gravity,
`y = G*m1*m2 / r^2`, from 9 inputs; see [`dataset/README.md`](dataset/README.md).

## Run it

From this directory (the toolchain comes from the repository's `rust-toolchain.toml`):

```bash
python3 tools/fetch_dataset.py
```

```bash
cargo test --release
```

```bash
cargo run --release -- train --objective "what this run is meant to show"
```

```bash
cargo run --release -- infer runs/DATE/RUN_ID/best.ckpt 1.5 1.5 1.5 3.5 1.5 3.5 1.5 3.5 1.5
```

```bash
python3 tools/extract_run_log.py report runs/DATE/RUN_ID
```

```bash
python3 tools/extract_run_log.py compare runs/DATE/RUN_A runs/DATE/RUN_B
```

Every setting in `src/config.rs` can be overridden as `--name value` and is
recorded in the first log event.

## Setup

| Item | Value |
|---|---|
| Model | 9 -> 8 x 48 (SiLU) -> 1 linear, 16,993 parameters, He normal (output std sqrt(1/fan_in)), zero biases |
| Split | 80,000 / 10,000 / 10,000, fixed split seed; rows with the global max and min `y` forced into training |
| Scaling | inputs min/max to [-1, 1]; target ln then min/max; fitted on training rows only |
| Optimizer | AdamW lr 1e-3, betas (0.9, 0.99), eps 1e-8, decay 0.01 on weights only; global-norm clip 1.0 |
| Schedule | 500 warmup steps, per-step cosine to 0 over 125,000 steps |
| Training | batch 128, 200 epochs, early stopping on validation MSE (patience 40), best checkpoint restored |
| Loader | one producer thread, queue depth 4, order fixed by (shuffle seed, epoch) |
| Test part | scored once, after training, with the best checkpoint |

From AxonML: `Linear`, `SiLU`, initializers, autograd, `AdamW`,
`clip_grad_norm`, `CosineAnnealingLR`, `EarlyStopping`, `DataLoader`,
`StateDict` and `Checkpoint`.

Written here because AxonML did not provide it: a seeded shuffle and CPU
prefetch thread, weight-only decay (two `AdamW` instances), the asynchronous
JSONL logger, and multicore training.

## Threads

All detected cores are used by default (`--threads 0`). There is no OpenBLAS:
AxonML's matrix multiply is the `matrixmultiply` crate, and
`MATMUL_NUM_THREADS` is set to match. Those kernel threads do not help at this
size, and neither does AxonML's own row splitting, which the hidden layers
do trigger (4 threads kept 1.28 cores busy and were slightly slower), so
`src/parallel.rs` splits each batch across cores and combines the gradients,
weighted by row count. On 4 cores an epoch takes about 2.3 s against 6.0 s on
one. Results are reproducible for a fixed thread count; a different count
changes the floating-point rounding.

## Differences from the original brief

The brief asked for Zig 0.17.1 with OpenBLAS and Zig SIMD kernels. It was
changed to AxonML, so this is Rust on the repository's pinned toolchain, with
AxonML's kernels. The scalar reference kernels survive as the `f64` MLP in
`tests/correctness.rs`, which checks AxonML's gradients and is itself checked
by finite differences. Periodic checkpoints and resume are not implemented
(optional in the brief).

## Outputs

`runs/YYYY-MM-DD/<run-id>/` holds `training.jsonl`, `best.ckpt`, `final.ckpt`,
`report.json` and `checksums.json`, and is committed. Errors are in y units
(dimensionless); MAPE is the unit-free figure to quote.

## Results (2026-12-22, batch 128, 200 epochs, lr 1e-3)

Three baseline seeds (initialization and shuffle; same split), code `8ab587a`.
Errors are in y units.

| Seed | Best epoch | Val MAE | Val RMSE | Val R² | Val MAPE % | Test MAE | Test R² | Test MAPE % |
|---|---|---|---|---|---|---|---|---|
| 1 | 199 | 3.83e-5 | 7.06e-5 | 0.99999967 | 0.0128 | 3.81e-5 | 0.99999963 | 0.0127 |
| 2 | 200 | 4.17e-5 | 7.19e-5 | 0.99999966 | 0.0144 | 4.19e-5 | 0.99999967 | 0.0142 |
| 3 | 200 | 3.92e-5 | 6.58e-5 | 0.99999972 | 0.0135 | 4.00e-5 | 0.99999971 | 0.0136 |

- All three meet the objective and the "good at 200 epochs" targets, both
  ratio checks (validation/train and test/validation MAE) included.
- Validation MAE is about 0.0004 of the mean predictor's.
- Gradient clipping never triggered: the largest pre-clip norm was 0.51
  against a limit of 1.0.
- Early stopping never triggered and the best epoch is at or next to the last,
  so the model is still limited by the epoch budget.
- The largest single error is about 2e-3 to 4e-3, far above the MAE.
- A run takes 7 to 10 minutes on 4 cores.

## Results (400 epochs)

Same three seeds, split and settings, with `--epochs 400` (patience 80, 250,000
steps), code `c2d33d2`. The source was the same as for the 200-epoch runs apart
from the README and the report tool.

| Seed | Best epoch | Val MAE | Val RMSE | Val R² | Val MAPE % | Test MAE | Test R² | Test MAPE % |
|---|---|---|---|---|---|---|---|---|
| 1 | 399 | 2.24e-5 | 4.19e-5 | 0.99999988 | 0.0077 | 2.30e-5 | 0.99999978 | 0.0078 |
| 2 | 399 | 2.83e-5 | 5.21e-5 | 0.99999982 | 0.0097 | 2.91e-5 | 0.99999980 | 0.0098 |
| 3 | 399 | 2.65e-5 | 4.78e-5 | 0.99999985 | 0.0092 | 2.73e-5 | 0.99999982 | 0.0093 |

- Doubling the epochs cut test MAE by about 30 to 40%: seed 1 from 3.81e-5 to
  2.30e-5, seed 2 from 4.19e-5 to 2.91e-5, seed 3 from 4.00e-5 to 2.73e-5.
- The acceptance checks still pass on all three.
- The best epoch is 399 of 400, so the error was still falling as the schedule
  ended. Early stopping did not trigger.
- The largest single test error did not improve for any seed (seed 1: 4.3e-3
  against 4.0e-3 at 200 epochs), and seed 1's test RMSE improved much less
  than its MAE.
- This is a second look at the test part for the same question (how long to
  train). Do not pick further settings from these test figures.
