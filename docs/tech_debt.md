# Technical debt

Known shortcuts and deferred work, recorded so they are findable when we
eventually pick them up. Each item states its trigger condition — don't act
before it fires.

## TD-1 · Inversion/inference apps read the full dataset at startup (lazy reading)

**Status**: open · **Recorded**: 2026-12-01

`src/data/data_builder.py` reads and tensorizes the **entire** dataset (899
models for `deep`) on every app startup. The inversion app (`TARGETS=all`)
actually needs only ~110 files: the ~99 test-split true models (its targets),
the suave3 ladders for the `trained_lowres*` inits (same test files), and one
train example's suave3 (`trained_lowres_train`, example 10). The remaining
~790 train-split models are read only because the builder constructs the full
deterministic split unconditionally.

- **Impact**: ~4–6 min of NFS read per run before the first epoch (~15–20% of
  a ~26–30 min final-eval run); across a 360-run fleet that is ~20–30 GPU-h
  of pure I/O, and it dominates single-run iteration on small allocations.
- **Fix sketch**: read only the test-split indices + ladder files + the one
  train example. Safe only because the split is deterministic per seed — but
  it changes the evaluation path, so it must be ADR-gated with a regression
  check: one inversion re-run old-reader vs new-reader must reproduce the
  final metrics bit-for-bit.
- **Trigger**: a next campaign phase (more grids/refits) on a small
  allocation, or any workflow where per-run startup starts dominating.
- **Related**: ADR 0004 (per-epoch logging) documents the other per-run
  cost/observability trade-off for inversion runs.
