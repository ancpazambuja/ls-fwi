# No per-epoch MLflow logging for inversion runs by default

skorch's `MlflowLogger` REST-logs every history key (`train_loss`, `dur`, …) once per
optimization epoch, and each inversion run optimizes the latent for 1000 epochs per target
(~101 targets per run). Solo this is absorbed by the tracking server, but at fleet concurrency
(~33 concurrent apps ≈ 200+ metric writes/s) the server saturates and becomes the bottleneck:
every job throttled ~6× (GPU util 0–21% vs 70–78% solo; epoch rate 5.6/s vs ~40/s), stretching
the final-eval fleet from ~7 h to a projected ~29 h. We therefore disable per-epoch MLflow
logging for inversion runs by default (`log_on_epoch_end=(not is_inversion)`, with
`INV_LOG_EPOCH=1` re-enabling it for isolated instrumented runs); refit runs keep it (they are
compute-bound at ~1 write/59 s, and the loss curve is genuinely useful there). Everything
needed for evaluation still logs normally: the final per-example metrics
(`inversion_mse/ssim_values`, 99 steps), the OOD values, and all figures.

## Consequences

- **An inversion run's 1000-epoch optimization curve exists only if that run was launched with
  `INV_LOG_EPOCH=1`.** A standard fleet run cannot be post-processed into a curve — the
  per-epoch loss was never stored. To keep the curve for a given config, re-run that inversion
  with the knob set (the app is deterministic, so the final metrics reproduce the fleet run
  bit-for-bit) and land it in a separate experiment (e.g. `encdec.highres.inversion.optim-curves`)
  so `encdec.highres.inversion.final.eval` keeps exactly one run per config cell.
- Only instrumented runs have curves: the pre-campaign canaries (seeds 7/571, now deleted) and
  the post-campaign best-seed re-runs (SR 1129, MR 701) in `optim-curves`.
- Never set `INV_LOG_EPOCH=1` for fleet launches — at concurrency it reintroduces the throttle.

## Considered Options

- **Throttle instead of disable** (log every Nth epoch): keeps some curve information but still
  10s of writes/s fleet-wide and N is arbitrary; rejected — the final-eval metrics don't need
  the curve at all.
- **Batch the per-epoch writes** (log the full history at fit end): keeps curves without REST
  pressure, but requires upstream changes to skorch's logger and was not needed for the
  campaign's deadline; revisit if curves become routinely needed.
- **Route per-epoch logging to a separate tracking server**: operationally heavier; rejected.
