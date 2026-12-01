#!/usr/bin/env python3
"""Build the final-eval campaign report notebook.

Single source of truth: MLflow experiment `encdec.highres.inversion.final.eval`
(360 runs — SR-k3 and MR-k5, 10 seeds x 6 inits x 3 lrs, e1000, all-example
protocol). The legacy pilot experiment is NOT read.
"""
import json
import uuid

def code(src): return {"cell_type": "code", "id": uuid.uuid4().hex[:8], "metadata": {}, "execution_count": None, "outputs": [], "source": src}
def md(src):   return {"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {}, "source": src}

SETUP = '''\
import os, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from mlflow.tracking import MlflowClient
from mlflow.entities import ViewType

# NOTE: no MPLBACKEND=Agg here — under ipykernel the inline backend must stay
# active so plt.show() embeds figures into the notebook (Agg silently drops them).

MLFLOW_URI = "http://gr14sm02.ep.petrobras.com.br:31947/"  # root URI; MlflowClient appends /api/2.0/mlflow
client = MlflowClient(tracking_uri=MLFLOW_URI)

# ---- campaign scope ---------------------------------------------------------
# Evaluations read ONLY the final-eval experiment. The legacy pilot experiment
# (encdec.highres.inversion) is kept for reference/debug and is not consumed.
FM_MR, FM_SR = "AE_MR_A", "AE_SR"
FE_EXP  = "encdec.highres.inversion.final.eval"
INITS   = ["random", "randomn", "zeros", "trained", "trained_lowres", "trained_lowres_train"]
LRS     = ["0.05", "0.1", "0.5"]
OP_INIT, OP_LR = "trained_lowres", "0.1"   # recommended recipe
SSIM_LINES = (0.7, 0.8, 0.9, 0.95)         # "when and whether achieved" reference lines

def search_runs(exp_name):
    exp = client.get_experiment_by_name(exp_name)
    if exp is None:
        return []
    runs, token = [], None
    while True:
        page = client.search_runs([exp.experiment_id], run_view_type=ViewType.ACTIVE_ONLY,
                                  max_results=1000, page_token=token)
        runs += page
        token = page.token
        if not token:
            return runs

def fmt_ms(mean, std, nd=4):
    """'mean ± std' string table (std NaN -> 0)"""
    return mean.round(nd).astype(str) + " ± " + std.fillna(0.0).round(nd).astype(str)
'''

FETCH = '''\
# ---- fetch the final-eval fleet ----------------------------------------------
# Run label: REFIT__ENCDEC_INV_highres_k<K>_deeper_seed<S>_<init>_lr<lr>_e1000_r<refit8>...
RUN_PAT = re.compile(
    r"(?:REFIT__)?ENCDEC_INV_highres_k(?P<k>\\d+)_deeper_seed(?P<seed>\\d+)_(?P<init>.+)"
    r"_lr(?P<lr>[0-9.]+)_e(?P<ep>\\d+)_r(?P<refit>[0-9a-f]{8})(?:_|$)")

fe_rows = []
for r in search_runs(FE_EXP):
    t = dict(r.data.tags)
    fm = t.get("fm.type")
    if fm not in (FM_MR, FM_SR):
        continue
    m = RUN_PAT.match(t.get("mlflow.runName", ""))
    if not m:
        continue
    mv = r.data.metrics
    if mv.get("inversion_mse_mean_test_set") is None:
        continue          # complete runs only (orphans were already deleted)
    fe_rows.append(dict(
        fm_type=fm, kernel=int(m.group("k")), seed=int(m.group("seed")),
        init=m.group("init"), lr=m.group("lr"), run_id=r.info.run_id,
        mse=mv["inversion_mse_mean_test_set"], ssim=mv["inversion_ssim_mean_test_set"],
        ood_mse=mv.get("inversion_ood_mse_mean_test_set"),
        ood_ssim=mv.get("inversion_ood_ssim_mean_test_set")))
fe = pd.DataFrame(fe_rows)
assert fe.duplicated(subset=["fm_type", "kernel", "seed", "init", "lr"]).sum() == 0, \\
    "duplicate config cells found - cleanup incomplete"

# ---- helpers -----------------------------------------------------------------
def recipe_ci(g):
    """seed-level mean SSIM + t-based 95% CI for one (fm, kernel) slice."""
    per_seed = g.groupby("seed").ssim.mean()
    tcrit = stats.t.ppf(0.975, len(per_seed) - 1)
    m_, se = per_seed.mean(), per_seed.std() / np.sqrt(len(per_seed))
    return m_, se * tcrit, len(per_seed)

print("final-eval runs:", len(fe))
print(fe.groupby(["fm_type", "kernel"]).size().rename("n").to_frame().T)'''

MD_ENGINE = '''\
## 1 · Engine comparison — all-example metric (99 test examples, true versions)

Every run: e1000, `TARGETS=all`, one run per config cell (10 seeds × 6 inits × 3 lrs per engine).
`inversion_mse/ssim_mean_test_set` here cover the **entire held-out test set** — the
`_test_set` suffix is a historical naming carry-over. Tier columns are run-mean fractions.'''

T_ENGINE = '''\
rows = []
for (fm, k), g in fe.groupby(["fm_type", "kernel"]):
    ss, ms = g.ssim, g.mse
    rows.append(dict(
        engine="MR" if fm == FM_MR else "SR", kernel="%dx%d" % (k, k), n_runs=len(g),
        ssim="%.4f ± %.4f" % (ss.mean(), ss.std()), ssim_min="%.4f" % ss.min(),
        mse="%.6f ± %.6f" % (ms.mean(), ms.std()),
        runmean_ge_080="%.0f%%" % (100 * (ss >= 0.80).mean()),
        runmean_ge_090="%.0f%%" % (100 * (ss >= 0.90).mean())))
pd.DataFrame(rows).set_index(["engine", "kernel"])'''

MD_RECIPE = '''\
## 2 · Recipe space — init × lr (seeds averaged, mean SSIM)

The init barely matters at e1000: top recipes span < 0.003 SSIM per engine. `trained_lowres`
is the recommended init (best or tied-best everywhere and it is the multiscale-native choice).'''

T_GRID = '''\
piv = fe.groupby(["fm_type", "kernel", "init", "lr"]).ssim.agg(["mean", "std"]).reset_index()
tables = {}
for (fm, k), g in piv.groupby(["fm_type", "kernel"]):
    m = g.pivot(index="init", columns="lr", values="mean").reindex(index=INITS, columns=LRS)
    s = g.pivot(index="init", columns="lr", values="std").reindex(index=INITS, columns=LRS)
    tables[("MR" if fm == FM_MR else "SR", k)] = fmt_ms(m, s, nd=4)
tables[("MR", 5)]'''

MD_BEST = '''\
## 3 · Best recipe per engine + recommended-recipe 95% CI (t, 10 seeds)

CI over seed-level means (each seed's mean over its ~99 examples), t-distribution, df=9.'''

T_BEST = '''\
best = []
for (fm, k), g in fe.groupby(["fm_type", "kernel"]):
    eng = "MR" if fm == FM_MR else "SR"
    agg = g.groupby(["init", "lr"]).ssim.agg(["mean", "std"]).reset_index()
    b = agg.loc[agg["mean"].idxmax()]
    rec = g[(g.init == OP_INIT) & (g.lr == OP_LR)]
    m_, tcrit_se, n = recipe_ci(rec)
    best.append(dict(
        engine=eng, kernel="%dx%d" % (k, k),
        best_recipe="%s @ lr=%s" % (b.init, b.lr),
        best_ssim="%.4f ± %.4f" % (b["mean"], 0 if np.isnan(b["std"]) else b["std"]),
        rec_ssim="%.4f" % m_, rec_ci95="[%.4f, %.4f]" % (m_ - tcrit_se, m_ + tcrit_se),
        rec_n_seeds=n, rec_ood_ssim="%.4f" % rec.ood_ssim.mean(),
        rec_ood_mse="%.6f" % rec.ood_mse.mean()))
pd.DataFrame(best).set_index(["engine", "kernel"])'''

MD_HIST = '''\
## 4 · Per-example SSIM distributions vs the reference lines (0.7 / 0.8 / 0.9 / 0.95)

Recommended recipe (`trained_lowres` @ lr=0.1): 10 seeds × ~99 examples per engine, pooled.
The lines encode "when and whether" quality tiers are achieved; the tier fractions are printed
in each panel title.'''

HIST = '''\
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
tier_rows = []
for ax, (fm, label, color) in zip(axes, [(FM_SR, "SR 3x3", "#999999"),
                                          (FM_MR, "MR 5x5", "#1f77b4")]):
    g = fe[(fe.fm_type == fm) & (fe.init == OP_INIT) & (fe.lr == OP_LR)]
    vals = np.concatenate([
        np.array([mm.value for mm in client.get_metric_history(rid, "inversion_ssim_values")])
        for rid in g.run_id])
    ax.hist(vals, bins=40, color=color, alpha=.8)
    for t in SSIM_LINES:
        ax.axvline(t, color="k", ls="--", lw=1)
    ax.set_title("%s — %s @ lr=%s, e1000\\n%d example SSIMs (10 seeds x ~99)"
                 % (label, OP_INIT, OP_LR, len(vals)), fontsize=9)
    ax.set_xlabel("per-example SSIM"); ax.grid(alpha=.3)
    tier_rows.append(dict(engine=label, n_examples=len(vals),
                          **{("ge_%.2f" % t): "%.1f%%" % (100 * (vals >= t).mean())
                             for t in SSIM_LINES}))
axes[0].set_ylabel("# examples")
fig.tight_layout(); plt.show()
pd.DataFrame(tier_rows).set_index("engine")'''

MD_OOD = '''\
## 5 · OOD inversion (Marmousi / Sigsbee)

Same treatment as in-distribution targets, logged under the separate `inversion_ood` label —
never blended into the in-distribution aggregates. OOD SSIM exceeds the in-distribution mean:
no OOD cliff for the latent inversion.'''

T_OOD = '''\
rows = []
for (fm, k), g in fe.groupby(["fm_type", "kernel"]):
    rec = g[(g.init == OP_INIT) & (g.lr == OP_LR)]
    rows.append(dict(engine="MR" if fm == FM_MR else "SR", kernel="%dx%d" % (k, k),
                     ood_ssim="%.4f ± %.4f" % (rec.ood_ssim.mean(), rec.ood_ssim.std()),
                     ood_mse="%.6f ± %.6f" % (rec.ood_mse.mean(), rec.ood_mse.std()),
                     indist_ssim="%.4f" % rec.ssim.mean()))
pd.DataFrame(rows).set_index(["engine", "kernel"])'''

MD_CONCL = '''\
## Conclusions (frozen)

1. **MR 5×5 is the stronger inversion engine.** Over the full 180-run grids at e1000:
   SSIM 0.9204 ± 0.0161 vs SR-k3 0.8889 ± 0.0447 (MSE 0.000339 vs 0.000746). At the recommended
   recipe the seed-level gap is ~0.017 SSIM: MR reaches SSIM ≥ 0.90 on 92% of configs, SR on 62%.
2. **Latent init barely matters at converged budgets.** Across the 6-init × 3-lr recipe space the
   top recipes span < 0.003 SSIM per engine; no latent cycle-skipping is observed for either
   engine. LR=0.1 and 0.05 are equivalent.
3. **No OOD cliff.** OOD SSIM (~0.94 for both engines at the recommended recipe) *exceeds* the
   in-distribution mean — Marmousi/Sigsbee are not harder for the latent inversion (Sigsbee's
   salt concentrates MSE at few pixels while SSIM stays high).
4. **Recommendation for the campaign**: MR 5×5, `trained_lowres` init, lr=0.1, e1000 —
   SSIM 0.9285 (95% CI 0.9265–0.9305, 10 seeds), OOD SSIM ~0.944.
5. **SSIM 0.95 is out of reach for the current recipe space** (0% of runs in both engines);
   pushing the ≥0.9 tier into ~100% for SR is the remaining gap — kernel size (7×7/9×9/13×13
   MR grids) is the next lever, not the latent init.'''

MD_CAVEATS = '''\
## Caveats & reading notes

- **Single source of truth**: every number here comes from `encdec.highres.inversion.final.eval`
  (the rerun fleet). The legacy pilot experiment `encdec.highres.inversion` is reference/debug
  only and is deliberately not consumed.
- **All-example metric**: `inversion_mse/ssim_mean_test_set` average over ~99 held-out test
  examples (true versions); the `_test_set` suffix is a historical naming carry-over. The
  per-example values (`*_values`, 99 steps) feed the §4 distributions.
- **OOD** (`inversion_ood_*`) = Marmousi + Sigsbee true versions, separate label, never in the
  in-distribution aggregates. SSIM ranks OOD differently than MSE (Sigsbee's salt concentrates
  large errors at few pixels; Marmousi spreads small errors over fine texture).
- **Scope**: e1000 only; lr grid {0.05, 0.1, 0.5}; 10 seeds per engine; exactly one run per
  config cell (canary twins and crash orphans deleted after the campaign).
- Source: MLflow `encdec.highres.inversion.final.eval`, tags `fm.type` ∈ {AE_MR_A, AE_SR};
  kernels resolved from run names (`_k<n>_`).'''

TITLE = '''\
# FM Multiscale Campaign — Final Evaluation Report

Frozen evaluation of the latent-inversion recipe space for the multiscale foundation model
(MR 5×5) against the single-scale engine (SR 3×3): **10 seeds × 6 inits × 3 lrs, e1000,
all-example metric — 360 runs** in `encdec.highres.inversion.final.eval`.

Sections: engine comparison · recipe grid · best recipes with seed-level 95% CIs ·
per-example SSIM distributions vs the 0.7/0.8/0.9/0.95 reference lines · OOD · Conclusions.'''

cells = [
    md(TITLE),
    md("## 0 · Setup and data load"),
    code(SETUP),
    code(FETCH),
    md(MD_ENGINE), code(T_ENGINE),
    md(MD_RECIPE), code(T_GRID),
    md(MD_BEST), code(T_BEST),
    md(MD_HIST), code(HIST),
    md(MD_OOD), code(T_OOD),
    md(MD_CAVEATS), md(MD_CONCL),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = "notebooks/inversion_campaign_summary.ipynb"
with open(out, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", out, "with", len(cells), "cells")
