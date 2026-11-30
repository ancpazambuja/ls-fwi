#!/usr/bin/env python3
"""One-off generator: notebooks/inversion_campaign_summary.ipynb.

The notebook is LIVE (pulls everything from MLflow at execution time), so it
does not need regeneration — only re-execution. This script exists just to
assemble it cleanly.
"""
import json, uuid

def code(src): return {"cell_type": "code", "id": uuid.uuid4().hex[:8], "metadata": {}, "execution_count": None, "outputs": [], "source": src}
def md(src):   return {"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {}, "source": src}

SETUP = '''\
import os, re
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mlflow.tracking import MlflowClient
from mlflow.entities import ViewType

MLFLOW_URI = "http://gr14sm02.ep.petrobras.com.br:31947/"  # root URI; MlflowClient appends /api/2.0/mlflow
client = MlflowClient(tracking_uri=MLFLOW_URI)

# ---- campaign scope ---------------------------------------------------------
FM_MR, FM_SR = "AE_MR_A", "AE_SR"
KERNELS = [3, 5, 7, 9, 13]          # full campaign; sections auto-extend
SEEDS   = [7, 79, 571]              # pilot seeds (campaign adds 7 more per kernel)
LRS     = ["0.001", "0.01", "0.1", "0.5", "1.0"]
INITS   = ["random", "randomn", "zeros", "trained", "trained_lowres", "trained_lowres_train"]
EPS     = [50, 100, 500, 1000]
OP_LR, OP_EP = "0.1", 1000          # grid-selected operating point
INV_EXP = "encdec.highres.inversion"
REFIT_EXP_PREFIX = "encdec.highres.refit.seed."
SR_WINNER_LR = {3: "0.01", 5: "0.0005", 7: "0.0005", 9: "0.0001", 13: "0.0001"}  # SR gs winners

def all_refit_experiments():
    return sorted(e.name for e in client.search_experiments(view_type=ViewType.ACTIVE_ONLY)
                  if e.name.startswith(REFIT_EXP_PREFIX))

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
'''

FETCH = '''\
# ---- fetch + parse ----------------------------------------------------------
# Inversion run label:
#   MR: ENCDEC_INV_highres_k5_deeper_seed571_<init>_lr<lr>_e<ep>_r<refit8>...
#   SR: REFIT__ENCDEC_INV_highres_deeper_seed571_<init>_lr<lr>_e<ep>_r<refit8>...
RUN_PAT = re.compile(
    r"(?:REFIT__)?ENCDEC_INV_highres(?:_k(?P<k>\\d+))?_deeper_seed(?P<seed>\\d+)_(?P<init>.+)"
    r"_lr(?P<lr>[0-9.]+)_e(?P<ep>\\d+)_r(?P<refit>[0-9a-f]{8})(?:_|$)")
KX_PAT = re.compile(r"_(\\d+)x\\d+_")

# kernel per refit short-id (SR refit names carry "<n>x<n>"; MR labels carry _k<n>_)
refit_kernel = {}
for s in SEEDS:
    for r in search_runs(f"encdec.highres.refit.seed.{s}"):
        t = dict(r.data.tags)
        if t.get("fm.type") != FM_SR:
            continue
        m = KX_PAT.search(t.get("mlflow.runName", ""))
        if m:
            refit_kernel[r.info.run_id[:8]] = int(m.group(1))

rows = []
for r in search_runs(INV_EXP):
    t = dict(r.data.tags)
    fm = t.get("fm.type")
    if fm not in (FM_MR, FM_SR):
        continue
    m = RUN_PAT.match(t.get("mlflow.runName", ""))
    if not m:
        continue
    mv = r.data.metrics
    k = int(m.group("k")) if m.group("k") else refit_kernel.get(m.group("refit"))
    rows.append(dict(
        fm_type=fm, kernel=k, seed=int(m.group("seed")), init=m.group("init"),
        lr=m.group("lr"), epochs=int(m.group("ep")), refit8=m.group("refit"),
        mse=mv.get("inversion_mse_mean_test_set"),
        ssim=mv.get("inversion_ssim_mean_test_set"),
        ood_mse=mv.get("inversion_ood_mse_mean_test_set"),
        ood_ssim=mv.get("inversion_ood_ssim_mean_test_set"),
        status=r.info.status, start=r.info.start_time, run_id=r.info.run_id))
inv = pd.DataFrame(rows).sort_values("start").drop_duplicates(
    subset=["fm_type", "seed", "init", "lr", "epochs", "refit8"], keep="last")
inv = inv[inv.status == "FINISHED"].drop(columns="status")

print("inversion runs loaded:", len(inv))
print(inv.groupby(["fm_type", "kernel"]).size().rename("n_runs").to_frame().T)

# ---- refit runs (both engines): AE quality + cost per kernel ----------------
# SR refit names carry "<n>x<n>"; MR refit names too ("REFIT_high_5x5_...").
# MSE compared: SR mse_mean_test_set (single-scale test) vs MR fm_mse_test_true
# (true-version slice of the 4x stack) — same Examples, true models only.
refit_rows = []
for ename in all_refit_experiments():
    seed = int(ename.rsplit(".", 1)[1])
    for r in search_runs(ename):
        t = dict(r.data.tags); fm = t.get("fm.type")
        if fm not in (FM_MR, FM_SR):
            continue
        m = KX_PAT.search(t.get("mlflow.runName", ""))
        if not m:
            continue
        mv = r.data.metrics
        mse = mv.get("fm_mse_test_true") if fm == FM_MR else mv.get("mse_mean_test_set")
        if mse is None:
            continue
        dur = (r.info.end_time - r.info.start_time) / 3.6e6 if r.info.end_time else np.nan
        refit_rows.append(dict(fm_type=fm, kernel=int(m.group(1)), seed=seed,
                               lr=dict(r.data.params).get("lr"), mse=mse,
                               hours=dur, start=r.info.start_time, run_id=r.info.run_id))
refits = pd.DataFrame(refit_rows).sort_values("start").drop_duplicates(
    subset=["fm_type", "kernel", "seed"], keep="last")
print("refit runs loaded (dedup per engine/kernel/seed):", len(refits))
print(refits.groupby(["fm_type", "kernel"]).size().rename("n").to_frame().T)

def seed_mean(df, col):
    """mean over refit seeds of a per-run metric"""
    d = df[df[col].notna()]
    return d.groupby(["init", "lr", "epochs"])[col].mean().reset_index()

def pivot(df, col, index="init", columns="lr", query=None):
    d = seed_mean(df[df[col].notna()], col)
    if query:
        d = d.query(query)
    return d.pivot(index=index, columns=columns, values=col).reindex(
        index=[i for i in INITS if i in set(d.init)],
        columns=[c for c in (LRS if columns == "lr" else EPS) if c in set(d[columns])])
'''

MD_T1 = '''\
## 1 · Operating-point sweep — learning rate (e1000, seeds averaged)

In-distribution final metric `inversion_mse_mean_test_set` (Examples 1, 10, 20, true versions).
lr=0.1 is the best operating point for **every** init — the SR-proven value transfers to MR.
lr=0.001 (the launcher default) is a trap; 0.5/1.0 degrade.'''

T1 = '''\
t1 = pivot(inv[(inv.fm_type == FM_MR) & (inv.epochs == OP_EP)], "mse")
t1.round(6)'''

PLOT_LR = '''\
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for init in INITS:
    if init in t1.index:
        ax.plot(t1.columns.astype(float), t1.loc[init], marker="o", label=init)
ax.axvline(0.1, color="k", ls="--", lw=1, alpha=.6)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("latent Adam lr"); ax.set_ylabel("in-dist inversion MSE (seeds avg)")
ax.set_title("MR inversion — lr sweep at e%d (kernels: %s)" % (
    OP_EP, sorted(inv[inv.fm_type == FM_MR].kernel.dropna().unique().astype(int))))
ax.grid(alpha=.3); ax.legend(fontsize=8); fig.tight_layout(); plt.show()'''

MD_T2 = '''## 2 · Convergence — epoch budget at lr=0.1

Most of the gain is in by e500; e1000 buys the last ~3%.'''

T2 = '''\
t2 = pivot(inv[(inv.fm_type == FM_MR) & (inv.lr == OP_LR)], "mse", columns="epochs")
t2.round(6)'''

PLOT_EP = '''\
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for init in INITS:
    if init in t2.index:
        ax.plot(t2.columns, t2.loc[init], marker="o", label=init)
ax.set_yscale("log")
ax.set_xlabel("latent-optimization epochs"); ax.set_ylabel("in-dist inversion MSE (seeds avg)")
ax.set_title("MR inversion — epoch budget at lr=0.1")
ax.grid(alpha=.3); ax.legend(fontsize=8); fig.tight_layout(); plt.show()'''

MD_ABL = '''\
## 3 · Init ablation — smoothness of the start vs knowledge of the target

At the converged operating point (lr=0.1, e1000) the init barely matters: every sane init lands
within ±5% (0.000191–0.000202); uniform `random` is the only pathology. There is no basin
trapping ("cycle skipping") to avoid in the latent landscape. The smooth-start advantage
(`trained_lowres*`, `zeros`, `randomn`) shows up only at tight budgets (e50).'''

T3 = '''\
op = inv[(inv.fm_type == FM_MR) & (inv.lr == OP_LR) & (inv.epochs == OP_EP)]
t3 = op.groupby("init")[["mse", "ssim", "ood_mse", "ood_ssim"]].mean()\\
       .reindex(INITS).round(6)
t3'''

PLOT_INIT = '''\
fig, ax = plt.subplots(figsize=(7.2, 4.0))
x = np.arange(len(t3.index)); w = 0.4
ax.bar(x - w/2, t3.mse,   w, label="in-dist ({1,10,20})")
ax.bar(x + w/2, t3.ood_mse, w, label="OOD (Marmousi+Sigsbee)")
ax.set_yscale("log")
ax.set_xticks(x); ax.set_xticklabels(t3.index, rotation=20, ha="right", fontsize=8)
ax.set_ylabel("inversion MSE (seeds avg)"); ax.set_title("Init ablation at the operating point (lr=0.1, e1000)")
ax.grid(alpha=.3, axis="y"); ax.legend(); fig.tight_layout(); plt.show()'''

MD_OOD = '''\
## 4 · OOD inversion (Marmousi / Sigsbee)

OOD targets are inverted with the identical treatment but logged under the separate
`inversion_ood` label — never blended into the final in-distribution aggregates.
Smooth inits keep a small OOD edge at aggressive lrs (0.5/1.0).'''

T4 = '''\
t4 = pivot(inv[(inv.fm_type == FM_MR) & (inv.epochs == OP_EP)], "ood_mse")
t4.round(6)'''

MD_VS = '''\
## 5 · MR vs SR — as far as the data allows

Comparable today: **(a) refit quality** — reconstruction of the TRUE test models, SR per kernel at
its gs-winner lr vs MR 5×5; **(b) inversion** at the same operating point (lr=0.1, e1000).
**Not comparable (MR-only):** OOD inversions and the latent-space smoothness diagnostics — SR has
no suave ladder and predates the OOD reporting. Known confound: the engines differ in refit data
(4× multiscale rows vs single scale) and gs-chosen lr (MR 0.01 vs SR 0.0005 for 5×5).'''

REFIT_TABLE = '''\
qual = []
for (fm, k), g in refits.groupby(["fm_type", "kernel"]):
    if fm == FM_SR:
        g = g[g.lr == SR_WINNER_LR.get(int(k))]
        if g.empty:
            continue
    qual.append(dict(engine="MR" if fm == FM_MR else "SR", kernel=int(k), n_refits=len(g),
                     mse=g.mse.mean(), hours=g.hours.mean()))
qual = pd.DataFrame(qual).sort_values(["engine", "kernel"]).set_index(["engine", "kernel"])
qual.round(6)'''

PLOT_REFIT = '''\
fig, ax = plt.subplots(figsize=(7.2, 4.0))
srq = qual.xs("SR", level="engine")
ax.bar(["%dx%d" % (int(k), int(k)) for k in srq.index], srq.mse.values,
       color="#999999", label="SR refits (gs-winner lr)")
for k, row in qual.xs("MR", level="engine").iterrows():
    ax.axhline(row.mse, color="#1f77b4", ls="--", lw=1.5,
               label="MR %dx%d (fm_mse_test_true)" % (int(k), int(k)))
ax.set_yscale("log")
ax.set_ylabel("test reconstruction MSE (seeds avg)")
ax.set_title("Refit quality per kernel — SR vs MR")
ax.grid(alpha=.3, axis="y"); ax.legend(fontsize=8)
fig.tight_layout(); plt.show()'''

MD_VS_INV = '''\
### 5b · Inversion at the operating point (lr=0.1, e1000)

SR sweep (240 runs, single-scale engines) vs the MR pilot (multiscale FM), same metric, same three
target Examples. SR has no suave/ladder concept — its `trained` init encodes a full-resolution
different Example, the concept MR's `trained_lowres_train` isolates in smooth form.'''

T5 = '''\
sr = inv[(inv.fm_type == FM_SR) & (inv.lr == OP_LR) & (inv.epochs == OP_EP)]
rows = []
for k, g in sr.groupby("kernel"):
    for init in ["random", "randomn", "zeros", "trained"]:
        v = g[g.init == init].mse.mean()
        if not np.isnan(v):
            rows.append(dict(engine="SR %dx%d" % (int(k), int(k)), init=init, mse=v))
for init in INITS:
    v = op[op.init == init].mse.mean()
    if not np.isnan(v):
        rows.append(dict(engine="MR 5x5", init=init, mse=v))
t5 = pd.DataFrame(rows)
n_sr = int(t5.engine.str.startswith("SR").sum())
colors = ["#999999"] * n_sr + ["#1f77b4"] * (len(t5) - n_sr)
fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.bar(range(len(t5)), t5.mse, color=colors)
ax.axhline(t5[t5.engine == "MR 5x5"].mse.min(), color="#1f77b4", ls="--", lw=1)
ax.set_yscale("log")
ax.set_xticks(range(len(t5)))
ax.set_xticklabels(["%s\\n%s" % (r.engine, r.init) for r in t5.itertuples()],
                   rotation=60, ha="right", fontsize=6.5)
ax.set_ylabel("inversion MSE (lr=0.1, e1000)")
ax.set_title("MR vs SR at the same operating point")
ax.grid(alpha=.3, axis="y"); fig.tight_layout(); plt.show()
t5.groupby("engine").mse.min().round(6)'''

MD_CAMP = '''\
## 6 · Per-kernel campaign view — inversions (auto-extends)

Inversion bests per kernel, seeds averaged. This section renders whatever kernels exist in MLflow.
Today: the 5×5 pilot. As the campaign's per-kernel inversions land (3×3, 7×7, 9×9, 13×13),
they appear here without notebook changes.'''

CAMP = '''\
mr = inv[inv.fm_type == FM_MR]
campaign = []
for k in sorted(mr.kernel.dropna().unique()):
    g = mr[mr.kernel == k]
    gg = g.groupby(["init", "lr", "epochs"])[["mse", "ood_mse"]].mean().reset_index()
    best = gg.loc[gg.mse.idxmin()]
    bood = gg.loc[gg.ood_mse.idxmin()]
    campaign.append(dict(kernel=int(k), n_runs=len(g),
                         best_mse=best.mse, best_init=best.init, best_lr=best.lr, best_ep=int(best.epochs),
                         best_ood_mse=bood.ood_mse, best_ood_init=bood.init, best_ood_lr=bood.lr))
camp = pd.DataFrame(campaign).set_index("kernel")
camp.round(6)'''

MD_CAVEATS = '''\
## Caveats & reading notes

- **Scope of this notebook: inversions only.** Refit data appears solely as the SR-vs-MR quality
  baseline (§5a); gs/inference summaries (e.g., the latent-space smoothness study) are separate
  future artifacts.
- **Final metrics** (`inversion_mse_*_test_set`) cover only the three inverted in-distribution
  Examples {1, 10, 20} (true versions) — the `_test_set` suffix is a historical naming carry-over.
- **OOD** (`inversion_ood_*`) = Marmousi + Sigsbee true versions, separate label, never in the
  final aggregates. For the OOD models SSIM ranks differently than MSE (Sigsbee's salt concentrates
  large errors at few pixels; Marmousi spreads small errors over fine texture).
- **Refit comparison (§5a)**: SR `mse_mean_test_set` (single-scale test) vs MR `fm_mse_test_true`
  (true-version slice of the 4× stack) — same Examples, true models only. SR refits include
  duplicate launches (~20 runs/kernel); deduplicated to the latest per (kernel, seed).
- Seeds averaged: pilot refits 7 / 79 / 571 (MR 5×5 gs winner lr=0.01). The SR engines used their
  own per-kernel gs winners (0.0005 for 5×5) — engine comparison, not a controlled refit ablation.
- Inversions at lr=0.1: converged by e500; e50/e100 at lr=0.1 are mid-flight values, not operating points.
- Source: MLflow `encdec.highres.inversion` (+ refit experiments for §5a), tags `fm.type` ∈
  {AE_MR_A, AE_SR}; kernels resolved from run names (`<n>x<n>`, MR labels `_k<n>_`).'''

cells = [
    md("# FM Multiscale Campaign — Inversion Summary\n\n"
       "Live summary of the latent-inversion grid for the multiscale foundation model (MR),\n"
       "planned to cover **the whole campaign (all kernel sizes: 3×3, 5×5, 7×7, 9×9, 13×13)**.\n"
       "Sections read MLflow at execution time and auto-extend as each kernel's\n"
       "gs → refits → inversions land. Today: the 5×5 pilot grid (360 runs)."),
    md("## 0 · Setup and data load"),
    code(SETUP),
    code(FETCH),
    md(MD_T1), code(T1), code(PLOT_LR),
    md(MD_T2), code(T2), code(PLOT_EP),
    md(MD_ABL), code(T3), code(PLOT_INIT),
    md(MD_OOD), code(T4),
    md(MD_VS), code(REFIT_TABLE), code(PLOT_REFIT),
    md(MD_VS_INV), code(T5),
    md(MD_CAMP), code(CAMP),
    md(MD_CAVEATS),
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
