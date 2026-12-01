#!/usr/bin/env python3
"""Build the per-example analysis DEBUG notebook (auxiliary plots).

Companion to notebooks/inversion_campaign_summary.ipynb §5: exposes every
intermediate step of the example-difficulty heterogeneity analysis — split
audit, coverage, distributions, exception dissection, rank stability — so
each claim in the summary can be inspected visually.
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

MLFLOW_URI = "http://gr14sm02.ep.petrobras.com.br:31947/"
client = MlflowClient(tracking_uri=MLFLOW_URI)

FM_MR, FM_SR = "AE_MR_A", "AE_SR"
FE_EXP  = "encdec.highres.inversion.final.eval"
OP_INIT, OP_LR = "trained_lowres", "0.1"
SEEDS = [7, 79, 181, 307, 433, 571, 701, 853, 997, 1129]

RUN_PAT = re.compile(
    r"(?:REFIT__)?ENCDEC_INV_highres_k(?P<k>\\d+)_deeper_seed(?P<seed>\\d+)_(?P<init>.+)"
    r"_lr(?P<lr>[0-9.]+)_e(?P<ep>\\d+)_r(?P<refit>[0-9a-f]{8})(?:_|$)")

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

_hist_cache = {}
def hist_cache(run_id, key):
    if (run_id, key) not in _hist_cache:
        _hist_cache[(run_id, key)] = np.array(
            [mm.value for mm in client.get_metric_history(run_id, key)])
    return _hist_cache[(run_id, key)]

def parse_indexes(raw):
    return [int(x) for x in raw.strip()[1:-1].split()]'''

FETCH = '''\
# ---- resolve real example indices from the RELATED REFIT RUN -----------------
# Each inversion run's refit run logs `_x_test_indexes` (seeded split over the
# 1000-model file list). The builder's max_samples=-1 off-by-one drops the
# LAST test position of every split (100 -> 99) — reproduced explicitly.
full_ids, test_full, test_kept, test_dropped = {}, {}, {}, {}
for r in search_runs(FE_EXP):
    nm = dict(r.data.tags).get("mlflow.runName", "")
    m = RUN_PAT.match(nm)
    if not m or "_trained_lowres_lr0.1_" not in nm:
        continue
    seed, k = int(m.group("seed")), int(m.group("k"))
    refit8 = m.group("refit")
    exp_name = f"encdec.highres.refit.seed.{seed}"
    if refit8 not in full_ids:
        rr = search_runs(exp_name)
        full_ids[refit8] = [x.info.run_id for x in rr if x.info.run_id.startswith(refit8)][0]
        rp = dict(client.get_run(full_ids[refit8]).data.params)
        all_idx = parse_indexes(rp["_x_test_indexes"])
        test_full[seed]  = all_idx
        test_kept[seed]  = all_idx[:-1]
        test_dropped[seed] = all_idx[-1]

het_rows = []
for r in search_runs(FE_EXP):
    nm = dict(r.data.tags).get("mlflow.runName", "")
    m = RUN_PAT.match(nm)
    if not m or "_trained_lowres_lr0.1_" not in nm:
        continue
    seed, k = int(m.group("seed")), int(m.group("k"))
    eng = "SR" if k == 3 else "MR"
    mse_v = hist_cache(r.info.run_id, "inversion_mse_values")
    ssim_v = hist_cache(r.info.run_id, "inversion_ssim_values")
    assert len(mse_v) == len(test_kept[seed]), (len(mse_v), len(test_kept[seed]), nm)
    for pos, ri in enumerate(test_kept[seed]):
        het_rows.append(dict(seed=seed, example=ri, engine=eng, position=pos,
                             mse=mse_v[pos], ssim=ssim_v[pos]))
het = pd.DataFrame(het_rows)
print("units:", len(het), "| unique examples:", het.example.nunique())
print("test-split sizes (raw 100 -> kept 99, dropped last):")
for s in sorted(test_full):
    print(f"  seed {s}: {len(test_full[s])} -> {len(test_kept[s])} (dropped example_id {test_dropped[s]})")'''

MD_CURVES = '''\
## 1 · Per-example curves along the test set (seed 7)

The first inspection plot: seed 7's 99 test examples on the x-axis (real
example_id, sorted), **one curve per engine** for MSE (log scale) and SSIM.
Where the curves separate, the engines disagree about that example; where they
move together, difficulty is shared. The tall vertical excursions of the SR
curve against the flatter MR curve are the heterogeneity asymmetry seen in the
summary heatmap.'''

CURVES = '''\
s7 = het[het.seed == 7]
mse7  = s7.pivot_table(index="example", columns="engine", values="mse",  aggfunc="first").sort_index()
ssim7 = s7.pivot_table(index="example", columns="engine", values="ssim", aggfunc="first").sort_index()
fig, axes = plt.subplots(2, 1, figsize=(12.5, 6.8), sharex=True)
axes[0].plot(mse7.index, mse7.SR, "o-", ms=3.5, lw=1, color="#999999", label="SR (k=3)")
axes[0].plot(mse7.index, mse7.MR, "o-", ms=3.5, lw=1, color="#1f77b4", label="MR (k=5)")
axes[0].set_yscale("log"); axes[0].set_ylabel("per-example MSE")
axes[0].set_title("Seed 7 test set (99 examples) — recommended recipe (trained_lowres @ lr=0.1)", fontsize=10)
axes[0].legend(fontsize=8); axes[0].grid(alpha=.3, which="both")
axes[1].plot(ssim7.index, ssim7.SR, "o-", ms=3.5, lw=1, color="#999999", label="SR (k=3)")
axes[1].plot(ssim7.index, ssim7.MR, "o-", ms=3.5, lw=1, color="#1f77b4", label="MR (k=5)")
axes[1].set_ylabel("per-example SSIM")
axes[1].set_xlabel("example_id (split position, _x_test_indexes)")
axes[1].legend(fontsize=8, loc="lower right"); axes[1].grid(alpha=.3)
fig.tight_layout(); plt.show()
print("seed 7 paired agreement across the 99 examples: Spearman rho MSE=%.3f | SSIM=%.3f" % (
    stats.spearmanr(mse7.SR, mse7.MR).statistic, stats.spearmanr(ssim7.SR, ssim7.MR).statistic))
print("seed 7 means: SR mse=%.4g ssim=%.4f | MR mse=%.4g ssim=%.4f | MR wins MSE on %d/99 examples" % (
    mse7.SR.mean(), ssim7.SR.mean(), mse7.MR.mean(), ssim7.MR.mean(), int((mse7.MR < mse7.SR).sum())))'''

MD_COVERAGE = '''\
## 2 · Split coverage — which examples does each seed test?

Each seed's split selects 100 of the 1000 models (seed-shuffled); the off-by-one
keeps 99. Across 10 seeds ≈ 990 of 1000 examples are covered (~1 test per example),
so per-example "mean over seeds" is essentially a single-seed value — the sparse
coverage that limits within-engine rank-agreement checks.'''

COVERAGE = '''\
cov = het.pivot_table(index="example", columns="seed", values="mse", aggfunc="count")
cov_mat = pd.DataFrame(0, index=range(1000), columns=SEEDS, dtype=int)
for s in SEEDS:
    ex = test_kept[s]
    cov_mat.loc[ex, s] = 1
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6),
                         gridspec_kw={"width_ratios": [3, 1.2]})
axes[0].imshow(cov_mat.T.values, aspect="auto", cmap="Greys", interpolation="none")
axes[0].set_yticks(range(len(SEEDS)), SEEDS)
axes[0].set_xlabel("real example index (model_<n>.npy number - 1)")
axes[0].set_ylabel("seed")
axes[0].set_title("test-split coverage: dark = example tested by that seed", fontsize=9)
counts = cov_mat.sum(axis=1)
axes[1].hist(counts.values, bins=range(0, int(counts.max()) + 2), color="#1f77b4", alpha=.8)
axes[1].set_xlabel("# seeds testing the example"); axes[1].set_ylabel("# examples")
axes[1].set_title("coverage multiplicity", fontsize=9)
axes[1].grid(alpha=.3)
fig.tight_layout(); plt.show()
print("examples never tested:", int((counts == 0).sum()),
      "| tested once:", int((counts == 1).sum()),
      "| tested 2+: ", int((counts >= 2).sum()))'''

MD_DIST = '''\
## 3 · Per-example error distributions per engine

The ×18 spread across units, per engine. Log-scale boxes/violins + the
MR/SR ratio per unit: the ratio concentrates below 1 (MR wins), with the
>1 exceptions in the low-ratio tail.'''

DIST = '''\
fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
for ax, (eng, color) in zip(axes[:2], [("SR", "#999999"), ("MR", "#1f77b4")]):
    v = np.log10(het[het.engine == eng].mse)
    ax.violinplot(v, showmedians=True)
    ax.set_xticks([1], [eng]); ax.set_ylabel("log10 per-example MSE")
    ax.set_title(f"{eng}: log10 MSE ± spread (x{10**v.max()/10**v.min():.0f} total)", fontsize=9)
    ax.grid(alpha=.3)
ratio = het.pivot_table(index=["seed", "example"], columns="engine",
                        values="mse", aggfunc="first")
r = ratio.MR / ratio.SR
axes[2].hist(np.log10(r), bins=40, color="#2ca02c", alpha=.8)
axes[2].axvline(0, color="k", ls="--", lw=1)
axes[2].set_xlabel("log10 (MR MSE / SR MSE)")
axes[2].set_title(f"MR/SR ratio per unit — below 0: MR wins ({(r<1).mean()*100:.1f}%)", fontsize=9)
axes[2].grid(alpha=.3)
fig.tight_layout(); plt.show()'''

MD_EXC = '''\
## 4 · Dissecting the SR-won exceptions

The ~2.4% of units where SR beats MR on MSE: are they the easiest examples
(both engines near-perfect, difference = noise)? Each row below is one
exception; the overlay shows where they sit in the global MSE distribution.'''

EXC = '''\
paired = het.pivot_table(index=["seed", "example"], columns="engine",
                         values=["mse", "ssim"], aggfunc="first")
paired.columns = ["_".join(c) for c in paired.columns]
exc = paired[paired.mse_SR < paired.mse_MR].copy()
exc["ssim_MR_also_won"] = exc.ssim_MR > exc.ssim_SR
fig, ax = plt.subplots(figsize=(7.4, 4.4))
ax.loglog(paired.mse_SR, paired.mse_MR, ".", ms=3, alpha=.35, color="#bbbbbb",
          label="all units")
ax.loglog(exc.mse_SR, exc.mse_MR, "o", ms=5, color="#d62728", label=f"SR-won exceptions ({len(exc)})")
lims = [paired.mse_SR.min() * .8, paired.mse_SR.max() * 1.3]
ax.plot(lims, lims, "k--", lw=1, label="parity")
ax.set_xlabel("SR per-example MSE"); ax.set_ylabel("MR per-example MSE")
ax.set_title("Where SR wins: concentrated at the easy end", fontsize=10)
ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8)
fig.tight_layout(); plt.show()
print("exceptions:", len(exc),
      "| SSIM also won by SR: %d (%.0f%%)" % ((~exc.ssim_MR_also_won).sum(),
                                              100 * (~exc.ssim_MR_also_won).mean()),
      "| SR MSE of exceptions: median %.3g vs overall median %.3g" % (
          exc.mse_SR.median(), paired.mse_SR.median()))
exc.round(6).head(12)'''

MD_RANK = '''\
## 5 · Rank stability — how comparable are two seeds of the same engine?

Different seeds test different example subsets (overlap ≈ 10 examples per
seed pair), so within-engine rank agreement is measurable only on the small
shared subsets. The scatter shows per-example MSE for one seed pair on their
shared examples; the table reports all pairs.'''

RANK = '''\
rows = []
ex_by_seed = het.groupby("seed").apply(lambda g: g[g.engine == "SR"].set_index("example").mse)
for i, s1 in enumerate(SEEDS):
    for s2 in SEEDS[i + 1:]:
        shared = ex_by_seed[s1].index.intersection(ex_by_seed[s2].index)
        if len(shared) < 4:
            rows.append(dict(seed1=s1, seed2=s2, shared=len(shared), rho=np.nan))
            continue
        rho = stats.spearmanr(ex_by_seed[s1].loc[shared], ex_by_seed[s2].loc[shared]).statistic
        rows.append(dict(seed1=s1, seed2=s2, shared=len(shared), rho=round(rho, 3)))
rk = pd.DataFrame(rows)
print("SR seed-pair rank agreement on SHARED examples (small n!):")
print(rk.to_string(index=False))
print("\\nmedian shared examples per pair:", int(rk.shared.median()),
      "| median rho: %.3f" % rk.rho.median())'''

MD_HEAT = '''\
## 6 · Full heatmap — all 20 runs × real example index (sparse coverage visible)

Rows sorted by engine then seed; white gaps = examples not in that seed's test
set. The x-axis is the real example index (0..999).'''

HEAT = '''\
order = het.sort_values(["engine", "seed"])
engines = list(order.engine.unique())
runs_order = []
for e in engines:
    for s in SEEDS:
        g = order[(order.engine == e) & (order.seed == s)]
        if len(g):
            runs_order.append((e, s))
ex_sorted = sorted(het.example.unique())
mat = np.full((len(runs_order), len(ex_sorted)), np.nan)
pos_ex = {e: i for i, e in enumerate(ex_sorted)}
for (e, s), g in order.groupby(["engine", "seed"]):
    ri = runs_order.index((e, s))
    for _, row in g.iterrows():
        mat[ri, pos_ex[row.example]] = np.log10(row.mse)
fig, ax = plt.subplots(figsize=(12.5, 4.6))
im = ax.imshow(mat, aspect="auto", cmap="viridis")
ax.set_yticks(range(len(runs_order)),
              ["%s %d" % (e, s) for e, s in runs_order], fontsize=7)
ax.set_xlabel("real example index (model_<n>.npy number - 1)")
ax.set_title("per-example log10(MSE) — recommended recipe (trained_lowres @ lr=0.1)\\n"
             "white = example not in that run's test set", fontsize=9)
fig.colorbar(im, ax=ax, pad=0.01, label="log10 MSE")
fig.tight_layout(); plt.show()'''

MD_INIT = '''\
## 7 · Init sensitivity — does the difficulty structure depend on the starting point?

`trained_lowres_train` encodes the suave3 (lowres) of TRAIN example `LATENT_IDX` as the
shared starting latent for every target — zero target knowledge. (Note: the plain
`trained_lowres` mode **ignores** `LATENT_IDX` by design — it starts each target from its
own lowres version.) The recommended recipe was re-run with the init moved from example 10
(fleet baseline) to example 500 (`encdec.highres.inversion.init-sensitivity`), same seeds ⇒
same test splits ⇒ positional pairing of the 99 per-example values is exact.'''

INIT_FETCH = '''\\\n
IS_EXP = "encdec.highres.inversion.init-sensitivity"

def hist_sorted(run_id, key):
    h = client.get_metric_history(run_id, key)
    return np.array([m.value for m in sorted(h, key=lambda m: m.step)])

def find_run(exp_name, name_sub):
    for r in search_runs(exp_name):
        nm = dict(r.data.tags).get("mlflow.runName", "")
        if name_sub in nm:
            return r
    raise LookupError(name_sub)

pairs = {}
for eng, k, seed in [("SR", 3, 1129), ("MR", 5, 701)]:
    sub = f"_k{k}_deeper_seed{seed}_trained_lowres_train_lr0.1_"
    r500 = find_run(IS_EXP, sub)
    r10  = find_run(FE_EXP,  sub)
    pairs[eng] = dict(
        mse500=hist_sorted(r500.info.run_id, "inversion_mse_values"),
        mse10=hist_sorted(r10.info.run_id, "inversion_mse_values"),
        ssim500=hist_sorted(r500.info.run_id, "inversion_ssim_values"),
        ssim10=hist_sorted(r10.info.run_id, "inversion_ssim_values"))
    assert len(pairs[eng]["mse500"]) == len(pairs[eng]["mse10"]) == 99
print("paired 99-example test sets: trained_lowres_train @ example 500 vs 10")'''

INIT_PLOT = '''\\\n
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
for ax, (eng, color) in zip(axes, [("SR", "#777777"), ("MR", "#1f77b4")]):
    d = pairs[eng]
    ax.loglog(d["mse10"], d["mse500"], ".", ms=5, color=color)
    lims = [min(d["mse10"].min(), d["mse500"].min()) * .8,
            max(d["mse10"].max(), d["mse500"].max()) * 1.25]
    ax.plot(lims, lims, "k--", lw=1, label="parity")
    rho = stats.spearmanr(d["mse500"], d["mse10"]).statistic
    wins = int((d["mse500"] < d["mse10"]).sum())
    ax.set_xlabel("per-example MSE — init example 10 (fleet)")
    ax.set_ylabel("per-example MSE — init example 500")
    ax.set_title("%s: Spearman rho=%.3f | init500 wins %d/99\\nmean %.4g (500) vs %.4g (10)" % (
        eng, rho, wins, d["mse500"].mean(), d["mse10"].mean()), fontsize=9)
    ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8)
fig.suptitle("Init sensitivity — trained_lowres_train @ example 500 vs 10 (same seed ⇒ same split)", fontsize=10.5)
fig.tight_layout(); plt.show()

rows = []
for eng in ("SR", "MR"):
    d = pairs[eng]
    rows.append(dict(engine=eng,
                     mse500=round(d["mse500"].mean(), 8), mse10=round(d["mse10"].mean(), 8),
                     ssim500=round(d["ssim500"].mean(), 4), ssim10=round(d["ssim10"].mean(), 4),
                     rho_mse=round(stats.spearmanr(d["mse500"], d["mse10"]).statistic, 3),
                     rho_ssim=round(stats.spearmanr(d["ssim500"], d["ssim10"]).statistic, 3),
                     init500_wins="%d/99" % int((d["mse500"] < d["mse10"]).sum()),
                     spread500="x%.0f" % (d["mse500"].max() / d["mse500"].min()),
                     spread10="x%.0f" % (d["mse10"].max() / d["mse10"].min())))
pd.DataFrame(rows)'''

TITLE = '''\
# DEBUG — Per-example analysis aux plots

Companion to `inversion_campaign_summary.ipynb` §5. Every intermediate of the
example-difficulty heterogeneity analysis, for inspection: the per-example
MSE/SSIM curves (seed 7), split resolution and the off-by-one, coverage,
distributions, the SR-won exceptions, rank stability across seeds, and the full
sparse-coverage heatmap. Data: the recommended recipe (`trained_lowres @
lr=0.1`, e1000) of the final-eval fleet — real example indices from each run's
related refit run (`_x_test_indexes`).'''

cells = [
    md(TITLE),
    md("## 0 · Setup and unit resolution"),
    code(SETUP),
    code(FETCH),
    md(MD_CURVES), code(CURVES),
    md(MD_COVERAGE), code(COVERAGE),
    md(MD_DIST), code(DIST),
    md(MD_EXC), code(EXC),
    md(MD_RANK), code(RANK),
    md(MD_HEAT), code(HEAT),
    md(MD_INIT), code(INIT_FETCH), code(INIT_PLOT),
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

out = "notebooks/debug_per_example_analysis.ipynb"
with open(out, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", out, "with", len(cells), "cells")
