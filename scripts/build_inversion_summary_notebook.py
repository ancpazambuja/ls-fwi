#!/usr/bin/env python3
"""Generator: notebooks/inversion_campaign_summary.ipynb (final plan, 2026-11-30).

Agreed plan: monitor now / frozen report at end; kernel-aware sections from
day one; SSIM in tables (plots MSE-only); mean ± std in tables, per-seed dots
later; §6 kernel-trend figure (fixed recipe + best-per-kernel reads) and
per-kernel recommended recipes with OOD-disagreement flags; §5a refit baseline
kept as context; written Conclusions added only at the freeze.

The notebook is LIVE (reads MLflow at execution) — re-execute, don't regenerate,
unless the structure itself changes.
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
FIX_INIT    = "trained_lowres"      # fixed-recipe read of the kernel-trend figure
INV_EXP = "encdec.highres.inversion"
FE_EXP  = "encdec.highres.inversion.final.eval"
REFIT_EXP_PREFIX = "encdec.highres.refit.seed."
SR_WINNER_LR = {3: "0.01", 5: "0.0005", 7: "0.0005", 9: "0.0001", 13: "0.0001"}  # SR gs winners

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

def all_refit_experiments():
    return sorted(e.name for e in client.search_experiments(view_type=ViewType.ACTIVE_ONLY)
                  if e.name.startswith(REFIT_EXP_PREFIX))

def fmt_ms(mean, std, nd=6):
    """'mean ± std' string table (std NaN -> 0)"""
    return mean.round(nd).astype(str) + " ± " + std.fillna(0.0).round(nd).astype(str)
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
for ename in all_refit_experiments():
    for r in search_runs(ename):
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

print("inversion runs loaded:", len(inv))
print(inv.groupby(["fm_type", "kernel"]).size().rename("n_runs").to_frame().T)
print("refit runs loaded (dedup per engine/kernel/seed):", len(refits))
print(refits.groupby(["fm_type", "kernel"]).size().rename("n").to_frame().T)

# ---- kernel-aware aggregation helpers ---------------------------------------
def pivots(df, col, columns="lr", epochs=None, lr=None):
    """{kernel: (mean_table init×cols, std_table)} — seeds averaged per kernel."""
    d = df[df[col].notna()]
    if epochs is not None:
        d = d[d.epochs == epochs]
    if lr is not None:
        d = d[d.lr == lr]
    cols = LRS if columns == "lr" else EPS
    out = {}
    for k, g in d.groupby("kernel"):
        mean = g.groupby(["init", columns])[col].mean().unstack()
        std  = g.groupby(["init", columns])[col].std().unstack()
        idx  = [i for i in INITS if i in set(mean.index)]
        cs   = [c for c in cols if c in set(mean.columns)]
        out[int(k)] = (mean.reindex(index=idx, columns=cs), std.reindex(index=idx, columns=cs))
    return out

def small_multiples(pvs, plot_fn, ylabel, suptitle, logy=True, figsize_w=4.6):
    ks = sorted(pvs)
    fig, axes = plt.subplots(1, len(ks), figsize=(figsize_w * len(ks), 3.9),
                             squeeze=False, sharey=True)
    for i, (ax, k) in enumerate(zip(axes[0], ks)):
        plot_fn(ax, *pvs[k])
        ax.set_title("kernel %dx%d" % (k, k), fontsize=10)
        ax.grid(alpha=.3)
        if logy:
            ax.set_yscale("log")
        if i == len(ks) - 1:
            ax.legend(fontsize=7)
    axes[0][0].set_ylabel(ylabel)
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    plt.show()
'''

MD_T1 = '''\
## 1 · Operating-point sweep — learning rate (e1000, seeds averaged)

In-distribution final metric `inversion_mse_mean_test_set` (Examples 1, 10, 20, true versions),
**mean ± std over refit seeds, per kernel** (kernel-aware: one panel per kernel as they land).
lr=0.1 is the best operating point for **every** init — the SR-proven value transfers to MR.
lr=0.001 (the launcher default) is a trap; 0.5/1.0 degrade.'''

T1 = '''\
p1 = pivots(inv[(inv.fm_type == FM_MR) & (inv.epochs == OP_EP)], "mse")
pd.concat({k: fmt_ms(m, s) for k, (m, s) in sorted(p1.items())}, names=["kernel"])'''

PLOT_LR = '''\
def _lr_lines(ax, mean, std):
    ax.axvline(0.1, color="k", ls="--", lw=1, alpha=.6)
    for init in INITS:
        if init in mean.index:
            ax.plot(mean.columns.astype(float), mean.loc[init], marker="o", label=init)
    ax.set_xscale("log")
    ax.set_xlabel("latent Adam lr")

small_multiples(p1, _lr_lines, "in-dist inversion MSE (seeds avg)",
                "MR inversion — lr sweep at e%d" % OP_EP)'''

MD_T2 = '''## 2 · Convergence — epoch budget at lr=0.1

Most of the gain is in by e500; e1000 buys the last ~3%.'''

T2 = '''\
p2 = pivots(inv[(inv.fm_type == FM_MR) & (inv.lr == OP_LR)], "mse", columns="epochs")
pd.concat({k: fmt_ms(m, s) for k, (m, s) in sorted(p2.items())}, names=["kernel"])'''

PLOT_EP = '''\
def _ep_lines(ax, mean, std):
    for init in INITS:
        if init in mean.index:
            ax.plot(mean.columns, mean.loc[init], marker="o", label=init)
    ax.set_xlabel("latent-optimization epochs")

small_multiples(p2, _ep_lines, "in-dist inversion MSE (seeds avg)",
                "MR inversion — epoch budget at lr=0.1")'''

MD_ABL = '''\
## 3 · Init ablation — smoothness of the start vs knowledge of the target

At the converged operating point (lr=0.1, e1000) the init barely matters: every sane init lands
within ±5%; uniform `random` is the only pathology. No basin trapping ("cycle skipping") in the
latent landscape; the smooth-start advantage shows up only at tight budgets (e50).'''

T3 = '''\
op = inv[(inv.fm_type == FM_MR) & (inv.lr == OP_LR) & (inv.epochs == OP_EP)]
t3 = op.groupby(["kernel", "init"])[["mse", "ssim", "ood_mse", "ood_ssim"]].agg(["mean", "std"])
t3.columns = ["%s_%s" % c for c in t3.columns]
t3.round(6)'''

PLOT_INIT = '''\
def _init_bars(ax, k=None):
    g = t3.xs(k, level="kernel").reindex([i for i in INITS if i in set(t3.xs(k, level="kernel").index)])
    x = np.arange(len(g)); w = 0.4
    ax.bar(x - w/2, g.mse_mean, w, label="in-dist ({1,10,20})")
    ax.bar(x + w/2, g.ood_mse_mean, w, label="OOD (Marmousi+Sigsbee)")
    ax.set_xticks(x); ax.set_xticklabels(g.index, rotation=20, ha="right", fontsize=7)
    ax.set_xlabel("latent init")

small_multiples({k: (k,) for k in sorted(t3.index.get_level_values("kernel").unique())},
                _init_bars, "inversion MSE (seeds avg)",
                "Init ablation at the operating point (lr=0.1, e1000)")'''

MD_OOD = '''\
## 4 · OOD inversion (Marmousi / Sigsbee)

OOD targets are inverted with the identical treatment but logged under the separate
`inversion_ood` label — never blended into the final in-distribution aggregates.
Smooth inits keep a small OOD edge at aggressive lrs (0.5/1.0).'''

T4 = '''\
p4 = pivots(inv[(inv.fm_type == FM_MR) & (inv.epochs == OP_EP)], "ood_mse")
pd.concat({k: fmt_ms(m, s) for k, (m, s) in sorted(p4.items())}, names=["kernel"])'''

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
                     mse=g.mse.mean(), mse_std=g.mse.std(), hours=g.hours.mean()))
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
## 6 · Per-kernel campaign view (auto-extends)

**Kernel-trend figure** — two reads per engine: *fixed recipe* (controlled kernel effect:
MR `trained_lowres` / SR `trained`, both lr=0.1 e1000) and *best-per-kernel* (achievable optimum);
MR's OOD traced lighter. SR grey, MR blue.
**Recommended-recipe table** — per kernel: the in-dist-optimum recipe, the OOD-optimum recipe,
and a flag when they disagree.'''

TREND = '''\
mr = inv[inv.fm_type == FM_MR]
gg = mr.groupby(["kernel", "init", "lr", "epochs"]).agg(
    mse=("mse", "mean"), ood=("ood_mse", "mean")).reset_index()
bestk = gg.loc[gg.groupby("kernel").mse.idxmin()].set_index("kernel")
fixk = (mr[(mr.init == FIX_INIT) & (mr.lr == OP_LR) & (mr.epochs == OP_EP)]
        .groupby("kernel")[["mse", "ood_mse"]].agg(["mean", "std"]))
srf = (inv[(inv.fm_type == FM_SR) & (inv.init == "trained") & (inv.lr == OP_LR) & (inv.epochs == OP_EP)]
       .groupby("kernel").mse.mean())
srg = inv[inv.fm_type == FM_SR].groupby(["kernel", "init", "lr", "epochs"]).mse.mean().reset_index()
srb = srg.loc[srg.groupby("kernel").mse.idxmin()].set_index("kernel")

fig, ax = plt.subplots(figsize=(7.4, 4.4))
ax.plot(srf.index, srf.values, marker="s", color="#999999",
        label="SR — fixed recipe (trained, lr=0.1, e1000)")
ax.plot(srb.index, srb.mse, ls="--", marker="s", color="#c9c9c9", label="SR — best per kernel")
ax.plot(fixk.index, fixk[("mse", "mean")], marker="o", color="#1f77b4",
        label="MR — fixed recipe (%s, lr=0.1, e1000)" % FIX_INIT)
ax.plot(bestk.index, bestk.mse, ls="--", marker="o", color="#1f77b4", alpha=.7,
        label="MR — best per kernel")
ax.plot(fixk.index, fixk[("ood_mse", "mean")], ls=":", marker="o", color="#1f77b4", alpha=.5,
        label="MR fixed — OOD (Marmousi+Sigsbee)")
allk = sorted(set(list(srf.index) + list(fixk.index)))
ax.set_xticks(allk); ax.set_xticklabels(["%dx%d" % (k, k) for k in allk])
ax.set_yscale("log")
ax.set_xlabel("kernel size"); ax.set_ylabel("inversion MSE (seeds avg)")
ax.set_title("Inversion quality vs kernel size — SR vs MR")
ax.grid(alpha=.3); ax.legend(fontsize=7)
fig.tight_layout(); plt.show()'''

CAMP = '''\
camp = []
for k, g in mr.groupby("kernel"):
    gg = g.groupby(["init", "lr", "epochs"]).agg(
        mse=("mse", "mean"), mse_std=("mse", "std"), ssim=("ssim", "mean")).reset_index()
    b = gg.loc[gg.mse.idxmin()]
    camp.append(dict(kernel=int(k), n_runs=len(g),
                     best_mse="%.6f ± %.6f" % (b.mse, 0 if np.isnan(b.mse_std) else b.mse_std),
                     best_ssim=round(b.ssim, 4),
                     best_init=b.init, best_lr=b.lr, best_ep=int(b.epochs)))
pd.DataFrame(camp).set_index("kernel")'''

RECIPES = '''\
rec = []
for k, g in mr.groupby("kernel"):
    gg = g.groupby(["init", "lr", "epochs"]).agg(
        mse=("mse", "mean"), mse_std=("mse", "std"),
        ood=("ood_mse", "mean"), ood_std=("ood_mse", "std")).reset_index()
    b = gg.loc[gg.mse.idxmin()]
    o = gg.loc[gg.ood.idxmin()]
    same = (b.init, b.lr, b.epochs) == (o.init, o.lr, o.epochs)
    rec.append(dict(kernel="%dx%d" % (int(k), int(k)),
                    in_dist_recipe="%s @ lr=%s, e%d" % (b.init, b.lr, int(b.epochs)),
                    in_dist_mse="%.6f ± %.6f" % (b.mse, 0 if np.isnan(b.mse_std) else b.mse_std),
                    ood_recipe="%s @ lr=%s, e%d" % (o.init, o.lr, int(o.epochs)),
                    ood_mse="%.6f ± %.6f" % (o.ood, 0 if np.isnan(o.ood_std) else o.ood_std),
                    agree="yes" if same else "NO — OOD optimum differs"))
pd.DataFrame(rec).set_index("kernel")'''

MD_FE = '''\
## 7 · Final-eval campaign (all-example protocol) — `encdec.highres.inversion.final.eval`

The rerun fleet: **SR-k3 10 seeds × 6 inits × 3 lrs + MR-k5 10 seeds × 6 inits × 3 lrs = 360 runs**,
e1000, `TARGETS=all` — every metric below is the **all-example metric over ~99 held-out test
examples** (the pilot sections above used only Examples {1, 10, 20}). OOD (Marmousi/Sigsbee)
stays under the separate `inversion_ood` label. Exactly one run per config cell — canary
duplicates and crash orphans removed.'''

FE_FETCH = '''\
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
        continue
    fe_rows.append(dict(
        fm_type=fm, kernel=int(m.group("k")), seed=int(m.group("seed")), init=m.group("init"),
        lr=m.group("lr"), run_id=r.info.run_id,
        mse=mv["inversion_mse_mean_test_set"], ssim=mv["inversion_ssim_mean_test_set"],
        ood_mse=mv.get("inversion_ood_mse_mean_test_set"),
        ood_ssim=mv.get("inversion_ood_ssim_mean_test_set")))
fe = pd.DataFrame(fe_rows)
print("final-eval runs:", len(fe))
print(fe.groupby(["fm_type", "kernel"]).size().rename("n").to_frame().T)'''

FE_ENGINE = '''\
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

FE_BEST = '''\
from scipy import stats
best = []
for (fm, k), g in fe.groupby(["fm_type", "kernel"]):
    eng = "MR" if fm == FM_MR else "SR"
    agg = g.groupby(["init", "lr"]).ssim.agg(["mean", "std"]).reset_index()
    b = agg.loc[agg["mean"].idxmax()]
    rec = g[(g.init == "trained_lowres") & (g.lr == "0.1")]
    per_seed = rec.groupby("seed").ssim.mean()
    tcrit = stats.t.ppf(0.975, len(per_seed) - 1)
    m_, se = per_seed.mean(), per_seed.std() / np.sqrt(len(per_seed))
    best.append(dict(
        engine=eng, kernel="%dx%d" % (k, k),
        best_recipe="%s @ lr=%s" % (b.init, b.lr),
        best_ssim="%.4f ± %.4f" % (b["mean"], 0 if np.isnan(b["std"]) else b["std"]),
        rec_recipe="trained_lowres @ lr=0.1",
        rec_ssim="%.4f" % m_, rec_ci95="[%.4f, %.4f]" % (m_ - tcrit * se, m_ + tcrit * se),
        rec_ood_ssim="%.4f" % rec.ood_ssim.mean()))
pd.DataFrame(best).set_index(["engine", "kernel"])'''

FE_HIST = '''\
# per-example SSIM distributions — recommended recipe, 10 seeds x ~99 examples per engine
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
for ax, (fm, label, color) in zip(axes, [(FM_SR, "SR 3x3", "#999999"),
                                          (FM_MR, "MR 5x5", "#1f77b4")]):
    g = fe[(fe.fm_type == fm) & (fe.init == "trained_lowres") & (fe.lr == "0.1")]
    vals = np.concatenate([
        np.array([mm.value for mm in client.get_metric_history(rid, "inversion_ssim_values")])
        for rid in g.run_id])
    ax.hist(vals, bins=40, color=color, alpha=.8)
    for t in (0.7, 0.8, 0.9, 0.95):
        ax.axvline(t, color="k", ls="--", lw=1)
    tiers = "   ".join(">= %.2f: %.0f%%" % (t, 100 * (vals >= t).mean())
                       for t in (0.7, 0.8, 0.9, 0.95))
    ax.set_title("%s — trained_lowres @ lr=0.1, e1000\\n%d example SSIMs (10 seeds x ~99): %s"
                 % (label, len(vals), tiers), fontsize=9)
    ax.set_xlabel("per-example SSIM"); ax.grid(alpha=.3)
axes[0].set_ylabel("# examples")
fig.tight_layout(); plt.show()'''

MD_CONCL = '''\
## Conclusions (frozen)

1. **MR 5×5 is the stronger inversion engine.** Over the full 180-run grids at e1000:
   SSIM 0.9204 ± 0.0161 vs SR-k3 0.8889 ± 0.0434 (MSE 0.000339 vs 0.000746). At the recommended
   recipe the seed-level gap is ~0.017 SSIM with non-overlapping distributions: MR reaches
   SSIM ≥ 0.90 on 92% of configs, SR on 62%.
2. **Latent init barely matters at converged budgets.** The top-5 (init, lr) recipes per engine
   span < 0.003 SSIM; the "smooth-start" advantage from the pilot does not survive to e1000.
   No latent cycle-skipping is observed for either engine. LR=0.1 and 0.05 are equivalent;
   the pilot's catastrophic lr=0.001 regime is excluded here by design.
3. **No OOD cliff.** OOD SSIM (~0.94 for both engines at the recommended recipe) *exceeds* the
   in-distribution mean — Marmousi/Sigsbee are not harder for the latent inversion, consistent
   with the pilot reading that Sigsbee's salt concentrates MSE at few pixels while SSIM stays high.
4. **Recommendation for the campaign**: MR 5×5, `trained_lowres` init, lr=0.1, e1000 —
   SSIM 0.9285 (95% CI 0.9265–0.9305, 10 seeds), OOD SSIM ~0.944.
5. **SSIM 0.95 is out of reach for the current recipe space** (0% of runs in both engines);
   pushing the ≥0.9 tier into ~100% for SR is the remaining gap — kernel size (7×7/9×9/13×13
   MR grids) is the next lever, not the latent init.'''

MD_CAVEATS = '''\
## Caveats & reading notes

- **Scope & lifecycle**: inversions only (refit data appears solely as the §5a baseline).
  This notebook is the campaign *monitor* — refreshed after each kernel's inversion grid —
  and becomes the frozen campaign report (with a written Conclusions section) when all kernels land.
  gs/inference summaries (e.g., the latent-space smoothness study) are separate future artifacts.
- **Final metrics** (`inversion_mse_*_test_set`) cover only the three inverted in-distribution
  Examples {1, 10, 20} (true versions) — the `_test_set` suffix is a historical naming carry-over.
  **Superseded by §7**: the final-eval metric covers ~99 held-out test examples per run; §7 runs
  are e1000 only, lr grid {0.05, 0.1, 0.5}, exactly one run per config cell (canary twins and
  crash orphans deleted).
- **OOD** (`inversion_ood_*`) = Marmousi + Sigsbee true versions, separate label, never in the
  final aggregates. For the OOD models SSIM ranks differently than MSE (Sigsbee's salt concentrates
  large errors at few pixels; Marmousi spreads small errors over fine texture).
- **Refit comparison (§5a)**: SR `mse_mean_test_set` (single-scale test) vs MR `fm_mse_test_true`
  (true-version slice of the 4× stack) — same Examples, true models only. SR refits include
  duplicate launches; deduplicated to the latest per (kernel, seed).
- Seeds averaged (pilot: 7 / 79 / 571; MR 5×5 gs winner lr=0.01 vs SR per-kernel winners — engine
  comparison, not a controlled refit ablation). When the campaign's 10 seeds land, per-seed dots
  are added under the averaged lines.
- Trend-figure reads: *fixed recipe* isolates the kernel effect under one recipe; *best per
  kernel* reports the achievable optimum — they answer different questions and are plotted together.
- Inversions at lr=0.1: converged by e500; e50/e100 at lr=0.1 are mid-flight values, not operating points.
- Source: MLflow `encdec.highres.inversion` (+ refit experiments for §5a), tags `fm.type` ∈
  {AE_MR_A, AE_SR}; kernels resolved from run names (`<n>x<n>`, MR labels `_k<n>_`).'''

TITLE = '''\
# FM Multiscale Campaign — Inversion Summary

Live summary of the latent-inversion grid for the multiscale foundation model (MR), planned to
cover **the whole inversion campaign (all kernel sizes: 3×3, 5×5, 7×7, 9×9, 13×13)**.

**Lifecycle**: campaign monitor → frozen report. All prior sections read the pilot experiment;
**§7 is the frozen final evaluation**: SR-k3 and MR-k5, 10 seeds × 6 inits × 3 lrs, e1000,
all-example metric (360 runs in `encdec.highres.inversion.final.eval`), with the written
Conclusions at the end.'''

cells = [
    md(TITLE),
    md("## 0 · Setup and data load"),
    code(SETUP),
    code(FETCH),
    md(MD_T1), code(T1), code(PLOT_LR),
    md(MD_T2), code(T2), code(PLOT_EP),
    md(MD_ABL), code(T3), code(PLOT_INIT),
    md(MD_OOD), code(T4),
    md(MD_VS), code(REFIT_TABLE), code(PLOT_REFIT),
    md(MD_VS_INV), code(T5),
    md(MD_CAMP), code(TREND), code(CAMP), code(RECIPES),
    md(MD_FE), code(FE_FETCH), code(FE_ENGINE), code(FE_BEST), code(FE_HIST),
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
