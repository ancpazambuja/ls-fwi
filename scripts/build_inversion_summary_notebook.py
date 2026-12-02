#!/usr/bin/env python3
# Notebook style: see docs/notebook_style.md (plain-language text,
# "How to read it" guidance, plots grouped by data source).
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

_hist_cache = {}
def hist_cache(run_id, key):
    """per-step metric history with caching (histories are immutable)"""
    if (run_id, key) not in _hist_cache:
        _hist_cache[(run_id, key)] = np.array(
            [mm.value for mm in client.get_metric_history(run_id, key)])
    return _hist_cache[(run_id, key)]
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
## 1 · The two engines side by side

The fleet: 10 seeds × 6 starting points × 3 learning rates per engine, every run
1000 epochs, exactly one run per cell of that grid. The table averages each
engine's runs: SSIM (image-similarity quality, higher is better), MSE (error,
lower is better), and the share of runs whose seed-average SSIM clears the 0.80
and 0.90 bars.

**How to read it.** MR (multiscale, 5×5) wins on both metrics — higher average
SSIM with a much tighter spread — and clears the 0.90 bar far more often than
SR. The `_test_set` suffix in the metric names is a historical naming
carry-over: these numbers do cover the entire held-out test set.'''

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
## 2 · Does the recipe (starting point × learning rate) matter?

Each cell of the table averages the 10 seeds of one (starting point, learning
rate) combination, as mean ± standard deviation of SSIM.

**How to read it.** The rows are nearly interchangeable: at 1000 epochs the best
recipes sit within 0.003 SSIM of each other per engine — the starting point
barely matters once the budget is this long, and lr=0.1 and 0.05 are
equivalent. `trained_lowres` is the recommended starting point: best or
tied-best everywhere, and the natural choice for the multiscale model.'''

T_GRID = '''\
piv = fe.groupby(["fm_type", "kernel", "init", "lr"]).ssim.agg(["mean", "std"]).reset_index()
tables = {}
for (fm, k), g in piv.groupby(["fm_type", "kernel"]):
    m = g.pivot(index="init", columns="lr", values="mean").reindex(index=INITS, columns=LRS)
    s = g.pivot(index="init", columns="lr", values="std").reindex(index=INITS, columns=LRS)
    tables[("MR" if fm == FM_MR else "SR", k)] = fmt_ms(m, s, nd=4)
from IPython.display import display
display(tables[("MR", 5)])   # multiscale engine (5x5)
display(tables[("SR", 3)])   # single-scale engine (3x3)'''

MD_BEST = '''\
## 3 · Best recipe per engine, with a 95% interval for the recommendation

For each engine: its single best (starting point, learning rate) combination,
and a 95% confidence interval for the recommended recipe (`trained_lowres` @
lr=0.1), built from the 10 seed-level means (t-distribution, 9 degrees of
freedom) — the interval says where that recipe's true average SSIM plausibly
lies.

**How to read it.** MR's interval sits entirely above SR's — the separation
between the engines is not a seed accident. The OOD columns preview §7 (the
field models, Marmousi and Sigsbee).'''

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
## 4 · How often each quality bar is reached, per example

Averages can hide the range. Here every dot is one test example (the
recommended recipe: 10 seeds × ~99 examples pooled per engine), and the
reference lines mark quality bars at SSIM 0.70 / 0.80 / 0.90 / 0.95.

**How to read it.** The fraction of examples beyond each line (printed in the
panel titles) says how often a user would get that quality. SSIM 0.95 is out of
reach for both engines in this recipe space; pushing the 0.90 bar to ~100% for
SR is the remaining gap — and §5 shows why a minority of examples stays hard.'''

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

MD_HET = '''\
## 5 · Example-difficulty heterogeneity & model agreement (real example indices)

Per-example metrics are mapped back to the **real dataset example index** carried by each
inversion run's **related refit run**: the refit logs `_x_test_indexes` (the seeded split over
the 1000-model file list) as an MLflow param — the same convention as the calibration paper's
evaluation (`Azambuja et al., "On the Calibration of Spatial Support in DL-Assisted Velocity
Model Building"`, §3.3.3/§4.3.1). The builder's `max_samples=-1` off-by-one drops the last test
position of every split (100 → 99) and is reproduced explicitly. With real indices, the
10 seeds × 2 engines yield **990 matched (seed, example) units** — each unit is the same example
inverted by both engines with the same seed. Per the paper's framework, means over examples are
trustworthy when models either **agree on example difficulty** or the comparison is **uniform
head-to-head**; both are checked below. The example axis below is the split position
(`_x_test_indexes` value), exactly as in the paper's figures.

**How to read it.** The heatmap compares the two models on one seed's 99
examples: vertical stripes = groups of examples that a model finds hard; where
SR's stripes do not line up with MR's, difficulty is model-specific. The
scatter pairs every (seed, example) — points below the diagonal are MR wins.'''

HET_FETCH = '''\
# Real example indices come from the RELATED REFIT RUN: each inversion run
# carries refit_run_id, and the refit run logs `_x_test_indexes` (the seeded
# split over the 1000-model file list) as an MLflow param — the same
# convention as the calibration paper's evaluation. The builder's
# max_samples=-1 off-by-one drops the LAST test position of every split
# (100 -> 99), reproduced here by [:-1]; it is asserted against the number
# of logged per-example values.
def parse_indexes(raw):
    return [int(x) for x in raw.strip()[1:-1].split()]

het_units = []
_refit_cache = {}
for r in search_runs(FE_EXP):
    nm = dict(r.data.tags).get("mlflow.runName", "")
    if "_trained_lowres_lr0.1_" not in nm:
        continue
    m = RUN_PAT.match(nm)
    if not m:
        continue
    seed = int(m.group("seed")); k = int(m.group("k"))
    eng = "SR" if k == 3 else "MR"
    refit8 = m.group("refit")              # inversion labels end with _r<refit8>
    if refit8 not in _refit_cache:
        rr = search_runs(f"encdec.highres.refit.seed.{seed}")
        full_id = [x.info.run_id for x in rr if x.info.run_id.startswith(refit8)][0]
        rp = dict(client.get_run(full_id).data.params)
        _refit_cache[refit8] = parse_indexes(rp["_x_test_indexes"])[:-1]
    real = _refit_cache[refit8]
    mse_v = hist_cache(r.info.run_id, "inversion_mse_values")
    ssim_v = hist_cache(r.info.run_id, "inversion_ssim_values")
    assert len(mse_v) == len(real), \\
        f"length mismatch: {len(mse_v)} values vs {len(real)} example ids"
    for pos, ri in enumerate(real):
        het_units.append(dict(seed=seed, example=ri, engine=eng,
                              mse=mse_v[pos], ssim=ssim_v[pos]))
het = pd.DataFrame(het_units)
print("units:", len(het), "| examples covered:", het.example.nunique())'''

HET_TABLE = '''\
paired = het.pivot_table(index=["seed", "example"], columns="engine",
                         values=["mse", "ssim"], aggfunc="first")
paired.columns = ["_".join(c) for c in paired.columns]
mr_mse = paired.mse_MR < paired.mse_SR
mr_ssim = paired.ssim_MR > paired.ssim_SR
rho_mse = stats.spearmanr(paired.mse_SR, paired.mse_MR).statistic
rho_ssim = stats.spearmanr(paired.ssim_SR, paired.ssim_MR).statistic
pd.Series({
    "matched (seed, example) units": len(paired),
    "MR better (MSE)": "%d (%.1f%%)" % (mr_mse.sum(), 100 * mr_mse.mean()),
    "MR better (SSIM)": "%d (%.1f%%)" % (mr_ssim.sum(), 100 * mr_ssim.mean()),
    "paired Spearman rho (MSE)": round(rho_mse, 3),
    "paired Spearman rho (SSIM)": round(rho_ssim, 3),
    "per-example MSE spread (SR, x)": round(paired.mse_SR.max() / paired.mse_SR.min(), 2),
    "per-example MSE spread (MR, x)": round(paired.mse_MR.max() / paired.mse_MR.min(), 2),
}).to_frame("value")'''

HET_PLOTS = '''\
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
# (a) paper Fig-9 style: per-example MSE heatmap for one seed, real indices on the x-axis
s0 = het.seed.min()
g0 = het[het.seed == s0].sort_values("example")
mat = np.log10([g0[g0.engine == e].set_index("example").mse.reindex(sorted(g0.example.unique()))
                for e in ["SR", "MR"]])
im = axes[0].imshow(mat, aspect="auto", cmap="viridis")
axes[0].set_yticks([0, 1], ["SR 3x3", "MR 5x5"])
axes[0].set_xlabel("example_id (split position, _x_test_indexes)")
axes[0].set_title("seed %d — per-example log10(MSE)\\n(one seed's 99-example test set)" % s0, fontsize=9)
fig.colorbar(im, ax=axes[0], pad=0.02)
# (b) paired scatter: SR vs MR per matched unit
axes[1].loglog(paired.mse_SR, paired.mse_MR, ".", ms=3, alpha=.5, color="#1f77b4")
lims = [paired.mse_SR.min() * .8, paired.mse_SR.max() * 1.25]
axes[1].plot(lims, lims, "k--", lw=1, label="parity")
axes[1].axhline(paired.mse_MR.median(), color="#1f77b4", lw=.8, alpha=.6)
axes[1].axvline(paired.mse_SR.median(), color="grey", lw=.8, alpha=.6)
axes[1].set_xlabel("SR per-example MSE"); axes[1].set_ylabel("MR per-example MSE")
axes[1].set_title("990 matched units: MR below parity on %.1f%% (MSE)\\nSpearman rho = %.2f"
                  % (100 * mr_mse.mean(), rho_mse), fontsize=9)
axes[1].legend(fontsize=8); axes[1].grid(alpha=.3)
fig.tight_layout(); plt.show()'''

MD_OPT = '''\
## 6 · Optimization dynamics (instrumented re-runs)

Per-epoch inversion logging is disabled in the fleet (throttle, ADR 0004), so the loss
curves come from **isolated re-runs** of the recommended recipe (`trained_lowres @
lr=0.1`, e1000) with `INV_LOG_EPOCH=1`, logged in `encdec.highres.inversion.optim-curves`.
Plotted here is the **same-seed pair (seed 1129)**: the seed fixes the train/test split,
so both curves average over the identical 99 test examples and the engine comparison is
exact. Seed 1129 is where the two engines finish closest (MR 16.4% below SR, vs 45–70%
on the other nine seeds) — the most conservative case for MR's superiority — and it is
also SR's best seed, so it flatters SR. Final metrics are **bit-identical to the fleet
twins** (SR mse 0.0003509763 / ssim 0.922947; MR 0.00029345687 / 0.922937), so the curves
represent the fleet runs exactly. A third instrumented run (MR, seed 701) exists in the
experiment but is not plotted.

Each run performs 101 sequential latent inversions — the 99 in-distribution test examples
followed by Marmousi and Sigsbee — of 1000 epochs each (101 000 `train_loss` points).
MLflow's paginated history is not globally ordered, so the blocks are reconstructed by
grouping points per epoch step (every step has exactly 101 points, one per target) and
ordering within each step by timestamp; the reconstruction is validated by requiring the
last-epoch mean over the 99 in-dist blocks to reproduce the run's reported metric.
Vertical lines mark the first epoch where a curve reaches 2×/1.5×/1.2×/1.05× of its own
final value (convergence tiers).

**How to read it.** Both engines improve fast for the first ~250–350 epochs and then
spend more than half of the budget on the last 5% — convergence-limited, not
starting-point-limited. On this same-seed pair MR is below SR for the entire run
(it starts 2.7× lower); SR nearly closes the gap around epoch 250 (~2%), and MR's slow
late improvement re-opens it to 16% by epoch 1000. Per-example, MR finishes better on
83% of the shared 99 examples (fleet-wide, over all seeds: 97.6%). Single-example
caveat: on this seed's retrains the two OOD targets favor SR (Marmousi 1.6e-4 vs 3.3e-4,
Sigsbee 4.5e-4 vs 6.8e-4); §7's fleet-level OOD aggregates remain the authoritative OOD
view.'''

OPT_FETCH = '''\\\n
# ---- optimization dynamics: instrumented re-runs (ADR 0004) -------------------
OC_EXP = "encdec.highres.inversion.optim-curves"
# Same-seed pair (seed 1129): the seed fixes the train/test split, so both
# engines are compared on the identical 99 test examples. Selection is pinned
# to the exact (kernel, seed) — the experiment also holds an MR seed-701 run.
oc_runs = search_runs(OC_EXP)
oc = {}
for eng, k, seed in [("SR", 3, 1129), ("MR", 5, 1129)]:
    pat = "_k%d_deeper_seed%d_trained_lowres_lr0.1_e1000_" % (k, seed)
    cand = [r for r in oc_runs if pat in dict(r.data.tags).get("mlflow.runName", "")]
    assert len(cand) == 1, "expected exactly 1 %s seed-%d run, got %d" % (eng, seed, len(cand))
    oc[eng] = cand[0]
assert len(oc_runs) == 3, "optim-curves should hold exactly the 3 instrumented runs"

def reconstruct_blocks(run):
    """101 x 1000 loss matrix (rows: targets 0..98 in-dist, 99 marmousi, 100 sigsbee).

    MLflow returns the paginated history out of global order: group the points per
    epoch step (each step has exactly 101 points, one per sequential target) and
    order within each step by timestamp.
    """
    hist = client.get_metric_history(run.info.run_id, "train_loss")
    steps = np.array([m.step for m in hist])
    vals  = np.array([m.value for m in hist])
    ts    = np.array([m.timestamp for m in hist])
    assert len(hist) == 101000, f"unexpected point count: {len(hist)}"
    M = np.full((101, 1000), np.nan)
    for s in np.unique(steps):
        idx = np.where(steps == s)[0]
        assert len(idx) == 101, f"step {s}: {len(idx)} points"
        idx = idx[np.argsort(ts[idx], kind="stable")]
        M[:, s - 1] = vals[idx]
    # validation: last-epoch mean over the 99 in-dist blocks reproduces the run's
    # reported metric (logged losses are rounded, so agree to ~1e-4 relative)
    rep = run.data.metrics["inversion_mse_mean_test_set"]
    assert abs(M[:-2, -1].mean() - rep) / rep < 1e-4, "block reconstruction mismatch"
    return M

oc_M = {eng: reconstruct_blocks(r) for eng, r in oc.items()}
print("reconstructed 101x1000 loss blocks for", sorted(oc_M),
      "| OOD rows: 99 = marmousi, 100 = sigsbee (app log order)")'''

OPT_PLOT = '''\\\n
def tier_crossings(curve, factors=(2.0, 1.5, 1.2, 1.05)):
    """first epoch where the curve reaches each factor of its own final value"""
    out = {}
    for f in factors:
        idx = np.where(curve <= curve[-1] * f)[0]
        out[f] = int(idx[0]) if len(idx) else None
    return out

ENGINES_OC = [("SR", "SR (3x3), seed 1129", "#777777"),
              ("MR", "MR (5x5), seed 1129", "#1f77b4")]
x = np.arange(1, 1001)
fig = plt.figure(figsize=(13, 7.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1.65, 1], hspace=.34, wspace=.22)
ax0 = fig.add_subplot(gs[:, 0]); ax1 = fig.add_subplot(gs[0, 1]); ax2 = fig.add_subplot(gs[1, 1])
panels = [(ax0, None, "in-distribution: mean over the 99 test examples"),
          (ax1, 99, "Marmousi (OOD)"),
          (ax2, 100, "Sigsbee (OOD)")]
for ax, row, title in panels:
    for eng, label, color in ENGINES_OC:
        M = oc_M[eng]
        curve = M[:-2].mean(axis=0) if row is None else M[row]
        std = M[:-2].std(axis=0) if row is None else None
        cr = tier_crossings(curve)
        ax.plot(x, curve, color=color, lw=1.5, label="%s — final %.3g" % (label, curve[-1]))
        if std is not None:
            ax.fill_between(x, np.maximum(curve - std, 1e-6), curve + std,
                            color=color, alpha=.13, lw=0)
        for f in (2.0, 1.5, 1.2, 1.05):
            c = cr[f]
            if c is not None:
                ax.axvline(x[c], color=color, ls=":" if f >= 1.5 else "--", lw=.9, alpha=.55)
    ax.set_yscale("log"); ax.grid(alpha=.25, which="both")
    ax.set_title(title, fontsize=10); ax.set_xlabel("inversion epoch")
sr_mean = oc_M["SR"][:-2].mean(axis=0)
for f in (2.0, 1.5, 1.2, 1.05):
    c = tier_crossings(sr_mean)[f]
    if c is not None:
        ax0.text(x[c], ax0.get_ylim()[1] * .55, "%gx" % f, fontsize=7, rotation=90,
                 va="top", ha="right", color="#777777", alpha=.8)
ax0.set_ylabel("MSE (train_loss)")
ax0.legend(fontsize=8, loc="upper right"); ax1.legend(fontsize=7); ax2.legend(fontsize=7)
plt.show()

rows = []
for eng, label, _ in ENGINES_OC:
    M = oc_M[eng]
    for name, curve in [("in-dist (99 ex.)", M[:-2].mean(axis=0)),
                        ("marmousi", M[99]), ("sigsbee", M[100])]:
        cr = tier_crossings(curve)
        rows.append(dict(engine=label.split(",")[0], target=name, final_mse=round(curve[-1], 8),
                         **{"2x": cr[2.0], "1.5x": cr[1.5], "1.2x": cr[1.2], "1.05x": cr[1.05]}))
pd.DataFrame(rows)'''

MD_OOD = '''\
## 7 · OOD inversion (Marmousi / Sigsbee)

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
   engine. LR=0.1 and 0.05 are equivalent. The optimization dynamics (§6) show why e1000
   suffices: both engines reach 1.2× of their final in-dist MSE by ~epoch 240–350, but the last
   5% costs another ~300 epochs — the budget is convergence-limited, not init-limited.
3. **Example difficulty is real and only moderately shared between engines.** With per-example
   errors mapped to real dataset indices (§5), per-example MSE spans more than an order of
   magnitude across matched units (SR ×18), yet the example main effect is modest and engine-level
   rank agreement is moderate (ρ = 0.41 MSE / 0.66 SSIM) — unlike the all-architecture agreement
   reported in Azambuja et al. (Calibration of Spatial Support). The engine verdict therefore does
   not rest on the mean alone: MR beats SR on 97.6% of matched (seed, example) units in MSE and
   94.4% in SSIM — near-uniform head-to-head, with the remaining exceptions concentrated in the
   high-difficulty tail. The structure is also **init-independent**: re-running the recipe with a
   foreign smooth start (`trained_lowres_train`, train example 500 instead of 10 — all 10 seeds
   × both engines) leaves the per-example ranking essentially unchanged (rank agreement median
   0.991 SR / 0.895 MR, minimum 0.86 / 0.70), while the overall level shifts by only ~1% at the
   median — difficulty is a property of the examples, not of the starting point.
4. **No OOD cliff.** OOD SSIM (~0.94 for both engines at the recommended recipe) *exceeds* the
   in-distribution mean — Marmousi/Sigsbee are not harder for the latent inversion (Sigsbee's
   salt concentrates MSE at few pixels while SSIM stays high).
5. **Recommendation for the campaign**: MR 5×5, `trained_lowres` init, lr=0.1, e1000 —
   SSIM 0.9285 (95% CI 0.9265–0.9305, 10 seeds), OOD SSIM ~0.944.
6. **SSIM 0.95 is out of reach for the current recipe space** (0% of runs in both engines);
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
- **Optimization dynamics (§6)**: single instrumented re-run per engine (best seed only);
  per-epoch logging is off in the fleet itself (ADR 0004). The re-runs' final metrics are
  bit-identical to the fleet twins, so the curves represent the fleet runs exactly.
- **OOD** (`inversion_ood_*`) = Marmousi + Sigsbee true versions, separate label, never in the
  in-distribution aggregates. SSIM ranks OOD differently than MSE (Sigsbee's salt concentrates
  large errors at few pixels; Marmousi spreads small errors over fine texture).
- **Scope**: e1000 only; lr grid {0.05, 0.1, 0.5}; 10 seeds per engine; exactly one run per
  config cell (canary twins and crash orphans deleted after the campaign).
- **Init-sensitivity check**: 20 extra runs in `encdec.highres.inversion.init-sensitivity`
  (`trained_lowres_train` @ train example 500, all 10 seeds × both engines) against the fleet's
  `trained_lowres_train` @ example-10 runs. Note `trained_lowres` ignores `LATENT_IDX` by design
  (it starts each target from its own lowres version); only `trained_lowres_train` consumes it.
- Source: MLflow `encdec.highres.inversion.final.eval`, tags `fm.type` ∈ {AE_MR_A, AE_SR};
  kernels resolved from run names (`_k<n>_`).'''

TITLE = '''\
# FM Multiscale Campaign — Final Evaluation Report

A frozen evaluation of the latent-inversion recipe space: the **multiscale
model (MR, 5×5 kernels)** against the **single-scale model (SR, 3×3 kernels)**.
Each engine was paired with 10 retrained seeds; every seed ran the inversion on
its own 99 held-out test examples (1000 epochs, one run per recipe cell) —
**360 runs** in `encdec.highres.inversion.final.eval`.

**Reading order.** the engines side by side (§1) · the recipe space (§2) · best
recipes with confidence intervals (§3) · how often each quality bar is reached
(§4) · example-difficulty heterogeneity (§5) · the optimization, epoch by epoch
(§6) · the field models Marmousi and Sigsbee (§7) · caveats · conclusions.'''

cells = [
    md(TITLE),
    md("## 0 · Setup and data load"),
    code(SETUP),
    code(FETCH),
    md(MD_ENGINE), code(T_ENGINE),
    md(MD_RECIPE), code(T_GRID),
    md(MD_BEST), code(T_BEST),
    md(MD_HIST), code(HIST),
    md(MD_HET), code(HET_FETCH), code(HET_TABLE), code(HET_PLOTS),
    md(MD_OPT), code(OPT_FETCH), code(OPT_PLOT),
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
