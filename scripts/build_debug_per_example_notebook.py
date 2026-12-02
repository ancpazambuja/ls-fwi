#!/usr/bin/env python3
"""Build the per-example analysis DEBUG notebook (auxiliary plots).

Style: follow docs/notebook_style.md (plain-language, "How to read it"
per figure, plots grouped by data source).

Companion to notebooks/inversion_campaign_summary.ipynb: repeats the SR x MR
analysis piece by piece with plain-language explanations. Organized in three
parts: (1) final per-example results of the fleet, (2) the two instrumented
re-runs that recorded the error at every epoch, (3) the init-sensitivity check.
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

FE_EXP  = "encdec.highres.inversion.final.eval"          # the main fleet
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

FETCH = '''\\\n
# Each inversion run knows which test examples it used: its training run
# (the "refit") recorded the test split under `_x_test_indexes`. The data
# builder has a quirk: it always drops the very last test example, so a
# split of 100 becomes 99 — we repeat that here on purpose.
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
        test_full[seed] = all_idx
        test_kept[seed] = all_idx[:-1]
        test_dropped[seed] = all_idx[-1]

# Collect, for every (seed, example) pair, the final error of both models.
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
print("Loaded %d results per model (10 seeds x 99 test examples)." % (len(het) // 2))
print("The 20 runs together test %d different examples of the 1000 available."
      % het.example.nunique())'''

MD_PART1 = '''\\\n
---
# Part 1 — What each test example costs each model (final results)

These plots use the main fleet of runs: 10 seeds per model, each seed inverting
its own 99 test examples for 1000 epochs. Only **final** errors are shown here —
one number per example, after the optimization finished. Part 2 is where we
watch the optimization itself.'''

MD_CURVES = '''\\\n
## 1 · One seed at a time: the error of every test example

The most direct picture of the comparison. We take seed 7 and plot, for each of
its 99 test examples, the final error: grey for SR (single-scale, 3×3 kernels)
and blue for MR (multiscale, 5×5 kernels). The vertical axis is logarithmic —
each step down means roughly ten times less error.

**How to read it.** Wherever the two lines run at the same height, both models
find the example equally easy. Wherever they separate, the models disagree — and
here the grey line sits above the blue one for almost every example. The tall
spikes of the grey line are examples that SR finds genuinely hard while MR
handles them with ease.

These are *final* results: one number per example. To see how each example gets
there, epoch by epoch, jump to Part 2.'''

CURVES = '''\\\n
s7 = het[het.seed == 7]
mse7  = s7.pivot_table(index="example", columns="engine", values="mse",  aggfunc="first").sort_index()
ssim7 = s7.pivot_table(index="example", columns="engine", values="ssim", aggfunc="first").sort_index()
fig, axes = plt.subplots(2, 1, figsize=(12.5, 6.8), sharex=True)
axes[0].plot(mse7.index, mse7.SR, "o-", ms=3.5, lw=1, color="#999999", label="SR — single-scale (3×3)")
axes[0].plot(mse7.index, mse7.MR, "o-", ms=3.5, lw=1, color="#1f77b4", label="MR — multiscale (5×5)")
axes[0].set_yscale("log"); axes[0].set_ylabel("final error of the example (MSE, log scale)")
axes[0].set_title("Seed 7 — final error of each of its 99 test examples", fontsize=10)
axes[0].legend(fontsize=8); axes[0].grid(alpha=.3, which="both")
axes[1].plot(ssim7.index, ssim7.SR, "o-", ms=3.5, lw=1, color="#999999", label="SR — single-scale (3×3)")
axes[1].plot(ssim7.index, ssim7.MR, "o-", ms=3.5, lw=1, color="#1f77b4", label="MR — multiscale (5×5)")
axes[1].set_ylabel("final quality of the example (SSIM)")
axes[1].set_xlabel("test example (its id in the 1000-example dataset)")
axes[1].legend(fontsize=8, loc="lower right"); axes[1].grid(alpha=.3)
fig.tight_layout(); plt.show()
print("Seed 7: average error — SR %.4g vs MR %.4g. MR is better on %d of the 99 examples." % (
    mse7.SR.mean(), mse7.MR.mean(), int((mse7.MR < mse7.SR).sum())))'''

MD_COVERAGE = '''\\\n
## 2 · Which examples does each seed test?

The ten seeds do **not** share the same test set. Each seed shuffles the 1000
examples of the dataset in its own random order and keeps the last 99 (a quirk
of the data builder drops the very last one — that is why it is 99 and not 100).
The left panel shows, seed by seed, which examples it tests; the right panel
counts how many seeds test each example.

**How to read it.** Most examples are tested once or twice, and about a third of
the dataset is never tested at all. This is why the fair comparison between SR
and MR is always made *inside one seed* — there the two models see exactly the
same examples — and why averaging over seeds mixes different example sets.'''

COVERAGE = '''\\\n
cov_mat = pd.DataFrame(0, index=range(1000), columns=SEEDS, dtype=int)
for s in SEEDS:
    cov_mat.loc[test_kept[s], s] = 1
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6),
                         gridspec_kw={"width_ratios": [3, 1.2]})
axes[0].imshow(cov_mat.T.values, aspect="auto", cmap="Greys", interpolation="none")
axes[0].set_yticks(range(len(SEEDS)), SEEDS)
axes[0].set_xlabel("dataset example (id 0–999)")
axes[0].set_ylabel("seed")
axes[0].set_title("which examples each seed tests (dark = tested)", fontsize=9)
counts = cov_mat.sum(axis=1)
axes[1].hist(counts.values, bins=range(0, int(counts.max()) + 2), color="#1f77b4", alpha=.8)
axes[1].set_xlabel("number of seeds that test the example"); axes[1].set_ylabel("number of examples")
axes[1].set_title("how often an example is reused", fontsize=9)
axes[1].grid(alpha=.3)
fig.tight_layout(); plt.show()
print("Across the 10 seeds: %d examples never tested, %d tested once, %d tested twice or more." % (
    int((counts == 0).sum()), int((counts == 1).sum()), int((counts >= 2).sum())))'''

MD_DIST = '''\\\n
## 3 · The overall spread of errors, per model

Each blue shape collects the final errors of all 990 test results of one model
(10 seeds × 99 examples). The vertical axis is logarithmic; the widest part of
the shape is where most examples land; the horizontal line is the median; the
thin line spans the easiest to the hardest example.

**How to read it.** MR's shape sits lower — its typical example has about 2.2×
less error than SR's — and it is also narrower: SR does not only make larger
errors, its errors are much more uneven from example to example (×18 between its
easiest and hardest example, against ×10 for MR). The panel on the right pairs
the two models example by example: almost the whole histogram lies to the left
of zero, meaning MR produced the smaller error on 97.6% of the pairs.

(Axes note, consistent with the heatmap: the vertical axis is **log10 of the
error**, not a log-scaled axis — each step of −1 means the error is 10×
smaller; the tick at −3.5 reads as 10⁻³·⁵ ≈ 3×10⁻⁴.)'''

DIST = '''\\\n
fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
for ax, (eng, color) in zip(axes[:2], [("SR", "#999999"), ("MR", "#1f77b4")]):
    v = np.log10(het[het.engine == eng].mse)
    ax.violinplot(v, showmedians=True)
    ax.set_xticks([1], [eng])
    ax.set_ylabel("final error per example — log10(MSE)")
    ax.set_yticks([-4, -3.5, -3, -2.5])
    ax.set_title(f"{eng}: typical error and spread (×{10**v.max()/10**v.min():.0f} easiest→hardest)", fontsize=9)
    ax.grid(alpha=.3)
ratio = het.pivot_table(index=["seed", "example"], columns="engine",
                        values="mse", aggfunc="first")
r = ratio.MR / ratio.SR
axes[2].hist(np.log10(r), bins=40, color="#2ca02c", alpha=.8)
axes[2].axvline(0, color="k", ls="--", lw=1)
axes[2].set_xlabel("error ratio MR / SR — log10 (left of 0: MR better)")
axes[2].set_title(f"Same example, both models: MR wins {(r<1).mean()*100:.1f}% of the time", fontsize=9)
axes[2].grid(alpha=.3)
fig.tight_layout(); plt.show()'''

MD_EXC = '''\\\n
## 4 · The few examples where SR wins

In about 2.4% of the pairs the single-scale model produces the smaller error.
Are those examples where SR handles difficulty better, or simply examples so
easy that both models are already near-perfect and the difference is noise? The
scatter puts all pairs in light grey and marks the SR-won pairs in red.

**How to read it.** The red points sit at the *easy* end of the axis — both
models are already close to perfect there, so the difference between them is
small and does not affect the conclusion. There is no group of hard examples
where SR systematically does better.'''

EXC = '''\\\n
paired = het.pivot_table(index=["seed", "example"], columns="engine",
                         values=["mse", "ssim"], aggfunc="first")
paired.columns = ["_".join(c) for c in paired.columns]
exc = paired[paired.mse_SR < paired.mse_MR].copy()
fig, ax = plt.subplots(figsize=(7.4, 4.4))
ax.loglog(paired.mse_SR, paired.mse_MR, ".", ms=3, alpha=.35, color="#bbbbbb",
          label="all pairs")
ax.loglog(exc.mse_SR, exc.mse_MR, "o", ms=5, color="#d62728", label=f"SR-won pairs ({len(exc)})")
lims = [paired.mse_SR.min() * .8, paired.mse_SR.max() * 1.3]
ax.plot(lims, lims, "k--", lw=1, label="same error for both (diagonal)")
ax.set_xlabel("SR error on the example (MSE, log scale)")
ax.set_ylabel("MR error on the same example (log scale)")
ax.set_title("The pairs where SR wins sit at the easy end", fontsize=10)
ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8)
fig.tight_layout(); plt.show()
print("SR wins %d of 990 pairs; those pairs sit at low error for BOTH models "
      "(median SR error there: %.3g vs %.3g overall)." % (
          len(exc), exc.mse_SR.median(), paired.mse_SR.median()))'''

MD_RANK = '''\\\n
## 5 · Do two seeds of the same model agree on which examples are hard?

If difficulty were a property of the example, two seeds of the *same* model
should rank examples similarly. Because different seeds barely overlap in their
test sets (see §2), this can only be measured on the few examples that two seeds
share. The table below reports, for every pair of SR seeds, how many examples
they share and how well their errors agree on those (rank correlation: 1 = same
ordering, 0 = no relation).

**How to read it.** The overlaps are small, so each number is noisy — read this
as "no strong contradiction" rather than a precise measurement. The stronger
evidence about what makes an example hard is in Part 3.'''

RANK = '''\\\n
rows = []
ex_by_seed = het.groupby("seed").apply(lambda g: g[g.engine == "SR"].set_index("example").mse)
for i, s1 in enumerate(SEEDS):
    for s2 in SEEDS[i + 1:]:
        shared = ex_by_seed[s1].index.intersection(ex_by_seed[s2].index)
        if len(shared) < 4:
            rows.append(dict(seed_pair=f"{s1} vs {s2}", shared_examples=len(shared), rank_agreement=np.nan))
            continue
        rho = stats.spearmanr(ex_by_seed[s1].loc[shared], ex_by_seed[s2].loc[shared]).statistic
        rows.append(dict(seed_pair=f"{s1} vs {s2}", shared_examples=len(shared), rank_agreement=round(rho, 3)))
rk = pd.DataFrame(rows)
print("SR: agreement between two seeds on the examples they share (small overlaps!)")
print(rk.to_string(index=False))
print("\\nTypical overlap: %d examples | typical agreement: %.2f" % (
    int(rk.shared_examples.median()), rk.rank_agreement.median()))'''

MD_HEAT = '''\\\n
## 6 · All 20 runs together

Every row is one run (a model with one seed) — the ten SR rows on top, the ten
MR rows below; every column is a dataset example sorted by id. The colour is
that run's final error for that example (log scale); **light grey** marks the
examples that run did *not* test (each seed only tests its own 99).

**How to read it.** Each row shows exactly that run's 99 tested examples —
about 15% of the columns — so the grey is expected, not missing data. Within
the coloured cells, the SR rows show groups of examples that every SR seed
finds hard, while the MR rows are more even, and the stripes do not line up
between the two models: what is hard for SR is often easy for MR. The grey
pattern also makes the sparse overlap between seeds (§2) visible.'''

HEAT = '''\\\n
order = het.sort_values(["engine", "seed"])
runs_order = []
for e in ["SR", "MR"]:
    for s in SEEDS:
        if len(order[(order.engine == e) & (order.seed == s)]):
            runs_order.append((e, s))
ex_sorted = sorted(het.example.unique())
mat = np.full((len(runs_order), len(ex_sorted)), np.nan)
pos_ex = {e: i for i, e in enumerate(ex_sorted)}
for (e, s), g in order.groupby(["engine", "seed"]):
    ri = runs_order.index((e, s))
    for _, row in g.iterrows():
        mat[ri, pos_ex[row.example]] = np.log10(row.mse)

cmap = plt.get_cmap("viridis").copy()
cmap.set_bad("0.90")                       # light grey = example not in that run's test set
fig, ax = plt.subplots(figsize=(13, 5.8))
im = ax.imshow(mat, aspect="auto", cmap=cmap, interpolation="nearest")
ax.set_yticks(range(len(runs_order)),
              ["%s · seed %d" % (e, s) for e, s in runs_order], fontsize=7)
ax.axhline(len(runs_order) / 2 - 0.5, color="white", lw=2)   # separator SR | MR
ax.set_xlabel("dataset example (id 0–999)")
ax.set_title("Final error of every tested example, for every run\\n"
             "(light grey = the example is not in that run's test set)", fontsize=9)
fig.colorbar(im, ax=ax, pad=0.01, label="error (log10 MSE)")
fig.tight_layout(); plt.show()

filled = (~np.isnan(mat)).sum(axis=1)
print("Rows on the heatmap: %d (10 SR + 10 MR, the recommended recipe)." % len(runs_order))
print("Tested examples per row: min %d, max %d — every run contributes its 99 examples."
      % (filled.min(), filled.max()))'''

MD_PART2 = '''\\\n
---
# Part 2 — Watching the optimization itself

Everything so far used the *final* error of each example. To see *how* each
example gets there, extra runs were performed with the error **recorded at
every epoch** while each example was being inverted (1000 epochs × 101
inversions: the 99 test examples, then Marmousi, then Sigsbee). This section
compares the two engines **on the same seed, 1129** — and that choice matters:
the seed fixes the train/test split, so both runs invert **the same 99 test
examples** and their average curves can be compared directly, epoch by epoch.

Seed 1129 is where the two engines finish **closest** (MR only 16% below SR,
versus 45–70% on every other seed) — the hardest case for the "MR is the
better engine" conclusion. The price: this mix is SR's best seed, so it
flatters SR; treat every MR advantage measured here as a lower bound on the
typical one.

Both re-runs finished with exactly the same final numbers as the original
fleet runs, so they are faithful replays, not different experiments. (A third
instrumented run — MR with seed 701 — also exists in the tracking server; it
is not used here.)

(Recording every epoch was switched off in the main fleet to keep the tracking
server fast — decision ADR 0004 — which is why these runs exist separately.)'''

OPT_FETCH = '''\\\n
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
assert len(oc_runs) == 3, "optim-curves should hold the 3 instrumented runs"

def reconstruct_blocks(run):
    """Rebuild the (101 targets × 1000 epochs) table of recorded errors.

    MLflow returns the records out of order, so for every epoch number we
    collect the 101 values (one per target) and sort them by the time they
    were written — the targets are inverted strictly one after another.
    """
    hist = client.get_metric_history(run.info.run_id, "train_loss")
    steps = np.array([m.step for m in hist])
    vals  = np.array([m.value for m in hist])
    ts    = np.array([m.timestamp for m in hist])
    assert len(hist) == 101000, len(hist)
    M = np.full((101, 1000), np.nan)
    for s in np.unique(steps):
        idx = np.where(steps == s)[0]
        assert len(idx) == 101, (s, len(idx))
        idx = idx[np.argsort(ts[idx], kind="stable")]
        M[:, s - 1] = vals[idx]          # epochs are numbered 1..1000
    # sanity check: the last-epoch average over the 99 test examples must match
    # the final number the run itself reported.
    rep = run.data.metrics["inversion_mse_mean_test_set"]
    assert abs(M[:-2, -1].mean() - rep) / rep < 1e-4
    return M

oc_M = {eng: reconstruct_blocks(r) for eng, r in oc.items()}
print("Rebuilt the epoch-by-epoch table for both re-runs: 101 targets × 1000 epochs each.")'''

MD_OPTMEAN = '''\\\n
## 7 · How the average error falls, epoch by epoch

The curves show the **average error over the 99 test examples** as the
optimization proceeds; the shaded band shows how much the examples differ from
one another. The thin vertical lines mark the moment each model first reaches
2×, 1.5×, 1.2× and 1.05× of its own final error — a plain way of saying "almost
done improving". The two small panels do the same for Marmousi and Sigsbee, the
two field examples that are *not* part of the training data.

**How to read it.** Both models improve quickly for the first 100–350 epochs and
then spend more than half of the budget on the last 5% — the optimization is
limited by convergence, not by the starting point. On this same-seed pair MR is
ahead for the whole run: it starts far lower, SR nearly catches up around epoch
250 (the gap shrinks to ~2%), and MR's slow late improvement re-opens the lead,
finishing 16% lower. Head-to-head on the same examples, MR finishes better on
83 of the 99.'''

OPT_MEAN = '''\\\n
def tier_crossings(curve, factors=(2.0, 1.5, 1.2, 1.05)):
    """first epoch where the curve reaches each factor of its own final value"""
    out = {}
    for f in factors:
        idx = np.where(curve <= curve[-1] * f)[0]
        out[f] = int(idx[0]) if len(idx) else None
    return out

ENGINES_OC = [("SR", "SR (3×3), seed 1129", "#777777"),
              ("MR", "MR (5×5), seed 1129", "#1f77b4")]
x = np.arange(1, 1001)
fig = plt.figure(figsize=(13, 7.6))
gs = fig.add_gridspec(2, 2, width_ratios=[1.65, 1], hspace=.34, wspace=.22)
ax0 = fig.add_subplot(gs[:, 0]); ax1 = fig.add_subplot(gs[0, 1]); ax2 = fig.add_subplot(gs[1, 1])
panels = [(ax0, None, "average over the 99 test examples"),
          (ax1, 99, "Marmousi (not seen in training)"),
          (ax2, 100, "Sigsbee (not seen in training)")]
for ax, row, title in panels:
    for eng, label, color in ENGINES_OC:
        M = oc_M[eng]
        curve = M[:-2].mean(axis=0) if row is None else M[row]
        std = M[:-2].std(axis=0) if row is None else None
        cr = tier_crossings(curve)
        ax.plot(x, curve, color=color, lw=1.5, label="%s — final error %.3g" % (label, curve[-1]))
        if std is not None:
            ax.fill_between(x, np.maximum(curve - std, 1e-6), curve + std,
                            color=color, alpha=.13, lw=0)
        for f in (2.0, 1.5, 1.2, 1.05):
            c = cr[f]
            if c is not None:
                ax.axvline(x[c], color=color, ls=":" if f >= 1.5 else "--", lw=.9, alpha=.55)
    ax.set_yscale("log"); ax.grid(alpha=.25, which="both")
    ax.set_title(title, fontsize=10); ax.set_xlabel("optimization epoch")
sr_mean = oc_M["SR"][:-2].mean(axis=0)
for f in (2.0, 1.5, 1.2, 1.05):
    c = tier_crossings(sr_mean)[f]
    if c is not None:
        ax0.text(x[c], ax0.get_ylim()[1] * .55, "%gx" % f, fontsize=7, rotation=90,
                 va="top", ha="right", color="#777777", alpha=.8)
ax0.set_ylabel("average error (MSE, log scale)")
ax0.legend(fontsize=8, loc="upper right"); ax1.legend(fontsize=7); ax2.legend(fontsize=7)
fig.suptitle("The error at every epoch during the inversion\\n"
             "(same seed 1129 for both engines; final numbers identical to the fleet runs)",
             fontsize=10.5, y=.98)
plt.show()

rows = []
for eng, label, _ in ENGINES_OC:
    M = oc_M[eng]
    for name, curve in [("99 test examples (average)", M[:-2].mean(axis=0)),
                        ("Marmousi", M[99]), ("Sigsbee", M[100])]:
        cr = tier_crossings(curve)
        rows.append(dict(model=label.split(",")[0], target=name,
                         final_error=round(curve[-1], 8),
                         **{"reaches 2× of final (epoch)": cr[2.0],
                            "1.5×": cr[1.5], "1.2×": cr[1.2], "1.05×": cr[1.05]}))
pd.DataFrame(rows)'''

MD_OPTEX = '''\\\n
## 8 · A few individual examples, epoch by epoch

The average hides the variety — here are five test examples of each model (its
easiest, its 25%, median, 75% and hardest, ranked by final error) followed
through the whole optimization.

**How to read it.** Every curve starts high — the inversion begins from a smooth
guess — and falls. Easy examples flatten early and stay flat; hard ones keep
creeping down for hundreds of epochs. The staircase plateaus appear because the
learning rate is reduced partway through, which slows the improvement on
purpose.'''

OPT_EXAMPLES = '''\\\n
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
for ax, eng, color in [(axes[0], "SR", "#777777"), (axes[1], "MR", "#1f77b4")]:
    seed = 1129  # same seed for both engines (identical test examples)
    M = oc_M[eng]
    final = M[:-2, -1]
    order = np.argsort(final)
    picks = [order[0], order[len(order) // 4], order[len(order) // 2],
             order[3 * len(order) // 4], order[-1]]
    labels = ["easiest", "25%", "median", "75%", "hardest"]
    for c, (pi, lab) in zip(plt.cm.viridis(np.linspace(.05, .9, 5)), zip(picks, labels)):
        ax.plot(x, M[pi], lw=1.2, color=c,
                label="%s — example %d" % (lab, test_kept[seed][pi]))
    ax.set_yscale("log"); ax.grid(alpha=.25, which="both")
    ax.set_title("%s — five test examples, easiest to hardest" % eng, fontsize=10)
    ax.set_xlabel("optimization epoch")
    ax.legend(fontsize=7, loc="upper right")
axes[0].set_ylabel("error of the example (MSE, log scale)")
fig.tight_layout(); plt.show()'''

MD_PART3 = '''\\\n
---
# Part 3 — Does the pattern depend on the starting point?

## 9 · Moving the starting point to another training example — all 10 seeds

The inversion begins from a "smooth guess" that the network encodes from a
training example — by default training example 10. To check whether the
difficulty pattern above belongs to the *examples* or to that *starting point*,
the whole recipe was repeated with training example 500 instead — for **every
seed of both models** (20 runs; the fleet's example-10 runs serve as the
baseline: same seeds, so exactly the same test examples).

(A detail worth knowing: only the `trained_lowres_train` mode uses the chosen
training example. The plain `trained_lowres` mode always starts each example
from its own smooth version and ignores this choice entirely. And example 500
happens to be in the test split of seeds 433 and 997 — for those two seeds the
one self-initializing example is left out, leaving 98 paired examples.)'''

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

init_rows = []
for eng, k in [("SR", 3), ("MR", 5)]:
    for seed in SEEDS:
        sub = f"_k{k}_deeper_seed{seed}_trained_lowres_train_lr0.1_"
        r500, r10 = find_run(IS_EXP, sub), find_run(FE_EXP, sub)
        m500, m10 = hist_sorted(r500.info.run_id, "inversion_mse_values"), hist_sorted(r10.info.run_id, "inversion_mse_values")
        s500, s10 = hist_sorted(r500.info.run_id, "inversion_ssim_values"), hist_sorted(r10.info.run_id, "inversion_ssim_values")
        selfpos = test_kept[seed].index(500) if 500 in test_kept[seed] else None
        if selfpos is not None:   # seeds 433/997: drop the one self-initializing example
            keep = [i for i in range(len(m500)) if i != selfpos]
            m500, m10, s500, s10 = m500[keep], m10[keep], s500[keep], s10[keep]
        init_rows.append(dict(
            engine=eng, seed=seed, n=len(m500), selfinit_dropped=selfpos is not None,
            rho_mse=stats.spearmanr(m500, m10).statistic,
            rho_ssim=stats.spearmanr(s500, s10).statistic,
            wins=int((m500 < m10).sum()),
            level_ratio=m500.mean() / m10.mean(),
            avg500=m500.mean(), avg10=m10.mean(),
            spread500=m500.max() / m500.min(), spread10=m10.max() / m10.min()))
init_stats = pd.DataFrame(init_rows)
print("Paired per-example errors for 10 seeds x 2 models: start = training example 500 vs 10.")
print("Seeds 433 and 997: example 500 is inside their test split; that one example is excluded (98 pairs).")'''

MD_INITPLOT = '''\\\n
**How to read it.** Each dot is one seed. Left: how well the *ordering* of
examples agrees between the two starting points (1 = identical ordering, 0 =
unrelated). Right: how the *average* error moved (1.0 = unchanged; below 1.0 =
the new start is better).

- **The ordering is robust.** For SR the agreement is near-perfect in every
  seed (median 0.991; nine of ten seeds ≥ 0.95); for MR it is strong in all ten
  (median 0.895; every seed ≥ 0.70). *Which* examples are hard does not depend
  on the starting point.
- **The overall level barely moves — with rare exceptions.** The median change
  is +0.1% for SR and −1.1% for MR. A few seeds shift by ±10% in either
  direction (MR seed 7 is 39% *worse* with start 500; seeds 307/701/853/997 are
  5–9% *better*) — so there is no reliably better training example, and the
  starting point is not a lever worth tuning.
- **The spread stays stable** (each seed's easiest-to-hardest range matches
  between its two runs), and the MR-beats-SR verdict holds under both starts.'''

INIT_PLOT = '''\\\n
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
rng = np.random.default_rng(0)
for ax, col, ylab in [(axes[0], "rho_mse", "rank agreement between the two starts (1 = same ordering)"),
                      (axes[1], "level_ratio", "average error, start 500 / start 10 (1.0 = unchanged)")]:
    for i, (eng, color) in enumerate([("SR", "#999999"), ("MR", "#1f77b4")]):
        v = init_stats[init_stats.engine == eng][col]
        ax.scatter(np.full(len(v), i) + rng.uniform(-.08, .08, len(v)), v,
                   s=46, color=color, label=f"{eng} — 10 seeds")
        med = v.median()
        ax.hlines(med, i - .22, i + .22, color=color, lw=2.5)
        ax.text(i + .27, med, "median %.3f" % med, fontsize=8, va="center", color=color)
    ax.set_xticks([0, 1], ["SR (3×3)", "MR (5×5)"])
    ax.set_ylabel(ylab); ax.grid(alpha=.3, axis="y"); ax.legend(fontsize=8, loc="lower left")
axes[1].axhline(1.0, color="k", ls="--", lw=1)
axes[1].set_ylim(0.85, 1.45)
fig.suptitle("Starting point = training example 500 instead of 10 — every seed, both models", fontsize=10.5)
fig.tight_layout(); plt.show()

init_stats[["engine", "seed", "n", "rho_mse", "rho_ssim", "wins",
            "level_ratio", "avg500", "avg10", "selfinit_dropped"]].round(
    {"rho_mse": 3, "rho_ssim": 3, "level_ratio": 3, "avg500": 8, "avg10": 8})'''

TITLE = '''\\\n
# Understanding the SR × MR comparison — auxiliary plots

This notebook is the step-by-step companion to the campaign report
(`inversion_campaign_summary.ipynb`). It repeats the analysis piece by piece,
with more pictures and plainer explanations, so that every number in the report
can be checked by eye.

**The two models being compared**

- **SR** — the single-scale model (3×3 kernels).
- **MR** — the multiscale model (5×5 kernels).

**Where the numbers come from**

- *The main fleet*: the underlying network was retrained 10 times (seeds 7 to
  1129). Each retrained model then ran the inversion stage on its own 99 test
  examples — 99 separate inversions of 1000 epochs each — recording the final
  error of every example. Because the test split depends only on the seed, the
  same seed gives SR and MR *exactly the same* 99 examples, which is what makes
  the head-to-head comparisons fair.
- *Two special re-runs* (Part 2): one run per model that also recorded the error
  **at every epoch**, so we can watch the optimization happen.
- *A starting-point test* (Part 3): the recipe repeated with a different
  training example as the smooth starting guess.

**How this notebook is organized**

- **Part 1** — final results: what each test example costs each model.
- **Part 2** — the epoch-by-epoch view from the re-runs (all per-epoch plots are
  kept together here).
- **Part 3** — moving the starting point.'''

cells = [
    md(TITLE),
    md("## Setup — load the libraries and connect to the tracking server"),
    code(SETUP),
    md("## Load the fleet results (recommended recipe: final errors per example)"),
    code(FETCH),
    md(MD_PART1),
    md(MD_CURVES), code(CURVES),
    md(MD_COVERAGE), code(COVERAGE),
    md(MD_DIST), code(DIST),
    md(MD_EXC), code(EXC),
    md(MD_RANK), code(RANK),
    md(MD_HEAT), code(HEAT),
    md(MD_PART2),
    code(OPT_FETCH),
    md(MD_OPTMEAN), code(OPT_MEAN),
    md(MD_OPTEX), code(OPT_EXAMPLES),
    md(MD_PART3),
    code(INIT_FETCH),
    md(MD_INITPLOT), code(INIT_PLOT),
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
