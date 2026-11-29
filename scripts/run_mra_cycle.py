#!/usr/bin/env python3
"""AE_MR_A full-cycle orchestrator (gs -> refits), mirroring the SR campaign.

SR protocol (recovered from MLflow, 2026-11-29):
  - one grid-search execution PER KERNEL SIZE (K in 3,5,7,9,13), each a
    4-lr x 5-fold grid; the parent run logs `BEST index` (index into the
    lr list [0.01, 0.001, 0.0001, 0.0005] of src/processing/gs_grid.py)
  - the winning lr child run id becomes the refit's BEST_RUN_ID
  - refits: 5 kernels x 10 MCCV seeds = 50 runs (500 epochs each);
    selection for inference/inversion happens later (top-3 by primary
    metric) — NOT here.

MR-A differences: FM_TYPE=AE_MR_A (fm.type tag + run-label segment),
multiscale data (4x rows, identity pairing), same epochs.

All runs use the legacy experiment names (ADR-0003 exception):
  gs    -> encdec.highres.gs.seed.0
  refit -> encdec.highres.refit.seed.<seed>

Interruption-safe: re-running skips gs executions whose parent already
has `BEST index`, and refit seed/kernel pairs that already have a FINISHED
AE_MR_A run. Cluster-side only: run inside the container on gr14b01n01.

Usage (inside the container, from the repo root):
  nohup python scripts/run_mra_cycle.py > mra_cycle.log 2>&1 &
"""
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URI = "http://gr14sm02.ep.petrobras.com.br:31947/api/2.0/mlflow"
GS_EXPERIMENT = "encdec.highres.gs.seed.0"
LR_ORDER = [0.01, 0.001, 0.0001, 0.0005]  # order of param_grid_base['lr']
KERNELS = [3, 5, 7, 9]                    # 13x13 dropped per user decision (2026-11-29):
                                          # its gs run was killed and its MLflow runs deleted.
                                          # To re-add for full SR parity, put 13 back in this
                                          # list — gs_state/refits will pick it up unchanged.
SEEDS = [7, 79, 181, 307, 433, 571, 701, 853, 997, 1129]
GPUS = [0, 1, 2, 3]
GEMINI_MODELS_DIR = "/gemini/tg/ntbs/doutorado/5semestre/estudo.orientado/deeptomograph_data/models"
FM_TYPE = "AE_MR_A"
STALE_S = 12 * 3600  # a gs parent without BEST index older than this is relaunched


def post(path, payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(URI + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())


def exp_id(name):
    for e in post("/experiments/search", {"max_results": 1000, "view_type": "ACTIVE_ONLY"})["experiments"]:
        if e["name"] == name:
            return e["experiment_id"]
    raise RuntimeError(f"experiment not found: {name}")


def runs_in(exp_name):
    out, token = [], None
    eid = exp_id(exp_name)
    while True:
        payload = {"experiment_ids": [eid], "run_view_type": 1, "max_results": 1000}
        if token:
            payload["page_token"] = token
        r = post("/runs/search", payload)
        out += r.get("runs", [])
        token = r.get("next_page_token")
        if not token:
            return out


def tags_of(run):
    return {t["key"]: t["value"] for t in run["data"]["tags"]}


def params_of(run):
    return {p["key"]: p["value"] for p in run["data"]["params"]}


def metrics_of(run):
    return {m["key"]: m["value"] for m in run["data"].get("metrics", [])}


def log(msg):
    print(time.strftime("[%Y-%m-%d %H:%M:%S]"), msg, flush=True)


def launcher_env(**kw):
    env = dict(os.environ)
    env.update({k: str(v) for k, v in kw.items()})
    return env


def gs_state(kernel):
    """('done', parent_run) | ('running', parent_run) | ('missing'|'stale', parent|None)."""
    want = f"ENCDEC_GS_high_{kernel}x{kernel}_deeper_seed0"
    candidates = []
    for r in runs_in(GS_EXPERIMENT):
        tags = tags_of(r)
        if tags.get("fm.type") != FM_TYPE:
            continue
        if any(t["key"] == "mlflow.parentRunId" for t in r["data"]["tags"]):
            continue  # subruns; only top-level executions carry BEST index
        name = tags.get("run_name") or r["info"].get("run_name") or ""
        if want not in name:
            continue
        candidates.append(r)
    if not candidates:
        return "missing", None
    parent = max(candidates, key=lambda r: r["info"]["start_time"])
    if "BEST index" in metrics_of(parent):
        return "done", parent
    age = time.time() * 1000 - parent["info"]["start_time"]
    return ("running", parent) if age < STALE_S * 1000 else ("stale", parent)


def best_child_of(parent):
    """Winning-lr child run id (the refit's BEST_RUN_ID), SR protocol."""
    best_index = int(metrics_of(parent)["BEST index"])
    want_lr = LR_ORDER[best_index]
    kids = [r for r in runs_in(GS_EXPERIMENT)
            if any(t["key"] == "mlflow.parentRunId" and t["value"] == parent["info"]["run_id"]
                   for t in r["data"]["tags"])]
    lrs = {float(params_of(k).get("lr", -1)): k for k in kids}
    assert set(lrs) == set(LR_ORDER), f"unexpected gs children lrs: {sorted(lrs)} (want {LR_ORDER})"
    return lrs[want_lr]["info"]["run_id"], want_lr


def run_gs(kernel):
    log(f"gs K={kernel}: launching")
    subprocess.run(["bash", "scripts/run_grid_search.sh"], cwd=REPO, check=True,
                   env=launcher_env(ARCH="encdec", RES="high", DATASET="deep", SEED=0,
                                    K=kernel, FM_TYPE=FM_TYPE, GS_EXPERIMENT=GS_EXPERIMENT),
                   stdout=open(os.path.join(REPO, "experiments", f"mra_gs_{kernel}x{kernel}.log"), "w"),
                   stderr=subprocess.STDOUT)


def refit_done(kernel, seed):
    return finished_refit_run_id(kernel, seed) is not None


def finished_refit_run_id(kernel, seed):
    """Run id of the latest FINISHED AE_MR_A refit for this kernel/seed, else None."""
    want = f"REFIT__ENCDEC_REFIT_high_{kernel}x{kernel}_deeper_seed{seed}"
    best = None
    for r in runs_in(f"encdec.highres.refit.seed.{seed}"):
        tags = tags_of(r)
        if tags.get("fm.type") != FM_TYPE:
            continue
        name = tags.get("run_name") or r["info"].get("run_name") or ""
        if name.startswith(want) and r["info"]["status"] == "FINISHED":
            if best is None or r["info"]["start_time"] > best["info"]["start_time"]:
                best = r
    return best["info"]["run_id"] if best else None


def run_refit(kernel, seed, best_run_id, gpu):
    log(f"refit K={kernel} seed={seed}: launching on gpu {gpu} (best={best_run_id[:8]})")
    subprocess.run(["bash", "scripts/run_refit.sh"], cwd=REPO, check=True,
                   env=launcher_env(ARCH="encdec", RES="high", DATASET="deep", SEED=seed,
                                    K=kernel, FM_TYPE=FM_TYPE,
                                    BEST_RUN_ID=best_run_id,
                                    BEST_RUN_EXPERIMENT=GS_EXPERIMENT,
                                    REFIT_EXPERIMENT=f"encdec.highres.refit.seed.{seed}",
                                    CUDA_ID=gpu, MAX_EPOCHS=500),
                   stdout=open(os.path.join(REPO, "experiments",
                                            f"mra_refit_{kernel}x{kernel}_seed{seed}.log"), "w"),
                   stderr=subprocess.STDOUT)
    log(f"refit K={kernel} seed={seed}: DONE")


def run_downstream(kernel, seed, refit_run_id, gpu):
    """Pilot downstream: inference then inversion from a FINISHED refit."""
    env = launcher_env(ARCH="encdec", RES="high", DATASET="deep", SEED=seed,
                       K=kernel, FM_TYPE=FM_TYPE,
                       REFIT_RUN_ID=refit_run_id,
                       REFIT_EXPERIMENT=f"encdec.highres.refit.seed.{seed}",
                       MODEL_PATH=GEMINI_MODELS_DIR,
                       DEVICE="cuda:all", CUDA_ID=gpu)
    for stage, script in (("inference", "scripts/run_inference.sh"),
                          ("inversion", "scripts/run_inversion.sh")):
        log(f"downstream {stage} K={kernel} seed={seed}: launching (refit {refit_run_id[:8]})")
        subprocess.run(["bash", script], cwd=REPO, check=True, env=env,
                       stdout=open(os.path.join(REPO, "experiments",
                                                f"mra_{stage}_5x5_seed{seed}.log"), "w"),
                       stderr=subprocess.STDOUT)
        log(f"downstream {stage} K={kernel} seed={seed}: DONE")


def main():
    only_gs = "--gs-only" in sys.argv
    pilot = "--pilot" in sys.argv
    kernels = [5] if pilot else KERNELS
    seeds = [7, 79, 571] if pilot else SEEDS
    log(f"=== AE_MR_A {'pilot' if pilot else 'cycle'} start (kernels={kernels}, seeds={seeds}) ===")

    # ---- phase 1: one gs execution per kernel size (sequential; each uses all GPUs)
    best_ids = {}
    for kernel in kernels:
        while True:
            state, parent = gs_state(kernel)
            if state == "done":
                best_ids[kernel] = best_child_of(parent)
                log(f"gs K={kernel}: already done (best lr {best_ids[kernel][1]})")
                break
            if state in ("running",):
                log(f"gs K={kernel}: in progress, waiting 10 min")
                time.sleep(600)
                continue
            run_gs(kernel)
            # the launcher blocks until the app exits; give MLflow a moment,
            # then re-check before any relaunch decision
            for _ in range(3):
                time.sleep(60)
                state, parent = gs_state(kernel)
                if state == "done":
                    break
            if state == "done":
                best_ids[kernel] = best_child_of(parent)
                log(f"gs K={kernel}: finished (best lr {best_ids[kernel][1]})")
                break
            log(f"gs K={kernel}: launcher returned without BEST index (state={state}); retrying")
    if only_gs:
        log("=== --gs-only: stopping before refits ===")
        return

    # ---- phase 2: 50 refits, 4 concurrent (one per GPU), campaign kernels first
    jobs = [(k, s) for k in kernels for s in seeds]
    jobs = [(k, s) for (k, s) in jobs if not refit_done(k, s)]
    log(f"phase 2: {len(jobs)} refits to run")
    gpu_queue = list(GPUS)
    lock_free = __import__("threading").Lock()

    def worker(job):
        kernel, seed = job
        gpu = None
        with lock_free:
            if gpu_queue:
                gpu = gpu_queue.pop(0)
        if gpu is None:
            time.sleep(120)
            return worker(job)  # wait for a free GPU
        try:
            run_refit(kernel, seed, best_ids[kernel][0], gpu)
        except subprocess.CalledProcessError as exc:
            log(f"refit K={kernel} seed={seed}: FAILED (exit {exc.returncode}); will retry on next cycle")
        finally:
            with lock_free:
                gpu_queue.append(gpu)

    with ThreadPoolExecutor(max_workers=len(GPUS)) as pool:
        list(pool.map(worker, jobs))
    if pilot:
        log("phase 3: pilot downstream (inference + inversion, sequential on gpu 0)")
        for seed in seeds:
            rid = finished_refit_run_id(5, seed)
            if rid is None:
                log(f"downstream seed={seed}: no FINISHED 5x5 refit found, skipping")
                continue
            run_downstream(5, seed, rid, GPUS[0])
    log("=== AE_MR_A cycle complete ===")


if __name__ == "__main__":
    main()
