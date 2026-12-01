#!/usr/bin/env bash
# Launch the two best-seed latent-inversion runs (SR-k3 seed 1129 / MR-k5 seed 701,
# recommended recipe trained_lowres @ lr=0.1, e1000, TARGETS=all).
# Defaults reproduce the instrumented optimization-curve runs; override via env:
#   INV_EXPERIMENT  (default encdec.highres.inversion.optim-curves)
#   LATENT_IDX      (default 10 — the trained_lowres init source train example)
#   LOG_EPOCH       (default 1 = per-epoch curves; 0 = fleet-throttled, ADR 0004)
#   TAG_SUFFIX      (default empty; appended to log names)
#
# Usage (run ON the allocated node, e.g. via ssh):
#   bash scripts/launch_optim_curves.sh <slurm_jobid> [gpu_k3] [gpu_k5]
#
# Runs: SR-k3 seed 1129 and MR-k5 seed 701 (best seeds of the recommended
# recipe, trained_lowres @ lr=0.1, e1000, TARGETS=all), logging per-epoch
# curves into experiment encdec.highres.inversion.optim-curves.
#
# Hard-won launch rules (do not "simplify"):
#  * srun --jobid=<JOBID> --overlap  -> the app lives inside the allocation's
#    cgroup. Nothing survives the end of the allocation: when the job ends
#    (expiry, reboot, cancel) slurm sweeps BOTH step processes and detached
#    orphans. Job 42903's end killed two mid-flight runs this way.
#  * INV_LOG_EPOCH=1 must be set INSIDE bash -c: singularity's `-e` scrubs
#    the outer environment.
#  * --nv is mandatory: without it the app crashes at task_processing.py
#    (torch.cuda.stream AttributeError, no CUDA).
#  * Never pgrep/kill by script path under singularity: containerized python
#    renames to pt_main_thread. Check nvidia-smi --query-compute-apps and
#    MLflow instead.
#  * Runs show FINISHED in MLflow from creation; completion is signaled by
#    the final metrics (inversion_ssim_mean_test_set), not status.
set -eu

JOBID=${1:?usage: launch_optim_curves.sh <slurm_jobid> [gpu_k3] [gpu_k5]}
GPU_K3=${2:-0}
GPU_K5=${3:-1}

HREPO="$(cd "$(dirname "$0")/.." && pwd)"
# NOTE (dez/2026): SIF/MP/OOD intentionally use the beegfs directory
# "5semestre" — the "5semestre.2024.2" alias under /gemini flaps on freshly
# rebooted beegfs clients (intermittently unresolvable on both nodes). Same
# content: identical SIF size/date, data_new_and_bigger, models, ood_models.npz.
CREPO=${CREPO:-/tgdesenv/doutorado/5semestre.2024.2/estudo.orientado/projetos/foundation_models/ls-fwi}
SIF=${SIF:-/gemini/tg/ntbs/doutorado/5semestre/estudo.orientado/docker/dt2_v4.sif}
MP=${MP:-/gemini/tg/ntbs/doutorado/5semestre/estudo.orientado/deeptomograph_data/models}
OOD=${OOD:-/gemini/tg/ntbs/doutorado/5semestre/estudo.orientado/deeptomograph_data/ood_models.npz}
LOGDIR=$HREPO/experiments/inversion/logs/optim_curves
# knobs for reusing this launcher with other settings (e.g. init-sensitivity runs):
INV_EXPERIMENT=${INV_EXPERIMENT:-encdec.highres.inversion.optim-curves}
LATENT_INIT=${LATENT_INIT:-trained_lowres}   # NOTE: trained_lowres ignores LATENT_IDX
                                             # (init = the TARGET's own lowres/suave3);
                                             # use trained_lowres_train to init from
                                             # TRAIN example LATENT_IDX's lowres.
LATENT_IDX=${LATENT_IDX:-10}
LOG_EPOCH=${LOG_EPOCH:-1}          # 1 = per-epoch curves (ADR 0004 opt-in); 0 = fleet-throttled
TAG_SUFFIX=${TAG_SUFFIX:-}         # appended to log names, e.g. _init500
mkdir -p "$LOGDIR"

BINDS=/gemini:/gemini,/bw1nfs1:/bw1nfs1,/env_modules:/env_modules,/tgdesenv/src/proj0/ntbs:/tgdesenv

launch() { # tag gpu K FM_TYPE SEED REFIT_ID REFIT_EXP
    local tag=$1 gpu=$2 K=$3 FM=$4 SEED=$5 REFIT=$6 REXP=$7
    setsid nohup srun --jobid="$JOBID" --overlap \
        singularity exec --nv -e --bind "$BINDS" "$SIF" bash -c \
"cd $CREPO && INV_LOG_EPOCH=$LOG_EPOCH ARCH=encdec RES=high DATASET=deep K=$K FM_TYPE=$FM \
SEED=$SEED REFIT_RUN_ID=$REFIT REFIT_EXPERIMENT=$REXP MODEL_PATH=$MP OOD_NPZ=$OOD \
TARGETS=all INV_EXPERIMENT=$INV_EXPERIMENT \
LATENT_INIT=$LATENT_INIT MAX_EPOCHS=1000 LATENT_IDX=$LATENT_IDX LR=0.1 CUDA_ID=$gpu \
bash scripts/run_inversion.sh" \
        > "$LOGDIR/$tag$TAG_SUFFIX.out" 2>&1 < /dev/null &
    echo "[ LAUNCH ] $tag$TAG_SUFFIX  gpu=$gpu  job=$JOBID  exp=$INV_EXPERIMENT  latent_idx=$LATENT_IDX  log=$LOGDIR/$tag$TAG_SUFFIX.out"
}

# Sanity: allocation must be alive before launching anything.
srun --jobid="$JOBID" --overlap hostname

launch sr1129 "$GPU_K3" 3 AE_SR   1129 4e1a2356100a45778f42f86b9877fc8b encdec.highres.refit.seed.1129
launch mr701v2 "$GPU_K5" 5 AE_MR_A 701 87259b095fb14780847e82b902fee84d encdec.highres.refit.seed.701
