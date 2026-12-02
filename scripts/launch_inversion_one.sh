#!/usr/bin/env bash
# Launch ONE latent-inversion run inside a live Slurm allocation.
#
# Usage (on the allocated node):
#   bash scripts/launch_inversion_one.sh <jobid> <gpu> <K> <FM_TYPE> <SEED> \
#        <REFIT_RUN_ID> <REFIT_EXPERIMENT> [tag]
#
# Env knobs (defaults reproduce the instrumented optimization-curve runs):
#   INV_EXPERIMENT  (default encdec.highres.inversion.optim-curves)
#   LATENT_INIT     (default trained_lowres; NOTE it ignores LATENT_IDX —
#                    use trained_lowres_train to start from TRAIN example LATENT_IDX)
#   LATENT_IDX      (default 10)
#   LOG_EPOCH       (default 1 = per-epoch curves; 0 = fleet-throttled, ADR 0004)
#   LR / MAX_EPOCHS / TARGETS   (defaults 0.1 / 1000 / all)
#   LOGDIR          (default experiments/inversion/logs/optim_curves)
#   NODE            (optional: pin the run to one node of a multi-node
#                    allocation via `srun -w <node>` — needed when the
#                    allocation is shared, e.g. with another agent session)
#
# Launch rules (learned the hard way — do not "simplify"):
#   * srun --jobid=<JOBID> --overlap  -> the app lives inside the allocation's
#     cgroup; nothing survives the end of the allocation (job-end = sweep).
#   * srun's stdin must be redirected (< /dev/null) or it eats enclosing
#     while-read loops.
#   * INV_LOG_EPOCH must be set INSIDE bash -c: singularity's `-e` scrubs the
#     outer environment.
#   * --nv is mandatory: without it the app crashes at task_processing.py
#     (torch.cuda.stream AttributeError, no CUDA).
#   * Never pgrep/kill by script path under singularity: containerized python
#     renames to pt_main_thread. Check nvidia-smi --query-compute-apps and
#     MLflow instead.
#   * Runs show FINISHED in MLflow from creation; completion is signaled by the
#     final metrics (inversion_ssim_mean_test_set), not by status.
set -eu

JOBID=${1:?usage: launch_inversion_one.sh <jobid> <gpu> <K> <FM_TYPE> <SEED> <REFIT_RUN_ID> <REFIT_EXPERIMENT> [tag]}
GPU=${2:?}
K=${3:?}
FM=${4:?}
SEED=${5:?}
REFIT=${6:?}
REXP=${7:?}
TAG=${8:-inv_k${K}_seed${SEED}}

HREPO="$(cd "$(dirname "$0")/.." && pwd)"
CREPO=${CREPO:-/tgdesenv/doutorado/5semestre.2024.2/estudo.orientado/projetos/foundation_models/ls-fwi}
# stable beegfs dir "5semestre" (the 5semestre.2024.2 alias flaps post-reboot)
SIF=${SIF:-/gemini/tg/ntbs/doutorado/5semestre/estudo.orientado/docker/dt2_v4.sif}
MP=${MP:-/gemini/tg/ntbs/doutorado/5semestre/estudo.orientado/deeptomograph_data/models}
OOD=${OOD:-/gemini/tg/ntbs/doutorado/5semestre/estudo.orientado/deeptomograph_data/ood_models.npz}
BINDS=/gemini:/gemini,/bw1nfs1:/bw1nfs1,/env_modules:/env_modules,/tgdesenv/src/proj0/ntbs:/tgdesenv
LOGDIR=${LOGDIR:-$HREPO/experiments/inversion/logs/optim_curves}
mkdir -p "$LOGDIR"

INV_EXPERIMENT=${INV_EXPERIMENT:-encdec.highres.inversion.optim-curves}
LATENT_INIT=${LATENT_INIT:-trained_lowres}
LATENT_IDX=${LATENT_IDX:-10}
LOG_EPOCH=${LOG_EPOCH:-1}
LR=${LR:-0.1}
MAX_EPOCHS=${MAX_EPOCHS:-1000}
TARGETS=${TARGETS:-all}
NODE=${NODE:-}
SRUN_PIN=""
[ -n "$NODE" ] && SRUN_PIN="-w $NODE"

# sanity: allocation must be alive before launching
srun --jobid="$JOBID" --overlap $SRUN_PIN hostname > /dev/null

setsid nohup srun --jobid="$JOBID" --overlap $SRUN_PIN \
    singularity exec --nv -e --bind "$BINDS" "$SIF" bash -c \
"cd $CREPO && INV_LOG_EPOCH=$LOG_EPOCH ARCH=encdec RES=high DATASET=deep K=$K FM_TYPE=$FM \
SEED=$SEED REFIT_RUN_ID=$REFIT REFIT_EXPERIMENT=$REXP MODEL_PATH=$MP OOD_NPZ=$OOD \
TARGETS=$TARGETS INV_EXPERIMENT=$INV_EXPERIMENT \
LATENT_INIT=$LATENT_INIT MAX_EPOCHS=$MAX_EPOCHS LATENT_IDX=$LATENT_IDX LR=$LR CUDA_ID=$GPU \
bash scripts/run_inversion.sh" \
    > "$LOGDIR/$TAG.out" 2>&1 < /dev/null &
echo "[ LAUNCH ] $TAG  gpu=$GPU  job=$JOBID  exp=$INV_EXPERIMENT  init=$LATENT_INIT/$LATENT_IDX  log=$LOGDIR/$TAG.out"
