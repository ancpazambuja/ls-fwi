#!/usr/bin/env bash
# Fleet extension of the init-sensitivity study: re-run the recommended recipe
# (trained_lowres_train @ lr=0.1, e1000, TARGETS=all) with the shared smooth init
# encoded from TRAIN example 500, for every (engine, seed) of the final-eval fleet.
# Baselines: the fleet's trained_lowres_train @ example-10 runs (same seed => same
# test split => positional pairing of the 99 per-example values is exact).
#
# Usage (on the allocated node):
#   bash scripts/launch_init_sensitivity_batch.sh <slurm_jobid> [plan.tsv]
# Multi-node allocations: pass the node list via NODES (comma-separated); each
# run is pinned with `srun -w <node>` and CUDA_ID cycling 0..3 per node, giving
# 4*len(NODES) concurrent slots (13 runs on 4 nodes = one wave).
# Plan TSV columns: tag K FM_TYPE SEED REFIT_RUN_ID REFIT_EXPERIMENT
# Launch rules (see launch_optim_curves.sh for the full list): srun --overlap
# into the live allocation; LOG_EPOCH=0 (fleet throttle, ADR 0004 — only final
# per-example values are needed here); --nv mandatory; srun's stdin is
# redirected (< /dev/null) or it eats the plan file; never pgrep/kill by
# script path under singularity (pt_main_thread rename).
#
# NOTE: example 500 lies in the TEST split of seeds 433 and 997 — for those runs
# exactly one of the 99 targets self-inits (its own suave3); exclude that target
# in the analysis or note it when comparing.
set -u

JOBID=${1:?usage: launch_init_sensitivity_batch.sh <slurm_jobid> [plan.tsv]}
HREPO="$(cd "$(dirname "$0")/.." && pwd)"
PLAN=${2:-$HREPO/scripts/init_sensitivity_plan.tsv}
LOGDIR=${LOGDIR:-$HREPO/experiments/inversion/logs/init_sensitivity}
mkdir -p "$LOGDIR"
CREPO=${CREPO:-/tgdesenv/doutorado/5semestre.2024.2/estudo.orientado/projetos/foundation_models/ls-fwi}
# stable beegfs dir "5semestre" (the 5semestre.2024.2 alias flaps post-reboot)
SIF=${SIF:-/gemini/tg/ntbs/doutorado/5semestre/estudo.orientado/docker/dt2_v4.sif}
MP=${MP:-/gemini/tg/ntbs/doutorado/5semestre/estudo.orientado/deeptomograph_data/models}
OOD=${OOD:-/gemini/tg/ntbs/doutorado/5semestre/estudo.orientado/deeptomograph_data/ood_models.npz}
BINDS=/gemini:/gemini,/bw1nfs1:/bw1nfs1,/env_modules:/env_modules,/tgdesenv/src/proj0/ntbs:/tgdesenv
BATCH=${BATCH:-4}
# Multi-node: NODES="gr14b0XnYY,..." -> 4 concurrent slots per node, each run
# pinned with srun -w <node>; single-node keeps the strict-batch behavior.
NODES=${NODES:-}
if [ -n "$NODES" ]; then
    IFS=',' read -r -a NODE_LIST <<< "$NODES"
    SLOTS=$(( ${#NODE_LIST[@]} * 4 ))
    echo "[ PLAN ] multi-node: ${#NODE_LIST[@]} nodes x 4 GPUs = $SLOTS slots"
else
    SLOTS=$BATCH
fi

[ -s "$PLAN" ] || { echo "plan missing/empty: $PLAN"; exit 1; }

n=0
while IFS=$'\t' read -r tag K FM SEED REFIT REXP; do
    case "${tag:-}" in ""|\#*) continue ;; esac
    if [ -n "$NODES" ]; then
        slot=$(( n % SLOTS ))
        node=${NODE_LIST[$(( slot / 4 ))]}
        gpu=$(( slot % 4 ))
        SRUN_PIN="-w $node"
    else
        gpu=$(( n % BATCH ))
        SRUN_PIN=""
    fi
    srun --jobid="$JOBID" --overlap $SRUN_PIN \
        singularity exec --nv -e --bind "$BINDS" "$SIF" bash -c \
"cd $CREPO && INV_LOG_EPOCH=0 ARCH=encdec RES=high DATASET=deep K=$K FM_TYPE=$FM \
SEED=$SEED REFIT_RUN_ID=$REFIT REFIT_EXPERIMENT=$REXP MODEL_PATH=$MP OOD_NPZ=$OOD \
TARGETS=all INV_EXPERIMENT=encdec.highres.inversion.init-sensitivity \
LATENT_INIT=trained_lowres_train MAX_EPOCHS=1000 LATENT_IDX=500 LR=0.1 CUDA_ID=$gpu \
bash scripts/run_inversion.sh" \
        > "$LOGDIR/$tag.out" 2>&1 < /dev/null &
    echo "[ LAUNCH ] $tag node=${node:-auto} gpu=$gpu job=$JOBID"
    n=$(( n + 1 ))
    if [ -z "$NODES" ] && [ $(( n % BATCH )) -eq 0 ]; then
        echo "[ BATCH ] $n launched; waiting for the batch to finish..."
        wait
        echo "[ BATCH ] done ($n total launched)"
    fi
done < "$PLAN"
wait
echo "[ DONE ] all $n runs finished"
