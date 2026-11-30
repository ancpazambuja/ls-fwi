#!/bin/bash
# =============================================================================
# final_eval_worker.sh — one GPU worker of the final-eval inversion fleet
# =============================================================================
# usage: final_eval_worker.sh SHARD_FILE CUDA_ID TAG
#   SHARD_FILE: text file, one job per line:
#     FM_TYPE SEED K LR INIT REFIT_RUN_ID REFIT_EXPERIMENT
#   The worker flock-pops one job at a time and runs the final-eval protocol
#   (TARGETS=all, e1000, OOD, experiment encdec.highres.inversion.final.eval).
# =============================================================================
set -u
SHARD="$1"; CUDA_ID="$2"; TAG="$3"
HREPO=/tgdesenv/src/proj0/ntbs/doutorado/5semestre.2024.2/estudo.orientado/projetos/foundation_models/ls-fwi
CREPO=/tgdesenv/doutorado/5semestre.2024.2/estudo.orientado/projetos/foundation_models/ls-fwi
SIF=/gemini/tg/ntbs/doutorado/5semestre/estudo.orientado/docker/dt2_v4.sif
MP=/gemini/tg/ntbs/doutorado/5semestre/estudo.orientado/deeptomograph_data/models
OOD=/gemini/tg/ntbs/doutorado/5semestre/estudo.orientado/deeptomograph_data/ood_models.npz
LOGD="$HREPO/experiments/inversion/logs/final_eval"
mkdir -p "$LOGD"

while :; do
  JOB=$(flock "$SHARD.lock" bash -c 'mapfile -t l < "$1"; j="${l[0]:-}"; printf "%s\n" "${l[@]:1}" > "$1"; echo "$j"' _ "$SHARD")
  [ -z "$JOB" ] && break
  read -r FM SEED K LR INIT RID REXP <<< "$JOB"
  echo "[WORKER $TAG] $(date '+%F %T') START FM=$FM SEED=$SEED K=$K lr=$LR init=$INIT"
  singularity exec --nv -e --bind /gemini:/gemini,/bw1nfs1:/bw1nfs1,/env_modules:/env_modules,/tgdesenv/src/proj0/ntbs:/tgdesenv "$SIF" \
    bash -c "cd $CREPO && ARCH=encdec RES=high DATASET=deep K=$K FM_TYPE=$FM SEED=$SEED \
             REFIT_RUN_ID=$RID REFIT_EXPERIMENT=$REXP MODEL_PATH=$MP OOD_NPZ=$OOD \
             TARGETS=all INV_EXPERIMENT=encdec.highres.inversion.final.eval \
             LATENT_INIT=$INIT MAX_EPOCHS=1000 LATENT_IDX=10 \
             LR=$LR CUDA_ID=$CUDA_ID bash scripts/run_inversion.sh" \
    > "$LOGD/${TAG}_${FM}_s${SEED}_${INIT}_lr${LR}.out" 2>&1
  echo "[WORKER $TAG] $(date '+%F %T') DONE  FM=$FM SEED=$SEED lr=$LR init=$INIT"
done
echo "[WORKER $TAG] shard empty — exiting $(date '+%F %T')"
