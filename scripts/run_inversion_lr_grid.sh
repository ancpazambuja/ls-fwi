#!/bin/bash
# =============================================================================
# run_inversion_lr_grid.sh — full inversion grid for the MR pilot (all 4 GPUs)
# =============================================================================
# Grid: LR x LATENT_INIT x MAX_EPOCHS x refit seed — SR-parity sweep
# (SR used 5 LRs x 4 inits x 4 epochs) plus the MR-only inits:
# trained_lowres (target's own suave3) and trained_lowres_train (suave3 of
# TRAIN example LATENT_IDX — the smooth-start ablation).
# Everything else stays at the clean pilot operating point:
#   LATENT_IDX=10 (default), ARCH=encdec RES=high DATASET=deep FM_TYPE=AE_MR_A.
#
# Runs on the HOST: NGPU workers (one per GPU) pop jobs from a flock-guarded
# queue file, so a GPU never idles behind a long job.
#
# Env overrides: LRS INITS EPS SEEDS NGPU
# =============================================================================
set -u
SIF=/gemini/tg/ntbs/doutorado/5semestre/estudo.orientado/docker/dt2_v4.sif
CREPO=/tgdesenv/doutorado/5semestre.2024.2/estudo.orientado/projetos/foundation_models/ls-fwi
HREPO=/tgdesenv/src/proj0/ntbs/doutorado/5semestre.2024.2/estudo.orientado/projetos/foundation_models/ls-fwi
MP=/gemini/tg/ntbs/doutorado/5semestre/estudo.orientado/deeptomograph_data/models
OOD=/gemini/tg/ntbs/doutorado/5semestre/estudo.orientado/deeptomograph_data/ood_models.npz
LOGD="$HREPO/experiments/inversion/logs/grid"

LRS="${LRS:-0.001 0.01 0.1 0.5 1.0}"
INITS="${INITS:-random randomn zeros trained trained_lowres trained_lowres_train}"
EPS="${EPS:-50 100 500 1000}"
SEEDS="${SEEDS:-7 79 571}"
NGPU="${NGPU:-4}"

declare -A RID=(
  [7]=3d0adbfb21004e2b999abbc2150847ec
  [79]=4b2cc79ee83641adad193b27c548fe23
  [571]=d57561cd81a7458c9681a6301cf1068b
)

mkdir -p "$LOGD"
JOBF="$LOGD/queue.txt"; LOCKF="$LOGD/queue.lock"
: > "$JOBF"
for seed in $SEEDS; do
  for lr in $LRS; do
    for init in $INITS; do
      for ep in $EPS; do
        echo "$seed $lr $init $ep" >> "$JOBF"
      done
    done
  done
done
TOTAL=$(wc -l < "$JOBF")
echo "[GRID] $TOTAL jobs queued: lr=($LRS) x init=($INITS) x epochs=($EPS) x seeds=($SEEDS)"

pop_job() {
  flock "$LOCKF" bash -c '
    mapfile -t lines < "$1"
    job="${lines[0]:-}"
    printf "%s\n" "${lines[@]:1}" > "$1"
    echo "$job"
  ' _ "$JOBF"
}

worker() {
  local gpu=$1 job seed lr init ep
  while :; do
    job="$(pop_job)"
    [ -z "$job" ] && break
    read -r seed lr init ep <<< "$job"
    echo "[GRID] gpu$gpu -> seed=$seed lr=$lr init=$init epochs=$ep"
    singularity exec --nv -e --bind /gemini:/gemini,/bw1nfs1:/bw1nfs1,/env_modules:/env_modules,/tgdesenv/src/proj0/ntbs:/tgdesenv "$SIF" \
      bash -c "cd $CREPO && ARCH=encdec RES=high DATASET=deep K=5 FM_TYPE=AE_MR_A SEED=$seed \
               REFIT_RUN_ID=${RID[$seed]} REFIT_EXPERIMENT=encdec.highres.refit.seed.$seed \
               MODEL_PATH=$MP LATENT_INIT=$init MAX_EPOCHS=$ep LATENT_IDX=10 \
               OOD_NPZ=$OOD \
               LR=$lr CUDA_ID=$gpu bash scripts/run_inversion.sh" \
      > "$LOGD/inv_s${seed}_${init}_lr${lr}_e${ep}.out" 2>&1
    echo "[GRID] gpu$gpu DONE seed=$seed lr=$lr init=$init epochs=$ep"
  done
  echo "[GRID] worker gpu$gpu exiting"
}

for g in $(seq 0 $(( NGPU - 1 ))); do
  worker "$g" &
done
wait
echo "[GRID] ALL DONE"
