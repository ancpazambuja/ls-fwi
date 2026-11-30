#!/bin/bash
# =============================================================================
# final_eval_phaseb_trigger.sh — wave-2 auto-launcher (runs detached on a node)
# =============================================================================
# Waits for the 7 new MR 5x5 refits (gr14b01n05/n10, [ DONE ] in their wrapper
# files), resolves their MLflow run ids from the refit logs, builds the 126
# remaining MR inversion jobs (7 seeds x 6 inits x 3 lrs) and launches one
# worker per GPU across all 10 fleet nodes.
# =============================================================================
set -u
HREPO=/tgdesenv/src/proj0/ntbs/doutorado/5semestre.2024.2/estudo.orientado/projetos/foundation_models/ls-fwi
REFIT_DIR="$HREPO/experiments/training/final_eval_refits"
SEEDS_NEW="181 307 433 701 853 997 1129"
NODES="gr14b01n05 gr14b01n10 gr14b01n11 gr14b02n09 gr14b05n05 gr14b05n06 gr14b05n07 gr14b05n08 gr14b05n09 gr14b05n10"
SHARD_DIR="$HREPO/experiments/inversion/logs/final_eval/shards_b"

# 1) wait for all 7 refits
while :; do
  N=0
  for s in $SEEDS_NEW; do
    grep -q "\[ DONE \]" "$REFIT_DIR/refit_s$s.out" 2>/dev/null && N=$((N+1))
  done
  echo "[TRIGGER] $(date '+%F %T') refits done: $N/7"
  [ "$N" = "7" ] && break
  sleep 600
done

# 2) resolve the new refit run ids from the refit logs
declare -A RID
for s in $SEEDS_NEW; do
  L="$HREPO/experiments/training/encdec/highres/5x5/deeper/random_seeds/seed_$s/ENCDEC_REFIT_high_5x5_deeper_seed$s.out"
  RID[$s]=$(grep -o "NEW JOB! run id: [0-9a-f]*" "$L" 2>/dev/null | head -1 | awk '{print $NF}')
  echo "[TRIGGER] refit seed $s -> run id ${RID[$s]:-MISSING}"
done

# 3) build phase-B shard files (126 jobs, round-robin over 40 GPUs)
mkdir -p "$SHARD_DIR"; rm -f "$SHARD_DIR"/node_*.txt
i=0
for s in $SEEDS_NEW; do
  for init in random randomn zeros trained trained_lowres trained_lowres_train; do
    for lr in 0.05 0.1 0.5; do
      n=$(( i % 10 )); g=$(( (i / 10) % 4 ))
      ni=0; for nn in $NODES; do [ "$ni" = "$n" ] && NODE=$nn; ni=$((ni+1)); done
      echo "AE_MR_A $s 5 $lr $init ${RID[$s]} encdec.highres.refit.seed.$s" \
        >> "$SHARD_DIR/node_${NODE}_gpu$g.txt"
      i=$((i+1))
    done
  done
done
echo "[TRIGGER] $(date '+%F %T') phase-B shards written: $(cat $SHARD_DIR/*.txt | wc -l) jobs"

# 4) launch one worker per GPU on every node
ni=0
for n in $NODES; do
  ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new "$n" \
    "HREPO=$HREPO; for g in 0 1 2 3; do setsid nohup bash \$HREPO/scripts/final_eval_worker.sh \
       $SHARD_DIR/node_${n}_gpu\$g.txt \$g pb_${n}_\$g \
       > $HREPO/experiments/inversion/logs/final_eval/worker_pb_${n}_\$g.out 2>&1 < /dev/null & done" \
    || echo "[TRIGGER] FAILED to launch workers on $n"
  ni=$((ni+1))
done
echo "[TRIGGER] phase B launched at $(date '+%F %T')"
