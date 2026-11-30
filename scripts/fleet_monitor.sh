#!/bin/bash
# =============================================================================
# fleet_monitor.sh — final-eval fleet completion watcher (run from any host
# with the shared /tgdesenv mount + MLflow access)
# =============================================================================
# Exits when: all queue files empty + 0 RUNNING runs in
# encdec.highres.inversion.final.eval + all 7 refits [ DONE ] + phase B fired.
# Exits early with STALL_DETECTED if queues are non-empty but nothing is
# running for 4 consecutive polls (>1 h), or PHASEB_STALLED if the refits
# finished but the trigger never launched phase B.
# =============================================================================
set -u
BASE=/tgdesenv/src/proj0/ntbs/doutorado/5semestre.2024.2/estudo.orientado/projetos/foundation_models/ls-fwi/experiments
cd "$BASE/inversion/logs/final_eval" || exit 1
PREV=-1; SAME=0; PBSEEN=0
while :; do
  sleep 900
  QA=$(cat shards/*.txt 2>/dev/null | wc -l)
  QB=$(cat shards_b/*.txt 2>/dev/null | wc -l)
  D=$(grep -l "\[ DONE \]" "$BASE"/training/final_eval_refits/refit_s*.out 2>/dev/null | wc -l)
  PB=$(grep -c "phase B launched" phaseb_trigger.out 2>/dev/null); PB=${PB:-0}
  MF=$(python3 -c 'import json,urllib.request,collections
URI="http://gr14sm02.ep.petrobras.com.br:31947/api/2.0/mlflow"
req=urllib.request.Request(URI+"/experiments/search",data=json.dumps({"max_results":1000,"view_type":"ACTIVE_ONLY"}).encode(),headers={"Content-Type":"application/json"})
exps=json.loads(urllib.request.urlopen(req,timeout=60).read().decode())["experiments"]
eid=[e["experiment_id"] for e in exps if e["name"]=="encdec.highres.inversion.final.eval"][0]
req=urllib.request.Request(URI+"/runs/search",data=json.dumps({"experiment_ids":[eid],"run_view_type":1,"max_results":1000}).encode(),headers={"Content-Type":"application/json"})
rs=json.loads(urllib.request.urlopen(req,timeout=60).read().decode())["runs"]
c=collections.Counter(r["info"]["status"] for r in rs)
print(c.get("RUNNING",0),c.get("FINISHED",0))')
  R=${MF%% *}; F=${MF##* }
  echo "$(date '+%F %T') qA=$QA qB=$QB running=$R finished=$F refits_done=$D/7 phaseB=$PB"
  if [ "$QA" -eq 0 ] && [ "$QB" -eq 0 ] && [ "$R" -eq 0 ] && [ "$D" -eq 7 ] && [ "$PB" -ge 1 ]; then
    echo FLEET_COMPLETE; break
  fi
  TOT=$((QA + QB))
  if [ "$R" -eq 0 ] && [ "$TOT" -gt 0 ] && [ "$TOT" -eq "$PREV" ]; then
    SAME=$((SAME + 1))
  else
    SAME=0
  fi
  if [ "$SAME" -ge 4 ]; then echo "STALL_DETECTED qA=$QA qB=$QB"; break; fi
  if [ "$D" -eq 7 ] && [ "$PB" -eq 0 ] && [ "$QA" -eq 0 ] && [ "$R" -eq 0 ]; then
    PBSEEN=$((PBSEEN + 1))
    if [ "$PBSEEN" -ge 2 ]; then echo "PHASEB_STALLED refits done but phase B never fired"; break; fi
  fi
  PREV=$TOT
done
date '+%F %T'
