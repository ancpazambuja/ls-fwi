#!/bin/bash
# =============================================================================
# fleet_monitor.sh — final-eval fleet completion watcher (v2)
# =============================================================================
# NOTE: MLflow runs created by this app show status FINISHED from creation
# (init()'s with-block + skorch's MlflowLogger terminate the run early;
# client-side logging continues to the finished run and the end_time is
# refreshed at each fit end). RUNNING status is therefore useless here —
# liveness comes from real process counts over ssh.
#
# Exits when: all queue files empty + no workers/apps/refit processes on any
# node + all 7 refits [ DONE ] + phase B fired.
# Exits early on: workers gone with jobs pending (STALL), workers alive but
# no apps for 30 min with unchanged queue (APP_STALL), or refits done but
# phase B never fired in 45 min (PHASEB_STALLED).
# =============================================================================
set -u
BASE=/tgdesenv/src/proj0/ntbs/doutorado/5semestre.2024.2/estudo.orientado/projetos/foundation_models/ls-fwi/experiments
cd "$BASE/inversion/logs/final_eval" || exit 1
NODES="gr14b01n05 gr14b01n10 gr14b01n11 gr14b02n09 gr14b05n05 gr14b05n06 gr14b05n07 gr14b05n08 gr14b05n09 gr14b05n10"
PREVQ=-1; APPSTALL=0; PBWAIT=0
while :; do
  sleep 900
  QA=$(cat shards/*.txt 2>/dev/null | grep -c .)
  QB=$(cat shards_b/*.txt 2>/dev/null | grep -c .)
  D=$(grep -l "\[ DONE \]" "$BASE"/training/final_eval_refits/refit_s*.out 2>/dev/null | wc -l)
  PB=$(grep -c "phase B launched" phaseb_trigger.out 2>/dev/null); PB=${PB:-0}
  L=$(for n in $NODES; do ssh -o BatchMode=yes -o ConnectTimeout=10 "$n" \
        'echo "$(pgrep -fc "final_eval_worker[.]sh") $(pgrep -fc "apps/inversion[.]py") $(pgrep -fc "apps/refit[.]py")"' 2>/dev/null; done \
      | awk '{w+=$1;i+=$2;r+=$3} END{print w+0, i+0, r+0}')
  W=${L%% *}; REST=${L#* }; I=${REST%% *}; RF=${REST##* }
  MF=$(python3 -c 'import json,urllib.request,collections
URI="http://gr14sm02.ep.petrobras.com.br:31947/api/2.0/mlflow"
req=urllib.request.Request(URI+"/experiments/search",data=json.dumps({"max_results":1000,"view_type":"ACTIVE_ONLY"}).encode(),headers={"Content-Type":"application/json"})
exps=json.loads(urllib.request.urlopen(req,timeout=60).read().decode())["experiments"]
eid=[e["experiment_id"] for e in exps if e["name"]=="encdec.highres.inversion.final.eval"][0]
req=urllib.request.Request(URI+"/runs/search",data=json.dumps({"experiment_ids":[eid],"run_view_type":1,"max_results":1000}).encode(),headers={"Content-Type":"application/json"})
rs=json.loads(urllib.request.urlopen(req,timeout=60).read().decode())["runs"]
c=collections.Counter(r["info"]["status"] for r in rs)
print(c.get("FINISHED",0))')
  echo "$(date '+%F %T') qA=$QA qB=$QB workers=$W inv=$I refits=$RF refits_done=$D/7 phaseB=$PB mlflow_finished=$MF"
  if [ "$QA" -eq 0 ] && [ "$QB" -eq 0 ] && [ "$W" -eq 0 ] && [ "$I" -eq 0 ] && [ "$RF" -eq 0 ] && [ "$D" -eq 7 ] && [ "$PB" -ge 1 ]; then
    echo FLEET_COMPLETE; break
  fi
  TOT=$((QA + QB))
  if [ "$TOT" -gt 0 ] && [ "$W" -eq 0 ] && [ "$I" -eq 0 ]; then
    echo "STALL_DETECTED jobs=$TOT pending but no workers/apps alive"; break
  fi
  if [ "$W" -gt 0 ] && [ "$I" -eq 0 ] && [ "$RF" -eq 0 ] && [ "$TOT" -eq "$PREVQ" ]; then
    APPSTALL=$((APPSTALL + 1))
    if [ "$APPSTALL" -ge 2 ]; then echo "APP_STALL workers alive, no apps 30min, queue unchanged"; break; fi
  else
    APPSTALL=0
  fi
  if [ "$D" -eq 7 ] && [ "$PB" -eq 0 ]; then
    PBWAIT=$((PBWAIT + 1))
    if [ "$PBWAIT" -ge 3 ]; then echo "PHASEB_STALLED refits done 45min+, trigger never fired"; break; fi
  else
    PBWAIT=0
  fi
  PREVQ=$TOT
done
date '+%F %T'
