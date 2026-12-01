#!/bin/bash
# usage: launch_chain.sh SESSION PLAN STOP_BALANCE "PARTS..." LABEL
set -u
cd /home/mmcph/projects/mas_research_project
SES=$1; PLAN=$2; STOPB=$3; PARTS=$4; LABEL=$5
D=/tmp/claude-1000/-home-mmcph-projects-mas-research-project/45186bcc-554a-4fe5-b6d9-3ac8e11487c6/scratchpad/session
F="new version\|colab update\|silence this"
fail() { echo "$(date +%H:%M:%S) FAILED: $1 -- stopping the runtime"; timeout 300 colab --auth=adc stop -s $SES 2>&1 | grep -v "$F" | tail -1; timeout 120 colab --auth=adc usage 2>&1 | grep -E "assign"; exit 1; }
COMMIT=$(git rev-parse HEAD); rm -f $D/repo.bundle; git bundle create $D/repo.bundle review-9e45160-fixes 2>/dev/null
python3 - <<EOF
import json
json.dump({"COMMIT":"$COMMIT"}, open("$D/curves_env.json","w"))
json.dump({"NAME":"expab","CMD":["scripts/gen_session.py","--plan","$PLAN","--out-root","/content/expab","--job","expab"],
 "ENV":{"PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True"},"PIDFILE":"/content/expab/expab.pid","LOGFILE":"/content/expab.log"}, open("$D/session_env.json","w"), indent=1)
EOF
ok=""; if [ -n "${SKIP_NEW:-}" ]; then echo "$(date +%H:%M) using existing session $SES"; ok=1; else
# Service Unavailable: back off 5, 10, 15, then 20 minutes between requests, for up to ~3 hours
ok=""; waited=0; i=0; while [ $waited -lt 10800 ]; do i=$((i+1)); out=$(timeout 600 colab --auth=adc new -s $SES --gpu ${GPU:-A100} 2>&1 | grep -v "$F" | tail -1); echo "$(date +%H:%M) request $i: $out" | cut -c1-110; if echo "$out" | grep -q READY; then ok=1; break; fi; w=$(( i < 4 ? 300 * i : 1200 )); sleep $w; waited=$((waited + w)); done
fi
[ -z "$ok" ] && { echo "NO A100"; timeout 120 colab --auth=adc usage 2>&1 | grep -E "assign"; exit 2; }
for p in "$D/repo.bundle /content/repo.bundle" "$D/curves_env.json /content/curves_env.json" "$D/session_env.json /content/session_env.json" "$HOME/.cache/huggingface/token /content/hf_token.tmp"; do set -- $p; timeout 600 colab --auth=adc upload -s $SES $1 $2 2>&1 | grep -v "$F" | grep -q "to '" || fail "upload $2"; done
timeout 900 colab --auth=adc exec -s $SES -f artifacts/next_phase/ops/setup.py --timeout 840 2>&1 | grep -v "$F" | grep -E "code at" | cut -c1-60 | grep "${COMMIT:0:7}" || fail "setup"
if [ -z "${SKIP_VLLM:-}" ]; then SL=/home/mmcph/projects/mas_research_project/artifacts/expab/ops/setup_vllm_$SES.log; timeout 1900 colab --auth=adc exec -s $SES -f artifacts/expab/ops/setup_vllm.py --timeout 1800 2>&1 | grep -v "$F" > $SL; tail -1 $SL | grep '"cuda_available": true' | cut -c1-160 || fail "setup_vllm (full output kept in $SL)"; else echo "vLLM setup skipped (HF-only session)"; fi
# vLLM engine check BEFORE staging or launching (v3, 2026-12-01): on failure keep the full output and stop
if [ -n "${CHECK_VLLM:-}" ]; then
  CL=/home/mmcph/projects/mas_research_project/artifacts/expab/ops/vllm_check_$SES.log
  timeout 1500 colab --auth=adc exec -s $SES -f artifacts/expab/ops/check_vllm.py --timeout 1400 2>&1 | grep -v "$F" > $CL
  if grep -q "VLLM_CHECK_PASS" $CL; then echo "$(date +%H:%M:%S) vLLM engine check passed: $(grep GENERATED $CL | cut -c1-80)"; else fail "vLLM engine check (full output kept in $CL)"; fi
fi
if [ -n "$PARTS" ]; then
  L=$D/stage-$SES.log; staged=""
  for t in 1; do
    echo "$(date +%H:%M:%S) staging attempt $t" | tee -a $L
    timeout 1500 uv run python scripts/stage_chunks.py --session $SES --parts $PARTS >> $L 2>&1; rc=$?
    tail -1 $L | grep -q '"chunks"' && { staged=1; tail -1 $L; break; }
    echo "staging attempt $t failed (rc $rc); last lines:"; tail -5 $L | cut -c1-300
  done
  [ -n "$staged" ] || fail "staging"
fi
# the launch call is retried on a lost connection; launch_cmd.py is idempotent (never starts a second job)
for t in 1 2 3; do out=$(timeout 300 colab --auth=adc exec -s $SES -f artifacts/next_phase/ops/launch_cmd.py --timeout 240 2>&1 | grep -v "$F" | tail -1); echo "$(date +%H:%M:%S) launch call $t: $out" | cut -c1-140; echo "$out" | grep -q "launched expab pid" && break; sleep 15; done
echo "$out" | grep -q "launched expab pid" || fail "launch"
echo "=== $LABEL started $(date -Is) ===" >> runs/expab/supervisor-expab.out
setsid nohup systemd-run --user --scope -p MemoryMax=6G uv run python scripts/g4_supervisor.py --kind gen --session $SES --job expab --dest runs/expab --remote-root /content/expab --code-dir /content/mas-research-project --stop-balance $STOPB --wind-down 0.5 --poll 150 --offdevice-set expab >> runs/expab/supervisor-expab.out 2>&1 < /dev/null & disown
sleep 10; echo "$(date +%H:%M:%S) LAUNCHED $LABEL; supervisor pids: $(pgrep -f 'scripts/g4_supervisor.py --kind gen --session '$SES | tr '\n' ' ')"
