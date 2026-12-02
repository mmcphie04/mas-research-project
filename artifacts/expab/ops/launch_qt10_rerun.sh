#!/bin/bash
# A1_qt10 rerun of the lost chunks c004-c006 (approved 2026-12-02); derived from launch_combined.sh.
#
#   GPU request every INTERVAL seconds until DEADLINE (epoch seconds), refused requests cost nothing.
#   setup -> LOCKED vLLM setup -> vLLM engine check; if either fails, the full output is kept in
#   artifacts/expab/ops/, the runtime is stopped at once and the script exits 3 (nothing staged).
#   Staging (the Qwen-thinking bank + the arm's complete chunks c000-c003, so only c004-c006 run),
#   idempotent launch call (retried), memory-capped supervisor with fetch-first backups:
#   --stop-balance HARD (cap line), --fetch-margin 2 (compute stop 2 units above it), --batch-mb 200.
#
# env: SES GPU DEADLINE INTERVAL PLAN HARD PARTS
set -u
cd /home/mmcph/projects/mas_research_project
D=/tmp/claude-1000/-home-mmcph-projects-mas-research-project/45186bcc-554a-4fe5-b6d9-3ac8e11487c6/scratchpad/session
OPS=artifacts/expab/ops
F="new version\|colab update\|silence this"
stop_rt() { timeout 300 colab --auth=adc stop -s $SES 2>&1 | grep -v "$F" | tail -1; timeout 120 colab --auth=adc usage 2>&1 | grep -E "balance|assign"; }
fail() { echo "$(date +%H:%M:%S) FAILED: $1 -- stopping the runtime"; stop_rt; exit 1; }
balance() { timeout 120 colab --auth=adc usage 2>&1 | grep -oE "balance: [0-9.]+" | grep -oE "[0-9.]+$"; }

COMMIT=$(git rev-parse HEAD); rm -f $D/repo.bundle; mkdir -p $D; git bundle create $D/repo.bundle review-9e45160-fixes 2>/dev/null
echo "{\"COMMIT\":\"$COMMIT\"}" > $D/curves_env.json

ok=""; i=0
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  i=$((i+1)); out=$(timeout 600 colab --auth=adc new -s $SES --gpu $GPU 2>&1 | grep -v "$F" | tail -1)
  echo "$(date +%H:%M) request $i ($GPU): $out" | cut -c1-120
  if echo "$out" | grep -q READY; then ok=1; break; fi
  sleep $INTERVAL
done
[ -z "$ok" ] && { echo "NO $GPU BY DEADLINE"; timeout 120 colab --auth=adc usage 2>&1 | grep -E "assign"; exit 2; }

for p in "$D/repo.bundle /content/repo.bundle" "$D/curves_env.json /content/curves_env.json" "$HOME/.cache/huggingface/token /content/hf_token.tmp"; do
  set -- $p; timeout 600 colab --auth=adc upload -s $SES $1 $2 2>&1 | grep -v "$F" | grep -q "to '" || fail "upload $2"; done
timeout 900 colab --auth=adc exec -s $SES -f artifacts/next_phase/ops/setup.py --timeout 840 2>&1 | grep -v "$F" | grep -E "code at" | cut -c1-60 | grep "${COMMIT:0:7}" || fail "setup"

SL=$OPS/setup_vllm_$SES.log
timeout 1900 colab --auth=adc exec -s $SES -f $OPS/setup_vllm.py --timeout 1800 2>&1 | grep -v "$F" > $SL
if tail -1 $SL | grep -q '"cuda_available": true'; then echo "$(date +%H:%M:%S) locked vLLM setup: $(tail -1 $SL | cut -c1-140)"
else echo "$(date +%H:%M:%S) locked vLLM setup FAILED (full output: $SL)"; stop_rt; exit 3; fi
CL=$OPS/vllm_check_$SES.log
timeout 1500 colab --auth=adc exec -s $SES -f $OPS/check_vllm.py --timeout 1400 2>&1 | grep -v "$F" > $CL
if grep -q "VLLM_CHECK_PASS" $CL; then echo "$(date +%H:%M:%S) vLLM engine check passed"
else echo "$(date +%H:%M:%S) vLLM engine check FAILED (full output: $CL)"; stop_rt; exit 3; fi
python3 - <<EOF
import json
json.dump({"NAME":"expab","CMD":["scripts/gen_session.py","--plan","$PLAN","--out-root","/content/expab","--job","expab"],
 "ENV":{"PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True"},"PIDFILE":"/content/expab/expab.pid","LOGFILE":"/content/expab.log"},
 open("$D/session_env.json","w"), indent=1)
EOF
timeout 600 colab --auth=adc upload -s $SES $D/session_env.json /content/session_env.json 2>&1 | grep -v "$F" | grep -q "to '" || fail "upload session_env"

L=$D/stage-$SES.log
echo "$(date +%H:%M:%S) staging" | tee -a $L
timeout 1500 uv run python scripts/stage_chunks.py --session $SES --parts $PARTS >> $L 2>&1
tail -1 $L | grep -q '"chunks"' || { tail -5 $L | cut -c1-300; fail "staging"; }
tail -1 $L

for t in 1 2 3; do
  out=$(timeout 300 colab --auth=adc exec -s $SES -f artifacts/next_phase/ops/launch_cmd.py --timeout 240 2>&1 | grep -v "$F" | tail -1)
  echo "$(date +%H:%M:%S) launch call $t: $out" | cut -c1-140
  echo "$out" | grep -q "launched expab pid" && break; sleep 15
done
echo "$out" | grep -q "launched expab pid" || fail "launch"
echo "=== $SES ($PLAN) started $(date -Is) ===" >> runs/expab/supervisor-expab.out
setsid nohup systemd-run --user --scope -p MemoryMax=6G uv run python scripts/g4_supervisor.py --kind gen --session $SES --job expab \
  --dest runs/expab --remote-root /content/expab --code-dir /content/mas-research-project --stop-balance $HARD --wind-down 0.5 \
  --fetch-margin 2 --batch-mb 200 --poll 150 --offdevice-set expab >> runs/expab/supervisor-expab.out 2>&1 < /dev/null & disown
sleep 10
echo "$(date +%H:%M:%S) LAUNCHED $PLAN; hard stop $HARD, compute stop $(python3 -c "print(round($HARD + 2, 2))"); supervisor pids: $(pgrep -f "scripts/g4_supervisor.py --kind gen --session $SES" | tr '\n' ' ')"
exit 0
