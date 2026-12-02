#!/bin/bash
cd /home/user/ClaudeCode/verification/fastrestore
export PATH=/tmp/claude-0/bin:$PATH PHOENIX_MODEL_DIR=/tmp/claude-0/-home-user-ClaudeCode/53ae7b21-e3b3-5c92-ac7e-facd0947dd55/scratchpad/face/models BENCH_UNIQUE_JID=1
B=/tmp/claude-0/-home-user-ClaudeCode/53ae7b21-e3b3-5c92-ac7e-facd0947dd55/scratchpad/bench
$PWD/../../verification/fastrestore/../../verification/fastrestore >/dev/null 2>&1
for m in popout_depth none; do
  /tmp/claude-0/-home-user-ClaudeCode/53ae7b21-e3b3-5c92-ac7e-facd0947dd55/scratchpad/face/venv311/bin/python -I bench_pipeline.py /tmp/claude-0/-home-user-ClaudeCode/53ae7b21-e3b3-5c92-ac7e-facd0947dd55/scratchpad/snap217a j217_$m clip=$B/kiss_mw_kissbdeg.mp4 threads=2 secs=3 fx3d=$m pg=0,1 refs=$B/kiss_mw_kissb_refB.jpg,$B/kiss_mw_kissb_refA.jpg > /tmp/claude-0/-home-user-ClaudeCode/53ae7b21-e3b3-5c92-ac7e-facd0947dd55/scratchpad/d3/j217_$m.log 2>&1
done
/tmp/claude-0/-home-user-ClaudeCode/53ae7b21-e3b3-5c92-ac7e-facd0947dd55/scratchpad/face/venv311/bin/python -I bench_pipeline.py /tmp/claude-0/-home-user-ClaudeCode/53ae7b21-e3b3-5c92-ac7e-facd0947dd55/scratchpad/snap217a j217_optim clip=$B/kiss_mw_kissbdeg.mp4 threads=2 secs=3 quality=Optimized fx3d=popout pg=0,1 refs=$B/kiss_mw_kissb_refB.jpg,$B/kiss_mw_kissb_refA.jpg > /tmp/claude-0/-home-user-ClaudeCode/53ae7b21-e3b3-5c92-ac7e-facd0947dd55/scratchpad/d3/j217_optim.log 2>&1
touch /tmp/claude-0/-home-user-ClaudeCode/53ae7b21-e3b3-5c92-ac7e-facd0947dd55/scratchpad/d3/jobs.done
