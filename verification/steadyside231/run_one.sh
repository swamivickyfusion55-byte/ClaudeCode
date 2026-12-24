#!/bin/bash
# run_one.sh PACK LABEL CLIP.mp4 [k=v ...]: the whole job (two people, Ultra) with the paint trace, then the cover measure. Env: OVR, DROP_CONTACT...
PACK=$1; L=$2; CLIP=$3; shift 3; S=/tmp/claude-0/s/646435861116/scratchpad; D=/home/user/ClaudeCode/verification
export PATH=/tmp/claude-0/bin:$PATH PHOENIX_MODEL_DIR=$S/models BENCH_UNIQUE_JID=1 BENCH_PLUGIN=$D/steadyside231/trace.py
rm -rf /tmp/claude-0/bench_work/$L; cd $D/fastrestore
$S/venv/bin/python -I bench_pipeline.py $PACK $L clip=$CLIP threads=2 "$@" > $S/mv/$L.log 2>&1
$S/venv/bin/python -I $D/steadyside231/cover.py /tmp/claude-0/bench_work/$L ${CLIP%.mp4}_gt.npz $L
