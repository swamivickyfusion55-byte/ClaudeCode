#!/bin/bash
# panel.sh PACK LABEL_PREFIX: run the regression panel on one pack.
#
# The panel exists because every regression shipped in this series failed the same way: the clip used to judge a change
# did not contain the mechanism the change touched. Each clip here covers one mechanism that has actually broken.
S=/tmp/claude-0/s/646435861116/scratchpad
PACK=$1; PFX=$2
export PATH=/tmp/claude-0/bin:$PATH PHOENIX_MODEL_DIR=$S/models BENCH_UNIQUE_JID=1 PYTHONDONTWRITEBYTECODE=1 \
       PHOENIX_FAST_SWAP=0 OMP_NUM_THREADS=2 BENCH_STATS=MOUTH_STATS,GENDER_STATS,STEADY_STATS \
       BENCH_PLUGIN=/home/user/ClaudeCode/verification/steadyside231/trace.py
run() {  # run CLIP_PATH NAME EXTRA...
  local clip=$1 name=$2; shift 2
  rm -rf /tmp/claude-0/bench_work/${PFX}_$name
  cd /home/user/ClaudeCode/verification/fastrestore
  $S/venv/bin/python -I bench_pipeline.py "$PACK" "${PFX}_$name" clip="$clip" threads=2 enh=GPEN "$@" \
      > "$S/cv/${PFX}_$name.out" 2>&1
  echo "${PFX}_$name" >> "$S/cv/done_${PFX}"
}
export -f run; export PACK PFX S
rm -f "$S/cv/done_${PFX}"
printf '%s\n' \
  "$S/cv/turn.mp4 turn one=1 face_mode=1_face" \
  "$S/mv/mouth.mp4 mouth one=1 face_mode=1_face" \
  "$S/cv/bar.mp4 bar one=1 face_mode=1_face" \
  "$S/cv/barsoft.mp4 soft one=1 face_mode=1_face" \
  "$S/cv/armP.mp4 cover one=1 face_mode=1_face" \
  "$S/mv/kiss.mp4 kiss" \
  "$S/mv/smooch.mp4 smooch" \
  "$S/mv/away.mp4 away" \
  | xargs -P 2 -L 1 bash -c 'c=$1; n=$2; shift 2; a=(); for t in "$@"; do a+=("${t//_/ }"); done; run "$c" "$n" "${a[@]}"' _
