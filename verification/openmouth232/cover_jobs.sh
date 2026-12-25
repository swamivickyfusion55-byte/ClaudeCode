#!/bin/bash
# cover_jobs.sh PACK TAG [clips]: the job (stand-in swap) on the covered clips and, once, on the free ones; then wave.py
P=$1; T=$2; shift 2; S=/tmp/claude-0/s/646435861116/scratchpad; D=/home/user/ClaudeCode/verification; export FAST_SWAP=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PHOENIX_FAST_SWAP=0
[ $# -eq 0 ] && set -- arm armS armD hair hairS head headS
J=""; for c in "$@"; do J="$J $c"; [ -f /tmp/claude-0/bench_work/free_$c/trace.npz ] || J="$J free_$c"; done
echo $J | tr ' ' '\n' | xargs -P 2 -I{} bash -c 'c={}; case $c in free_*) l=$c;; *) l='$T'_$c;; esac; '$D'/steadyside231/run_one.sh '$P' $l '$S'/cv/$c.mp4 one=1 "face_mode=1 face" "enh=None" > '$S'/cv/$l.out 2>&1'
for c in "$@"; do $S/venv/bin/python -I $D/openmouth232/wave.py /tmp/claude-0/bench_work/${T}_$c /tmp/claude-0/bench_work/free_$c $S/cv/${c}_gt.npz $c 2>&1 | tail -1; done
