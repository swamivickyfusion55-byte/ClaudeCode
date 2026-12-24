#!/bin/bash
# probe_all.sh PACK TAG [k=v...]: the empty mouths and the bars, four at a time
P=$1; T=$2; shift 2; S=/tmp/claude-0/s/646435861116/scratchpad; D=$(cd $(dirname $0); pwd)
printf '%s\n' bright dark side prof bar_choc bar_cream bar_straw bar_sidec bar_sidep | OMP_NUM_THREADS=1 xargs -P 4 -I{} sh -c "$S/venv/bin/python -I $D/mouth_probe.py $P $S/om/{}.mp4 sheet=$S/om/${T}_{}.jpg $* > $S/om/${T}_{}.txt 2>&1"
for c in bright dark side prof; do echo "== $c"; grep "|\|flicker\|SPILL" $S/om/${T}_$c.txt | tail -6; done; for c in bar_choc bar_cream bar_straw bar_sidec bar_sidep; do echo "$c $(grep BAR $S/om/${T}_$c.txt)"; done; grep -h "Error" $S/om/${T}_*.txt; true
