#!/bin/bash
# probe_all.sh PACK TAG [k=v...]: the empty mouths and the bars, three at a time
P=$1; T=$2; shift 2; S=/tmp/claude-0/s/646435861116/scratchpad; D=$(dirname $0)
for g in "bright dark side" "bar_choc bar_cream bar_straw"; do for c in $g; do OMP_NUM_THREADS=2 $S/venv/bin/python -I $D/mouth_probe.py $P $S/om/$c.mp4 sheet=$S/om/${T}_$c.jpg "$@" > $S/om/${T}_$c.txt 2>&1 & done; wait; done
for c in bright dark side; do echo "== $c"; grep "|\|flicker" $S/om/${T}_$c.txt | tail -5; done; for c in bar_choc bar_cream bar_straw; do echo "$c $(grep BAR $S/om/${T}_$c.txt)"; done; grep -h "Error" $S/om/${T}_*.txt
