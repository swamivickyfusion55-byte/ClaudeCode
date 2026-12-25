export S=/tmp/claude-0/s/646435861116/scratchpad FAST_SWAP=1 PYTHONDONTWRITEBYTECODE=1 PHOENIX_FAST_SWAP=0 OMP_NUM_THREADS=2 PACK=${PACK:-/home/user/ClaudeCode/v11.2.235_FaceEdge2} PFX=${PFX:-a}
j() { l=$PFX\_$1; c=$2; shift 2; /home/user/ClaudeCode/verification/steadyside231/run_one.sh $PACK $l $c.mp4 enh=None "$@" > $S/ms/$l.out 2>&1; echo $l >> $S/ms/done_$PFX; }; export -f j
A=$S/mv/swing2_refA.jpg; B=$S/mv/swing2_refB.jpg; KA=$S/mv/kiss_refA.jpg; KB=$S/mv/kiss_refB.jpg
xargs -P 2 -L 1 bash -c 'j "$@"' _ <<L
noref $S/ms/late
goodref $S/ms/late refs=$A,$B
staleref $S/ms/late refs=$S/ms/stale_ref.jpg,$B
lying $S/ms/lying refs=$KA,$KB
L
