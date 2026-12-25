export S=/tmp/claude-0/s/646435861116/scratchpad FAST_SWAP=1 PYTHONDONTWRITEBYTECODE=1 PHOENIX_FAST_SWAP=0 OMP_NUM_THREADS=2
j() { v=$1; n=$2; d=$3; shift 3; [ $v = old ] && p=/home/user/ClaudeCode/v11.2.235_FaceEdge2 || p=$S/snap236; [ "$1" = one ] && { shift; set -- one=1 "face_mode=1 face" "$@"; }; /home/user/ClaudeCode/verification/steadyside231/run_one.sh $p r_${v}_$n $d.mp4 enh=None "$@" > $S/ms/r_${v}_$n.out 2>&1; echo ${v}_$n >> $S/ms/done_r; }; export -f j
M=$S/mv; A=$M/swing2_refA.jpg; B=$M/swing2_refB.jpg; ST=$S/ms/stale_ref.jpg
KA=$M/kiss_refA.jpg; KB=$M/kiss_refB.jpg
xargs -P 2 -L 1 bash -c 'j "$@"' _ <<L
new by2 $S/ms/by2 refs=$ST,$B
old by2 $S/ms/by2 refs=$ST,$B
new kissR $M/kiss refs=$KA,$KB
old kissR $M/kiss refs=$KA,$KB
new kissS $M/kiss refs=$ST,$KB
old kissS $M/kiss refs=$ST,$KB
L
