#!/bin/bash
R=/tmp/claude-0/-home-user-ClaudeCode/53ae7b21-e3b3-5c92-ac7e-facd0947dd55/scratchpad/lie215; B=/tmp/claude-0/-home-user-ClaudeCode/53ae7b21-e3b3-5c92-ac7e-facd0947dd55/scratchpad/bench
taskset -c 0,1 $R/run1.sh /home/user/ClaudeCode/v11.2.214_CleanBite l214_side $R/lie_side.mp4
taskset -c 0,1 $R/run1.sh /tmp/claude-0/-home-user-ClaudeCode/53ae7b21-e3b3-5c92-ac7e-facd0947dd55/scratchpad/snap215a l215_side $R/lie_side.mp4
taskset -c 0,1 $R/run1.sh /home/user/ClaudeCode/v11.2.214_CleanBite l214_sidedeg $R/lie_sidedeg.mp4
taskset -c 0,1 $R/run1.sh /tmp/claude-0/-home-user-ClaudeCode/53ae7b21-e3b3-5c92-ac7e-facd0947dd55/scratchpad/snap215a l215_sidedeg $R/lie_sidedeg.mp4
echo done > $R/sA.done
