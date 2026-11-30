#!/bin/bash
R=/tmp/claude-0/-home-user-ClaudeCode/53ae7b21-e3b3-5c92-ac7e-facd0947dd55/scratchpad/lie215; B=/tmp/claude-0/-home-user-ClaudeCode/53ae7b21-e3b3-5c92-ac7e-facd0947dd55/scratchpad/bench
taskset -c 2,3 $R/run1.sh /home/user/ClaudeCode/v11.2.214_CleanBite l214_front $R/lie_front.mp4
taskset -c 2,3 $R/run1.sh /tmp/claude-0/-home-user-ClaudeCode/53ae7b21-e3b3-5c92-ac7e-facd0947dd55/scratchpad/snap215a l215_front $R/lie_front.mp4
taskset -c 2,3 $R/run1.sh /tmp/claude-0/-home-user-ClaudeCode/53ae7b21-e3b3-5c92-ac7e-facd0947dd55/scratchpad/snap215a b215_none /tmp/claude-0/-home-user-ClaudeCode/53ae7b21-e3b3-5c92-ac7e-facd0947dd55/scratchpad/bar214/bar_none.mp4
taskset -c 2,3 $R/run1.sh /tmp/claude-0/-home-user-ClaudeCode/53ae7b21-e3b3-5c92-ac7e-facd0947dd55/scratchpad/snap215a b215_h_choc /tmp/claude-0/-home-user-ClaudeCode/53ae7b21-e3b3-5c92-ac7e-facd0947dd55/scratchpad/bar214/barh_choc.mp4
echo done > $R/sB.done
