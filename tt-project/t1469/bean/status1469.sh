#!/bin/bash
# task 1469: one-screen state of the CPU reference render on its box (read-only).   status1469.sh
T=/mnt/raid/smarton/fasth3-t1469; O=$T/ref-s44
echo "sig: fwd=$(ls $O/forward[0-9][0-9].pt 2> /dev/null | wc -l) rdone=$([ -e $O/RENDER-DONE ] && echo 1 || echo 0) x0=$(ls $O/x0-f[0-9].done 2> /dev/null | wc -l) done=$([ -e $O/DONE ] && echo 1 || echo 0) frames=$(ls $O/frames 2> /dev/null | wc -l) setup=$([ -e $T/setup.ok ] && echo 1 || echo 0) node=$(cat $O/node 2> /dev/null)"
echo "blk: $(grep -h '"stage": "block"' $O/progress.jsonl 2> /dev/null | tail -1 | cut -c1-200)"
echo "fwd: $(grep -h -o 'forward [0-9]*: [0-9.]* min; timesteps [^;]*' $O/run.log 2> /dev/null | tr '\n' '|' | cut -c1-600)"
echo "lora: $(grep -h -o 'LightX2V adapter: .*' $O/run.log 2> /dev/null | tail -1 | cut -c1-200)"
echo "yuv: $([ -e $O/ref.yuv ] && sha256sum $O/ref.yuv | cut -c1-64) $(stat -c %s $O/ref.yuv 2> /dev/null)"
grep -h '^{' $O/held-box.jsonl 2> /dev/null | cut -c1-12000 | sed 's/, "step": \[[^]]*\]//g; s/, "mod17": \[[^]]*\]//g; s/, "mod3": \[[^]]*\]//g' | cut -c1-700 | sed 's/^/held: /'
grep -h 'loaded in\|equal\|differs\|block progress\|chunked attention\|Traceback\|Error\|Killed\|read back\|lossless frames\|x0 after\|decode check\|stepping aside\|render done\|done:' $O/run.log 2> /dev/null | tail -12 | cut -c1-260
echo "dog: $(grep -c 'paused while' $O/watchdog.log 2> /dev/null) pauses; $(tail -n 1 $O/watchdog.log 2> /dev/null | cut -c1-200)"
