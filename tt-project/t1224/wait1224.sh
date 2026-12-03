#!/bin/bash
# wait1224.sh: read-only wake probe of task 1224. Exit 0 once task 1194's authors'-code HyperFlow 8 clip at
# 1344x768 is under the private folder (all 39 frames and the final latents), or after 16:30 PST 12-03 so a
# wake looks at what happened to that run; 1 while neither.
REF=/home/smarton/fasth3/private/hyperflow-8fwd/cpu-1344
f=$(ls -d "$REF"/frames/*hyperflow*/ 2>/dev/null | head -1)
l=$(ls "$REF"/latents/*hyperflow*/final-latents.pt 2>/dev/null | head -1)
if [ -n "$f" ] && [ -e "${f}0038.png" ] && [ -n "$l" ]; then
  echo "wait1224: the authors' HyperFlow 8 clip at 1344x768 is there ($f)"
  exit 0
fi
if [ "$(date +%s)" -ge 1796344200 ]; then
  echo "wait1224: past 16:30 PST 12-03 and no clip under $REF: look at task 1194's CPU run"
  exit 0
fi
echo "wait1224: waiting for task 1194's authors' HyperFlow 8 CPU clip (1344x768) under $REF"
exit 1
