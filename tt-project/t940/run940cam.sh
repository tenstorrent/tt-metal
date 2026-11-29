#!/bin/bash
# t940 camera-motion job: run940.sh on a default-on head (its tree snapshot from `setup940.sh <commit>`), text clips
# on the two camera-motion prompts of drive_t940.py (T940_CAM), into out/f<frames>cam.
#   run940cam.sh [frames=158] [commit=d0d559511a56] [stem=v1nm]     another stem's clips go to out/f<frames>cam-<stem>
F=${1:-158}; ST=${3:-v1nm}
export T940_CAM=1 T940_COMMIT=${2:-d0d559511a56} T940_STEM=$ST T940_KEY=f${F}cam$([ $ST = v1nm ] || echo -$ST)
exec bash /home/smarton/fasth3/tt-metal/tt-project/t940/run940.sh $F
