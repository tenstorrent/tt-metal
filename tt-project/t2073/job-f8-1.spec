ID=sound-t2073-f8-1
TASK=t2073
CONFIG=sound-t2073-f8-1
TIMEOUT=600
WORKDIR=/home/smarton/fasth3/data/t2073
ENV=/home/smarton/fasth3/data/t2073/kit/env2073.yaml
CMD=bash /home/smarton/fasth3/data/t2073/kit/job2073.sh f8 570 294cf432c9e8
# blx04 reason: the before clip (job 432) and every 6-forward clip it is read against were rendered on blx04; the 8-forward clips must come from the same box, build and start noise to be read beside them (step 4 of the 14:31 PST update, message id 5468)
# blx04 due: 16:30
