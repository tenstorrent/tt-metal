#!/bin/bash
O=$1; shift
X='colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0'
L="lutrgb=r='clip(val*8,0,255)':g='clip(val*8,0,255)':b='clip(val*8,0,255)'"
for f in "$@"; do b=$(basename $f .mp4)
 ffmpeg -nostdin -loglevel error -y -threads 4 -i "$f" -vf "format=gbrp,tblend=all_mode=difference,$L,tpad=start=1:start_mode=clone,setpts=N/(24*TB),format=yuv420p" -r 24 -c:v libx264 -preset veryfast -crf 17 -x264-params "$X" -an "$O/$b-diff.mp4" || echo FAIL $b
done
echo diffs done
