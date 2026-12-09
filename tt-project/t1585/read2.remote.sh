# task 1585: read-only listing of what FastH3 has staged on exabox (runs on the login node)
cd /data/smarton/fasth3 || exit 1
echo "---TIME $(date '+%F %T %Z') utc $(date -u +%FT%TZ)"
df -h /data | tail -1
echo ---SINFO; sinfo -p bh_wan_machines -N -h -o "%N|%T|%E"
echo ---SQ; squeue -p bh_wan_machines -h -o "%i|%u|%P|%j|%T|%M|%l|%L|%N|%r" | head -30
echo ---MARKS; ls -la --time-style=+%FT%T nodes/bh-glx-120-b0[2-5]u0[28].* | awk '{print $5, $6, $7}'
echo ---STAMPS; for t in trees/.*.built; do echo "$t $(tr '\n' ' ' < $t)"; done
echo ---TREEHEADS; for t in trees/*/; do echo "$t head=$(git -C $t rev-parse HEAD 2>/dev/null | cut -c1-12) lib=$(ls $t/build_Release/lib 2>/dev/null | wc -l) env=$(ls -d $t/python_env 2>/dev/null)"; done
echo ---T1451; for d in flash upscaler v1 in twins; do find t1451/$d -maxdepth 2 -type f -printf "%s %p\n" | sort -k2 | head -20; done
echo ---FLASHSUM; cat t1451/bin/flash.sha256
echo ---DU; cat t1451/du-fasth3.txt t1451/du-extra.txt | head -60
echo ---OK; cd models; for f in $(find . -name "*.ok" -o -name "*.sha256ok" | sort); do echo "$(head -c 200 $f | tr '\n' ' ') $f"; done
echo ---H3FILES; find minimax-h3 -type f ! -name "*.ok" -printf "%s %p\n" | sort -k2
echo ---ADAPTERS; nice -n 19 sha256sum lightx2v-h3-turbo/*.safetensors
cd ..
echo ---DITCACHE; for d in dit_cache/* dit_cache/*/* t1451/dit_cache/*/*; do echo "$d"; done | head -60
echo ---JIT; ls -la --time-style=+%FT%T jit | awk '{print $5, $6, $7}' | tail -14
echo ---END
