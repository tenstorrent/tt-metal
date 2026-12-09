# task 1585: read-only (one ssh): node b05u08, marks, upscaler sum, tip tree
F=/data/smarton/fasth3; N=bh-glx-120-b05u08
echo "---TIME $(date -u '+%F %T') UTC"
echo ---SINFO; sinfo -h -p bh_wan_machines -N -o '%N %T %E' | sort -u
echo ---SQ; squeue -h -p bh_wan_machines -o '%i %u %j %T %M %l %N %r' | cut -c1-150
echo ---MARKS; ls -la --time-style=+%FT%T $F/nodes/ 2>/dev/null | grep -E 'b05u08|b04u08' | cut -c20-150
echo ---UPSCALER; sha256sum $F/t1451/upscaler/upscaler.safetensors
echo ---TIPTREE; ls -d $F/trees/ltxrt-tip-ba296b2 2>&1 | cut -c1-120; grep -l 8dbf2bb0 $F/trees/.*.built 2>/dev/null | head -5
echo ---FLASHPY; ls -la $F/t1451/flash/fl2va_bf16/hyperflow_h3_flash_transformer.py 2>&1 | cut -c1-160
echo ---END
