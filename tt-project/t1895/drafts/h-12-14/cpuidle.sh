# prints per-CPU busy fraction over 4 s, the idle whole cores and memory/disk; read only
a=$(grep '^cpu[0-9]' /proc/stat); sleep 4; b=$(grep '^cpu[0-9]' /proc/stat)
paste <(echo "$a") <(echo "$b") | awk '{n=substr($1,4)+0; t1=0; for(i=2;i<=9;i++)t1+=$i; t2=0; for(i=13;i<=20;i++)t2+=$i; idle=($16+$17)-($5+$6); busy[n]=1-idle/(t2-t1); N=(n>N?n:N)}
END{h=(N+1)/2; free=""; nf=0; for(c=0;c<h;c++){ if(busy[c]<0.15 && busy[c+h]<0.15){free=free" "c; nf++} } printf "idle whole cores (%d of %d):%s\n", nf, h, free;
 half=""; for(c=0;c<h;c++){ if((busy[c]<0.15) != (busy[c+h]<0.15)) half=half" "c } printf "cores with one busy thread:%s\n", half}'
echo "load: $(cut -d' ' -f1-3 /proc/loadavg)  $(date +%H:%M:%S\ %Z)"
free -g | awk 'NR==2{print "mem GB total/used/avail: "$2"/"$3"/"$7}'
df -BG --output=avail,pcent /mnt/raid 2>/dev/null | tail -n 1 | awk '{print "raid free: "$1" ("$2" used)"}'
