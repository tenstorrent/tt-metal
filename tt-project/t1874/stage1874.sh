set -e
D=/mnt/raid/smarton/fasth3-t1874; S=/mnt/raid/smarton/fasth3-t1843/bin1843/devjob1843.sh
sed -e '25s|O=\$Q/|O=/mnt/raid/smarton/fasth3-t1874/|' -e '47s|DRV=\$Q/bin1843/drive1843.py|DRV=/mnt/raid/smarton/fasth3-t1874/ctl1874.py|' $S > $D/devjob1874.sh.new
mv $D/devjob1874.sh.new $D/devjob1874.sh
diff $S $D/devjob1874.sh | cut -c1-200
mkdir -p /mnt/raid/smarton/fasth3-d30u08/t1874
echo "TT_METAL_HOME=$D/b/a29b7b89691c" > /mnt/raid/smarton/fasth3-d30u08/t1874/job.env.new
mv /mnt/raid/smarton/fasth3-d30u08/t1874/job.env.new /mnt/raid/smarton/fasth3-d30u08/t1874/job.env
grep -n 'T1843_OUT=\|pytest' $D/devjob1874.sh | cut -c1-200 | head -5
grep -n '\$0\|BASH_SOURCE' $D/devjob1874.sh | cut -c1-160 | head -5
