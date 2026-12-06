#!/bin/bash
cd /home/smarton/fasth3/data || exit 1
LOG=/home/smarton/fasth3/tt-metal/tt-project/t1395/delete.log
echo "== t697 ${MB:-}511MB top: $(ls /home/smarton/fasth3/data/t697 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t697 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t697 && echo "deleted t697" >> $LOG
echo "== t636 ${MB:-}442MB top: $(ls /home/smarton/fasth3/data/t636 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t636 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t636 && echo "deleted t636" >> $LOG
echo "== t648 ${MB:-}441MB top: $(ls /home/smarton/fasth3/data/t648 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t648 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t648 && echo "deleted t648" >> $LOG
echo "== t634 ${MB:-}374MB top: $(ls /home/smarton/fasth3/data/t634 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t634 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t634 && echo "deleted t634" >> $LOG
echo "== t959 ${MB:-}344MB top: $(ls /home/smarton/fasth3/data/t959 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t959 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t959 && echo "deleted t959" >> $LOG
echo "== t962 ${MB:-}336MB top: $(ls /home/smarton/fasth3/data/t962 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t962 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t962 && echo "deleted t962" >> $LOG
echo "== t774 ${MB:-}322MB top: $(ls /home/smarton/fasth3/data/t774 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t774 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t774 && echo "deleted t774" >> $LOG
echo "== t811 ${MB:-}275MB top: $(ls /home/smarton/fasth3/data/t811 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t811 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t811 && echo "deleted t811" >> $LOG
echo "== t650 ${MB:-}182MB top: $(ls /home/smarton/fasth3/data/t650 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t650 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t650 && echo "deleted t650" >> $LOG
echo "== t793 ${MB:-}167MB top: $(ls /home/smarton/fasth3/data/t793 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t793 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t793 && echo "deleted t793" >> $LOG
echo "== t701 ${MB:-}156MB top: $(ls /home/smarton/fasth3/data/t701 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t701 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t701 && echo "deleted t701" >> $LOG
echo "== t955 ${MB:-}146MB top: $(ls /home/smarton/fasth3/data/t955 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t955 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t955 && echo "deleted t955" >> $LOG
echo "== t645 ${MB:-}86MB top: $(ls /home/smarton/fasth3/data/t645 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t645 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t645 && echo "deleted t645" >> $LOG
echo "== t659 ${MB:-}78MB top: $(ls /home/smarton/fasth3/data/t659 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t659 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t659 && echo "deleted t659" >> $LOG
echo "== t778 ${MB:-}64MB top: $(ls /home/smarton/fasth3/data/t778 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t778 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t778 && echo "deleted t778" >> $LOG
echo "== t773 ${MB:-}59MB top: $(ls /home/smarton/fasth3/data/t773 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t773 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t773 && echo "deleted t773" >> $LOG
echo "== t720 ${MB:-}57MB top: $(ls /home/smarton/fasth3/data/t720 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t720 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t720 && echo "deleted t720" >> $LOG
echo "== t647 ${MB:-}57MB top: $(ls /home/smarton/fasth3/data/t647 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t647 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t647 && echo "deleted t647" >> $LOG
echo "== t744 ${MB:-}55MB top: $(ls /home/smarton/fasth3/data/t744 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t744 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t744 && echo "deleted t744" >> $LOG
echo "== t874 ${MB:-}36MB top: $(ls /home/smarton/fasth3/data/t874 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t874 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t874 && echo "deleted t874" >> $LOG
echo "== t897 ${MB:-}29MB top: $(ls /home/smarton/fasth3/data/t897 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t897 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t897 && echo "deleted t897" >> $LOG
echo "== t856 ${MB:-}27MB top: $(ls /home/smarton/fasth3/data/t856 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t856 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t856 && echo "deleted t856" >> $LOG
echo "== t906 ${MB:-}26MB top: $(ls /home/smarton/fasth3/data/t906 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t906 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t906 && echo "deleted t906" >> $LOG
echo "== t985 ${MB:-}25MB top: $(ls /home/smarton/fasth3/data/t985 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t985 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t985 && echo "deleted t985" >> $LOG
echo "== t725 ${MB:-}19MB top: $(ls /home/smarton/fasth3/data/t725 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t725 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t725 && echo "deleted t725" >> $LOG
echo "== t709 ${MB:-}19MB top: $(ls /home/smarton/fasth3/data/t709 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t709 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t709 && echo "deleted t709" >> $LOG
echo "== t748 ${MB:-}18MB top: $(ls /home/smarton/fasth3/data/t748 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t748 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t748 && echo "deleted t748" >> $LOG
echo "== t864 ${MB:-}15MB top: $(ls /home/smarton/fasth3/data/t864 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t864 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t864 && echo "deleted t864" >> $LOG
echo "== t794 ${MB:-}15MB top: $(ls /home/smarton/fasth3/data/t794 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t794 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t794 && echo "deleted t794" >> $LOG
echo "== t873 ${MB:-}11MB top: $(ls /home/smarton/fasth3/data/t873 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t873 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t873 && echo "deleted t873" >> $LOG
echo "== t757 ${MB:-}2MB top: $(ls /home/smarton/fasth3/data/t757 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t757 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t757 && echo "deleted t757" >> $LOG
echo "== t851 ${MB:-}1MB top: $(ls /home/smarton/fasth3/data/t851 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t851 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t851 && echo "deleted t851" >> $LOG
echo "== t849 ${MB:-}1MB top: $(ls /home/smarton/fasth3/data/t849 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t849 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t849 && echo "deleted t849" >> $LOG
echo "== t929 ${MB:-}0MB top: $(ls /home/smarton/fasth3/data/t929 | head -8 | tr "\n" " ") newest: $(find /home/smarton/fasth3/data/t929 -type f -printf "%TY-%Tm-%Td\n" | sort | tail -1)" >> $LOG
nice -n 19 ionice -c3 rm -rf /home/smarton/fasth3/data/t929 && echo "deleted t929" >> $LOG
