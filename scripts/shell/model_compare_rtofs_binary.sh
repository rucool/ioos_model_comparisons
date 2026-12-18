#!/bin/bash
PATH=/bin:/usr/bin;
PATH="/home/hurricaneadm/miniconda3/bin:$PATH"
logdir=$HOME/logs/model_comparisons/rtofs_binary
log_file_name=rtofs_binary-$(date --utc +%Y%m%d).log
logfile=$logdir/${log_file_name}
mkdir -p $logdir

echo ---------------- Start ---------------------- >> $logfile
date >> $logfile

# One run at a time: a run takes ~50-80 min on an hourly cron, and a hung
# one used to stay forever while new ones stacked up behind it.
exec 9>/tmp/rtofs_binary_model_comparisons.lock
if ! flock -n 9; then
    echo "Previous run still going; skipping this one." >> $logfile
    echo ---------------- End ------------------------ >> $logfile
    exit 0
fi

source ~/miniconda3/etc/profile.d/conda.sh
conda activate model_comps
export PYPROJ_GLOBAL_CONTEXT=ON
export MPLBACKEND=agg
timeout 2h python /home/hurricaneadm/scripts/temp/ioos_model_comparisons/scripts/maps/models/synchronous/rtofs_binary_model_comparisons.py \
    --data-dir /home/hurricaneadm/data/rtofs_archv \
    --regions guam hawaii fiji >> $logfile 2>&1
status=$?
[ $status -eq 124 ] && echo "Killed after 2h (timeout)." >> $logfile
conda deactivate

echo ---------------- End ------------------------ >> $logfile
