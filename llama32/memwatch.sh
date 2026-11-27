#!/bin/bash
# usage: memwatch.sh <pid> <out.tsv>  -- samples every 0.5 s: time, host RSS (kB), the process's GPU
# memory per nvidia-smi (MiB), system MemAvailable (kB), and the last line of the process's log dir if given
pid=$1 out=$2
echo -e "t\trss_kB\tgpu_MiB\tmemavail_kB" > "$out"
t0=$(date +%s.%N)
while kill -0 "$pid" 2>/dev/null; do
  rss=$(awk '/VmRSS/{print $2}' /proc/$pid/status 2>/dev/null)
  gpu=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v p=$pid '$1==p{print $2}')
  av=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  echo -e "$(echo "$(date +%s.%N) - $t0" | bc)\t${rss:-0}\t${gpu:-0}\t$av" >> "$out"
  sleep 0.5
done
