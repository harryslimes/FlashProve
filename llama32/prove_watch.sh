#!/bin/bash
# usage: prove_watch.sh <isk dir> <request> <new work dir> [-memory words]
# One cp_prove under the GPU lock, with memwatch.sh sampling it. Writes mem.tsv, cp_prove.log, cp_prove.time.
set -u
isk=$1 req=$2 work=$3 MEM=${4:-}
B=/home/jc2301/Projects/signed-model-output/wt-llama32-3b/prover/build/hc/cp_prove
H=/home/jc2301/Projects/signed-model-output/wt-llama32-3b/llama32
mkdir -m 700 "$work" && cd "$work" && mkdir in home tmp && cp "$req" in/example.req
python3 $H/evict.py /home/jc2301/fp3b-runs
exec 9>/home/jc2301/Projects/signed-model-output/.gpu.lock; flock 9
/usr/bin/time -f "%e s elapsed, %M kB max RSS" -o cp_prove.time env HOME=$work/home TMPDIR=$work/tmp "$B" -isk "$isk" -in $work/in -out $work/out ${MEM:+-memory $MEM} > cp_prove.log 2>&1 &
tpid=$!
sleep 0.3
pid=$(pgrep -P $tpid | head -1)
$H/memwatch.sh "$pid" mem.tsv &
wait $tpid; echo "status $?"; cat cp_prove.time
sleep 1
awk 'NR>1{if($2>r)r=$2; if($3>g)g=$3; if($2+$3*1024>s){s=$2+$3*1024}} END{print "peak rss", r/1048576, "GB; peak gpu", g/1024, "GiB; peak rss+gpu", s/1048576, "GB"}' mem.tsv
