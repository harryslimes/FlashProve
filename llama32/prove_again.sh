#!/bin/bash
# usage: prove_again.sh <work dir of run_kit.sh> <request file> <tag>
# A further cp_prove (under the GPU lock) and cp_verify on an existing commitment, timed.
set -euo pipefail
B=/home/jc2301/Projects/signed-model-output/wt-llama32-3b/prover/build/hc
LOCK=/home/jc2301/Projects/signed-model-output/.gpu.lock
work=$1 req=$2 tag=$3
cd "$work"; mkdir -m 700 in_$tag; cp "$req" in_$tag/example.req
id=$(sed -n "s/^commitment ID: //p" cp_commit.log | tr -d ' ')
python3 /home/jc2301/Projects/signed-model-output/wt-llama32-3b/llama32/evict.py /home/jc2301/fp3b-runs
T() { /usr/bin/time -f "%e s elapsed, %M kB max RSS" -o "$1.time" "${@:2}"; }
echo "prove $tag: $(date)"
T cp_prove_$tag flock $LOCK env HOME="$work/home" TMPDIR="$work/tmp" "$B/cp_prove" -isk "$work/isk" -in "$work/in_$tag" -out "$work/out_$tag" > cp_prove_$tag.log 2>&1 || { echo "cp_prove failed: $?"; tail -3 cp_prove_$tag.log; ls out_$tag; exit 1; }
cat cp_prove_$tag.time
status=0
T cp_verify_$tag "$B/cp_verify" config ivk in_$tag/example.req out_$tag/example.y out_$tag/example.proof -id "$id" > cp_verify_$tag.log 2>&1 || status=$?
cat cp_verify_$tag.time
echo "cp_verify status $status"
grep -E "^covered:|^commitment:|^proof of work:|^result-v1" cp_verify_$tag.log || true
tail -n 1 cp_verify_$tag.log
ls -l out_$tag/
