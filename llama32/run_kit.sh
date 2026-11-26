#!/bin/bash
# usage: run_kit.sh <config dir> <new work dir> [cp_commit -weights value] [extra cp_commit args...]
# Commits (under the GPU lock), makes a request (tools/make_request.py unless $REQ is set), proves and
# verifies; logs timings and peak memory (GNU time) per step.
set -euo pipefail
B=/home/jc2301/Projects/signed-model-output/wt-llama32-3b/prover/build/hc
LOCK=/home/jc2301/Projects/signed-model-output/.gpu.lock
TOOLS=/home/jc2301/Projects/signed-model-output/wt-llama32-3b/prover/tools
cfg=$1 work=$2 weights=${3:-made-up-blocks}; shift 3 || shift $#
mkdir -m 700 "$work"; cd "$work"; mkdir config in home tmp
cp "$cfg/policy.txt" "$cfg/KL.bin" "$cfg/layout.txt" config/
T() { /usr/bin/time -f "%e s elapsed, %M kB max RSS" -o "$1.time" "${@:2}"; }
EVICT="python3 /home/jc2301/Projects/signed-model-output/wt-llama32-3b/llama32/evict.py /home/jc2301/fp3b-runs"
$EVICT
echo "commit: $(date)"
T cp_commit flock $LOCK "$B/cp_commit" -weights "$weights" -config config -M 1 -ivk ivk -isk isk -worst-case-table "$work/wctable.txt" "$@" > cp_commit.log 2>&1 || { echo "cp_commit failed: $?"; tail -5 cp_commit.log; exit 1; }
cat cp_commit.time
id=$(sed -n "s/^commitment ID: //p" cp_commit.log | tr -d ' ')
echo "id $id"
if [ -n "${REQ:-}" ]; then cp "$REQ" in/example.req; else python3 -I -B "$TOOLS/make_request.py" config/policy.txt in/example.req; fi
$EVICT
echo "prove: $(date)"
T cp_prove flock $LOCK env HOME="$work/home" TMPDIR="$work/tmp" "$B/cp_prove" -isk "$work/isk" -in "$work/in" -out "$work/out" ${PROVE_ARGS:-} > cp_prove.log 2>&1 || { echo "cp_prove failed: $?"; tail -5 cp_prove.log; exit 1; }
cat cp_prove.time
echo "verify: $(date)"
status=0
T cp_verify "$B/cp_verify" config ivk in/example.req out/example.y out/example.proof -id "$id" > cp_verify.log 2>&1 || status=$?
cat cp_verify.time
echo "cp_verify status $status"
grep -E "^covered:|^commitment:|^proof of work:|^result-v1" cp_verify.log || true
tail -n 1 cp_verify.log
ls -l out/
