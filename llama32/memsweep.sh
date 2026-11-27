#!/bin/bash
H=/home/jc2301/Projects/signed-model-output/wt-llama32-3b/llama32
R=/home/jc2301/fp3b-runs
V=/home/jc2301/Projects/signed-model-output/FlashProve/bin/cp_verify
ID=83a2d12dd0a2a396b9c346a9fae47277ecfc4bba14cd2b309c9d8c8e5fd6f0e0
i=0
for mem in "lean" "late-on-keys,tensor-rooms=6" "experts-by-layer,rest-by-turns,late-on-keys" "experts-by-layer,rest-by-turns,late-on-keys,layer-rebuilt=5,attention-rebuilt=5,head-rebuilt=5,tail-rebuilt=5"; do
  i=$((i+1)); w=$R/m2_$i
  echo "== $mem"
  $H/prove_watch.sh $R/s6a/isk $R/calib/req_baker_own512.req $w "$mem" 2>&1 | tail -3
  (cd $w && $V ../s6a/config ../s6a/ivk in/example.req out/example.y out/example.proof -id $ID > cp_verify.log 2>&1; echo "verify exit $? $(tail -1 cp_verify.log) proof $(stat -c%s out/example.proof 2>/dev/null)")
done
echo SWEEPDONE
