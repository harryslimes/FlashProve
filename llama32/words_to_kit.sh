#!/bin/bash
# usage: words_to_kit.sh BASE_POLICY WORDS WSUMS NEW_KIT_DIR  -- words_to_policy.py, then layout.txt and a planning call
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
mkdir -m 700 "$4"
python3 "$here/scales/words_to_policy.py" "$1" "$2" "$3" "$4/policy.txt" "$4/KL.bin" | tail -1
"$here/bin/cp_verify" -plan arrays "$4" 128 > "$4.arrays" || [ $? -eq 4 ] || { tail -1 "$4.arrays"; exit 1; }
l=$(awk '$1 == "group" && $2 == "link" { print $5 }' "$4/policy.txt")
python3 -B "$here/prover/tools/pack_layout.py" --arrays "$4.arrays" "$l" 4 > "$4/layout.txt"
rm "$4.arrays"
"$here/bin/cp_verify" -plan accounting "$4" 128 | grep -E '^plan: not|^PLAN|^NO|^length: proof' || true
