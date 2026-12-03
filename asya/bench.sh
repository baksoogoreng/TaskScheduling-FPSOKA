#!/usr/bin/env bash
# Pemakaian: asya/bench.sh [solver.py] [seed] [instance...]
# Menjalankan local judge di public instance dan meringkas Q, K, checkpoint Efficiency.
HERE="$(cd "$(dirname "$0")" && pwd)"
S="${1:-$HERE/sa_alns.py}"
SOLVER="$(cd "$(dirname "$S")" && pwd)/$(basename "$S")"
cd "$HERE/../soka-kit" || exit 1
SEED="${2:-1}"; shift 2 2>/dev/null
INST="${*:-P-G-T P-G-N P-R-T P-R-N P-S-T P-S-N}"
for i in $INST; do
  out=$(python3 judge.py run "$SOLVER" --sdk soka_sdk.py --instance "instances/$i.json" --seed "$SEED" 2>&1)
  st=$(echo "$out" | sed -n 's/^status=\([A-Z]*\).*FE=\([0-9/]*\).*wall time=\([0-9.]*\)s.*/\1 FE=\2 wall=\3s/p')
  q=$(echo "$out" | sed -n 's/^Quality Q (CPMK-3) *= *\([0-9.]*\).*/\1/p')
  k=$(echo "$out" | sed -n 's/^Compliance K (CPMK-1) = *\([0-9.]*\).*/\1/p')
  cp=$(echo "$out" | sed -n 's/^checkpoint.*: //p')
  printf "%-6s Q=%-5s K=%-5s %s  %s\n" "$i" "$q" "$k" "$st" "$cp"
  [ -n "$VERBOSE" ] && echo "$out" | grep '\[sa-alns\]'
done
