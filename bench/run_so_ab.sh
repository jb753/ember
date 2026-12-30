#!/usr/bin/env bash
# A/B two or more BUILDS of the same production kernel, launch-interleaved.
#
# Each candidate gets its OWN build, and the .so is swapped between launches, so
# every one is what production would ship. The swap is launch-outer, build-inner, so
# each build is sampled across the whole time window and drift cannot alias onto
# whichever ran last. bench_prod_baseline.py's --label records which build a row came
# from, and its paired-within-launch analysis then differences them inside a launch.
#
# Build each candidate with `make compile`, or gcc with the flags in setup.py, and copy
# its .so aside BEFORE running this. Label the one the rest are compared with `base`.
#
# Usage:
#   BUILDS="base=/path/base.so cand=/path/new.so" \
#   LIB=_march_kernels ARM=residual NRANKS=8 NCELL=1000000 REPS=30 LAUNCHES=10 \
#   RESULTS=bench/results/my_ab.jsonl bench/run_so_ab.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Random environment padding per rank per launch: see layout_pad.sh.
source bench/layout_pad.sh

BUILDS="${BUILDS:?set BUILDS=\"label=path label=path ...\"}"
LAUNCHES="${LAUNCHES:-10}"
NRANKS="${NRANKS:-8}"
NCELL="${NCELL:-1000000}"
REPS="${REPS:-30}"
ARM="${ARM:-residual}"
# The library that is swapped: _march_kernels, _visc_kernels or fortran.
LIB="${LIB:-_march_kernels}"
PERIODIC_K="${PERIODIC_K:-}"
PERIODIC_ARGS=()
[ -n "$PERIODIC_K" ] && PERIODIC_ARGS=(--periodic-k "$PERIODIC_K")
RESULTS="${RESULTS:-bench/results/bench_so_ab.jsonl}"
# Symbol the fingerprint is taken on
SYMBOL="${SYMBOL:-residual}"

SO_DEST="$(ls src/ember/"$LIB".cpython-*.so)"
[ -f "$SO_DEST" ] || { echo "no built library at src/ember/$LIB*.so" >&2; exit 1; }
# The in-tree .so is about to be overwritten repeatedly; keep the one that was
# there so the tree is left as it was found.
ORIG="$(mktemp)"
cp "$SO_DEST" "$ORIG"
restore() { cp "$ORIG" "$SO_DEST"; rm -f "$ORIG"; }
trap restore EXIT

for spec in $BUILDS; do
    path="${spec#*=}"
    [ -f "$path" ] || { echo "no such .so: $path" >&2; exit 1; }
done

CPUS="${CPUS:-}"
if [ -z "$CPUS" ]; then
    CPUS="$(uv run python bench/socket_cpus.py --n "$NRANKS" 2>/dev/null || true)"
    if [ -z "$CPUS" ]; then
        for ((c = 0; c < NRANKS; c++)); do CPUS="$CPUS $c"; done
    fi
fi
read -r -a CPU_LIST <<< "$CPUS"

export OMP_NUM_THREADS=1
# `uv run` would otherwise re-sync and REBUILD the extension, overwriting the
# .so this script just swapped in.
export UV_NO_SYNC=1
rm -f "$RESULTS"

echo "=== $(hostname): $LAUNCHES launches x $NRANKS ranks, ncell=$NCELL, $REPS reps"
echo "=== library: $LIB  arm: $ARM  builds: $BUILDS"
echo "=== cpus:   ${CPU_LIST[*]:0:$NRANKS}"
for spec in $BUILDS; do
    label="${spec%%=*}"
    cp "${spec#*=}" "$SO_DEST"
    echo "--- $label"
    uv run python bench/codegen_gauge.py "$SYMBOL" --so "$SO_DEST" 2>/dev/null | sed 's/^/    /' || true
done

for ((L = 0; L < LAUNCHES; L++)); do
    for spec in $BUILDS; do
        label="${spec%%=*}"
        cp "${spec#*=}" "$SO_DEST"
        BARRIER="ember-soab-$$-$L-$label"
        pids=()
        for ((rk = 0; rk < NRANKS; rk++)); do
            EMBER_LAYOUT_PAD="$(layout_pad)" EMBER_BENCH_RANK=$rk EMBER_BARRIER="$BARRIER" \
                taskset -c "${CPU_LIST[$rk]}" uv run python bench/bench_prod_baseline.py \
                --nranks "$NRANKS" --ncell "$NCELL" --reps "$REPS" --arm "$ARM" \
                --label "$label" "${PERIODIC_ARGS[@]}" \
                --launch "$L" --json "$RESULTS" >/dev/null &
            pids+=($!)
        done
        for p in "${pids[@]}"; do wait "$p"; done
        rm -f "/dev/shm/$BARRIER" 2>/dev/null || true
    done
    echo "  launch $L done"
done

uv run python bench/bench_prod_baseline.py --analyze "$RESULTS"
