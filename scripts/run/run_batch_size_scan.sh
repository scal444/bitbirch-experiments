#!/bin/bash
# Batch-size scan of the two batched implementations on one library: how the batch size changes the clusters, their
# quality, the time and the memory. Tables go to data/batch_size/ of the results folder (results_<BB_RESULTS_NAME>).
#
#   bash scripts/run/run_batch_size_scan.sh [STAGE ...]      (default: labels metrics timing)
#
# Stages:
#   labels   nvMolKit batched and bblean batched labels at every batch size and input order (k = 3.5); batch size 4096
#            and bblean serial use the labels of run_quality_all.sh and are made here if missing
#   metrics  scripts/metrics/batch_size_scan.py: quality against chemistry per batch size and order, the check that
#            both implementations give the same clusters at every batch size, and agreement with bblean serial
#            (data/batch_size/quality.csv, agreement.csv)
#   timing   one timed run per batch size and implementation, input order 0 (data/batch_size/timings.csv); use an
#            otherwise idle machine
#
# Paths and builds come from config/paths.env. The smallest batch sizes are slow on the GPU (batch size 1: about five
# minutes per ChEMBL34 run): run detached, e.g. setsid bash scripts/run/run_batch_size_scan.sh < /dev/null > bs.log 2>&1 &
#
# Settings (environment variables):
DS=${DS:-chembl34}                        # library (one of the quality libraries that is also a timing set)
ORDERS=${ORDERS:-"0 1 2 3 4 5 6 7 8 9"}   # input orders
BATCH_SIZES=${BATCH_SIZES:-"1 4 16 64 256 512 1024 2048 4096 8192 16384 65536"}
THREADS=${THREADS:-36}                    # CPU threads for bblean batched
REPEATS=${REPEATS:-3}                     # timed repeats per batch size and implementation
K=3.5

cd "$(dirname "$0")/../.."
[ -f config/paths.env ] || [ -n "$BB_RESULTS_NAME" ] || {
  echo "config/paths.env not found: run \`cp config/paths.example.env config/paths.env\` and edit it"; exit 1; }
R=scripts/run
FAILED=()
run() { echo "+ $*"; "$@" || { echo "FAILED: $*"; FAILED+=("$*"); }; }

stage_labels() {
  run python $R/run_bblean.py bblean_serial "$DS" $K --seeds $ORDERS
  for B in $BATCH_SIZES; do
    run python $R/run_nvmolkit.py "$DS" $K --seeds $ORDERS --batch-size "$B"
    run python $R/run_bblean.py bblean_batched "$DS" $K --seeds $ORDERS --batch-size "$B" --threads "$THREADS"
  done
}

stage_metrics() {
  run python scripts/metrics/batch_size_scan.py "$DS" --k $K --orders $ORDERS --batch-sizes $BATCH_SIZES
}

stage_timing() {
  local out
  out=$(python -c "from scripts.common import paths as P; print(P.BATCH_SIZE / 'timings.csv')") || exit 1
  run python $R/perf_inputs.py "$DS"
  for B in $BATCH_SIZES; do
    run python $R/perf_run.py nvmolkit_batched "$DS" --k $K --batch-size "$B" --repeats "$REPEATS" --out "$out"
    run python $R/perf_run.py bblean_batched "$DS" --k $K --batch-size "$B" --threads "$THREADS" --repeats "$REPEATS" --out "$out"
  done
}

STAGES=${*:-labels metrics timing}
for st in $STAGES; do
  date; echo "STAGE $st"
  "stage_$st"
done
date
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "BATCH_SIZE_SCAN_DONE with ${#FAILED[@]} failed step(s):"; printf '  %s\n' "${FAILED[@]}"; exit 1
fi
echo BATCH_SIZE_SCAN_DONE
