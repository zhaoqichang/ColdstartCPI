#!/usr/bin/env bash
# From the project folder with the PyTorch environment active: bash run.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BERT_DIR=${BERT_DIR:-"$HOME/ColdstartCPI_S4_gUh5ff/prot_bert_bfd"}
RESULTS=${RESULTS:-Results/loRA_20_full}
REFERENCE=${REFERENCE:-Reference}
mkdir -p "$RESULTS"
exec 9>>"$RESULTS/running.lock"
flock -n 9 || { echo "Another runner already owns $RESULTS"; exit 1; }
exec >>"$RESULTS/runner.log" 2>&1
echo "Started $(date -Is) PID $$"
echo "$$" > "$RESULTS/runner.pid"
trap 'echo "$?" > "$RESULTS/exit_code"' EXIT
echo running > "$RESULTS/exit_code"

test -s "$BERT_DIR/pytorch_model.bin"
test -s "$RESULTS/preflight.json"
test -s "$RESULTS/data_manifest.json"
python -B - <<'PY'
import torch, transformers
print("Python environment:", torch.__version__, transformers.__version__)
PY
sha256sum *.py run.sh > "$RESULTS/source.sha256"
# One worker per GPU. Each worker owns five independently initialized runs.
pids=()
for index in 0 1 2 3; do
    scenario="S$((index + 1))"
    echo "$scenario GPU=$index"
    (
        export CUDA_VISIBLE_DEVICES=$index
        exec python -B -u train_BindingDB_AIBind.py --scenarios "$scenario" \
             --results "$RESULTS" --bert "$BERT_DIR"
    ) >> "$RESULTS/$scenario.log" 2>&1 &
    pids+=("$!")
    echo "$!" > "$RESULTS/$scenario.pid"
done

failed=0
for i in 0 1 2 3; do
    if wait "${pids[$i]}"; then
        echo "S$((i+1)) completed $(date -Is)"
    else
        echo "S$((i+1)) failed. See its log."
        failed=1
    fi
done
if [ "$failed" -ne 0 ]; then
    python -B summarize.py --results "$RESULTS" --reference "$REFERENCE" --partial
    exit 1
fi
python -B summarize.py --results "$RESULTS" --reference "$REFERENCE"
echo "All 20 runs and paired evaluation finished $(date -Is)"
