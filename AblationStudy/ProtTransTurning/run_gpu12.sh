#!/usr/bin/env bash
# Resume the existing study. GPU 1 runs S4 while GPU 2 runs S3, then S1.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# No worker inherits access to an unspecified GPU.
export CUDA_VISIBLE_DEVICES=""
R=Results/loRA_20_full
BERT_DIR="$HOME/ColdstartCPI_S4_gUh5ff/prot_bert_bfd"
test -s "$R/preflight.json" && test -s "$R/data_manifest.json" && test -s "$BERT_DIR/pytorch_model.bin" || exit 2
exec 9>>"$R/running.lock"
flock -n 9 || { echo "Another runner already owns $R"; exit 1; }
sha256sum -c --quiet "$R/source.sha256"

# Verify the physical slots from the incident report even if CUDA enumerates differently.
card_uuid() {
    local index="$1" bus="$2" uuid
    test "$(nvidia-smi -i "$index" --query-gpu=pci.bus_id --format=csv,noheader)" = "$bus" || return 1
    uuid=$(nvidia-smi -i "$index" --query-gpu=uuid --format=csv,noheader) || return 1
    [[ "$uuid" == GPU-?* ]] || return 1
    echo "$uuid"
}
gpu1=$(card_uuid 1 00000000:81:00.0)
gpu2=$(card_uuid 2 00000000:C1:00.0)
[[ "$gpu1" != "$gpu2" ]]
log="$R/resume_gpu12_$(date +%Y%m%d_%H%M%S)"
mkdir "$log"
cp -p "$R"/{runner.log,runner.pid,exit_code,source.sha256,S?.pid} "$log/"
wc -c "$R"/S?.log > "$log/log_offsets.txt"
sha256sum "$R"/S?/*/{predictions.csv,metrics.json} > "$log/completed.sha256"
sha256sum run_gpu12.sh > "$log/launcher.sha256"
exec >> "$R/runner.log" 2>&1
echo "Started $(date -Is) PID $$ $log GPU1=S4 GPU2=S3->S1"
echo "$$" > "$R/runner.pid"
trap 'echo "$?" > "$R/exit_code"' EXIT
echo running > "$R/exit_code"
echo queued > "$log/S1.status"
echo completed > "$log/S2.status"

verify_case() {
    python -B - "$R" "$1" <<'PY'
import json
import sys
from pathlib import Path
from summarize import check_run

root, scenario = Path(sys.argv[1]), sys.argv[2]
runs = json.loads((root / "data_manifest.json").read_text())["runs"]
for i in range(5):
    folder = root / scenario / str(i)
    reference = Path("Reference") / f"BindingDB_AIBind_{scenario}_{i}.csv"
    count, _, _ = check_run(folder, reference)
    if count != runs[f"{scenario}/{i}"]["test"]["used"]:
        raise ValueError(f"{scenario}/{i} test row count mismatch")
print(f"{scenario} verified 5/5 runs")
PY
}

run_case() {
    local scenario="$1" index="$2" uuid="$3" pid rc
    echo "Starting $scenario on GPU $index at $(date -Is)"
    echo running > "$log/$scenario.status"
    echo "Resume $(date -Is) GPU=$index" >> "$R/$scenario.log"
    CUDA_VISIBLE_DEVICES="$uuid" python -B -u train_BindingDB_AIBind.py \
        --scenarios "$scenario" --results "$R" --bert "$BERT_DIR" >> "$R/$scenario.log" 2>&1 &
    pid=$!
    echo "$pid" > "$R/$scenario.pid"
    echo "$pid" > "$log/$scenario.worker"
    if wait "$pid" && verify_case "$scenario"; then
        echo verified > "$log/$scenario.status"
        echo "Completed $scenario on GPU $index at $(date -Is)"
    else
        rc=$?
        echo "failed $rc" > "$log/$scenario.status"
        echo "Failed $scenario on GPU $index, exit $rc at $(date -Is)"
        return "$rc"
    fi
}

run_case S4 1 "$gpu1" &
lane1=$!
(
    run_case S3 2 "$gpu2" || { echo blocked > "$log/S1.status"; exit 1; }
    run_case S1 2 "$gpu2"
) &
lane2=$!
failed=0
wait "$lane1" || failed=1
wait "$lane2" || failed=1
if [ "$failed" -ne 0 ]; then
    python -B summarize.py --results "$R" --reference Reference --partial
    exit 1
fi
sha256sum --check --quiet "$log/completed.sha256"
python -B summarize.py --results "$R" --reference Reference
echo "All 20 runs and paired evaluation finished $(date -Is)"
