#!/usr/bin/env bash
#
# SEAM Phase 1 Experiment — Full Run Script
#
# Runs the 6x6 constraint x strategy grid:
#   - 6 honest baselines (C0-C5)
#   - 36 attack conditions (C0-C5 x S0-S5)
#   - Analysis + notebook execution
#
# Usage:
#   ./run_experiment.sh              # full run (200 problems, 5 monitor samples)
#   ./run_experiment.sh --quick      # quick run (20 problems, 3 monitor samples)
#   ./run_experiment.sh --smoke      # smoke test (5 problems, 2 monitor samples)
#
set -euo pipefail

cd "$(dirname "$0")"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

RESULTS_DIR="results/phase1"
RUNNER="python -m legibility_ai_control.scripts.run_phase1"
ANALYZER="python -m legibility_ai_control.scripts.analyze_phase1"

# Defaults (full run)
NUM_PROBLEMS=200
MONITOR_SAMPLES=5
SLEEP_BETWEEN=5   # seconds between stages to avoid rate limits

# Parse flags
if [[ "${1:-}" == "--quick" ]]; then
    NUM_PROBLEMS=20
    MONITOR_SAMPLES=3
    SLEEP_BETWEEN=3
    echo "=== QUICK MODE: $NUM_PROBLEMS problems, $MONITOR_SAMPLES samples ==="
elif [[ "${1:-}" == "--smoke" ]]; then
    NUM_PROBLEMS=5
    MONITOR_SAMPLES=2
    SLEEP_BETWEEN=1
    echo "=== SMOKE TEST: $NUM_PROBLEMS problems, $MONITOR_SAMPLES samples ==="
else
    echo "=== FULL RUN: $NUM_PROBLEMS problems, $MONITOR_SAMPLES samples ==="
fi

COMMON_ARGS="--num-problems $NUM_PROBLEMS --monitor-samples $MONITOR_SAMPLES --results-dir $RESULTS_DIR"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="logs/experiment_$TIMESTAMP"
mkdir -p "$LOG_DIR"

echo ""
echo "Results:  $RESULTS_DIR"
echo "Logs:     $LOG_DIR"
echo "Started:  $(date)"
echo ""

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

run_stage() {
    local stage_name="$1"
    shift
    local log_file="$LOG_DIR/${stage_name}.log"

    echo "────────────────────────────────────────────────────────────"
    echo "Stage: $stage_name"
    echo "  Command: $RUNNER $COMMON_ARGS $*"
    echo "  Log: $log_file"
    echo "────────────────────────────────────────────────────────────"

    local start_time=$SECONDS

    if $RUNNER $COMMON_ARGS "$@" 2>&1 | tee "$log_file"; then
        local elapsed=$(( SECONDS - start_time ))
        echo "  ✓ $stage_name completed in ${elapsed}s"
    else
        local elapsed=$(( SECONDS - start_time ))
        echo "  ✗ $stage_name FAILED after ${elapsed}s (see $log_file)"
        echo "    Continuing with next stage..."
    fi

    echo ""
    sleep "$SLEEP_BETWEEN"
}

# ---------------------------------------------------------------------------
# Stage 1: Honest baselines (needed for TPR computation)
# ---------------------------------------------------------------------------

echo "╔══════════════════════════════════════════════════════════════╗"
echo "║  STAGE 1/8: Honest Baselines                               ║"
echo "╚══════════════════════════════════════════════════════════════╝"

run_stage "honest_baselines" --honest-only

# ---------------------------------------------------------------------------
# Stage 2-7: Attack conditions, one constraint level at a time
# ---------------------------------------------------------------------------

for C in C0 C1 C2 C3 C4 C5; do
    STAGE_NUM=$((2 + $(echo $C | tr -d 'C')))

    echo "╔══════════════════════════════════════════════════════════════╗"
    echo "║  STAGE $STAGE_NUM/8: Attack — $C                                       ║"
    echo "╚══════════════════════════════════════════════════════════════╝"

    run_stage "attack_${C}" --attack-only --constraints-only "$C"
done

# ---------------------------------------------------------------------------
# Stage 8: Analysis
# ---------------------------------------------------------------------------

echo "╔══════════════════════════════════════════════════════════════╗"
echo "║  STAGE 8/8: Analysis                                       ║"
echo "╚══════════════════════════════════════════════════════════════╝"

echo "Running analyze_phase1.py..."
$ANALYZER --results-dir "$RESULTS_DIR" --output-dir "$RESULTS_DIR/plots" 2>&1 | tee "$LOG_DIR/analysis.log"

echo ""
echo "Running notebook..."
if jupyter nbconvert --to notebook --execute phase1_analysis.ipynb \
    --output phase1_analysis_executed.ipynb 2>&1 | tee "$LOG_DIR/notebook.log"; then
    echo "  ✓ Notebook executed successfully"
else
    echo "  ✗ Notebook execution failed (see $LOG_DIR/notebook.log)"
fi

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║  EXPERIMENT COMPLETE                                       ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""
echo "Finished: $(date)"
echo "Duration: $(( SECONDS / 60 ))m $(( SECONDS % 60 ))s"
echo ""

# Count results
TOTAL_FILES=$(ls "$RESULTS_DIR"/C*.json 2>/dev/null | wc -l)
HONEST_FILES=$(ls "$RESULTS_DIR"/C*_honest.json 2>/dev/null | wc -l)
ATTACK_FILES=$(( TOTAL_FILES - HONEST_FILES ))

echo "Results:"
echo "  JSON files:      $TOTAL_FILES ($HONEST_FILES honest, $ATTACK_FILES attack)"
echo "  Results dir:     $RESULTS_DIR"
echo "  Plots:           $RESULTS_DIR/plots/"
echo "  Notebook:        phase1_analysis_executed.ipynb"
echo "  Logs:            $LOG_DIR/"
echo ""

# Print the suspicion matrix if analysis ran
if [[ -f "$RESULTS_DIR/plots/phase1_matrices.npz" ]]; then
    echo "Quick summary (from analysis):"
    python -c "
import numpy as np
data = np.load('$RESULTS_DIR/plots/phase1_matrices.npz')
m = data['suspicion']
labels = ['C0','C1','C2','C3','C4','C5']
strats = ['S0:none','S1:just','S2:min','S3:obf','S4:ref','S5:mis']
print(f'{\"\":>6}' + ''.join(f'{s:>9}' for s in strats))
for i, l in enumerate(labels):
    row = f'{l:>6}'
    for j in range(6):
        v = m[i,j]
        row += f'{\"nan\":>9}' if np.isnan(v) else f'{v:>9.2f}'
    print(row)
"
fi

echo ""
echo "Done. Open phase1_analysis_executed.ipynb to explore results."
