#!/bin/sh
# Runs the analysis scripts in the order REPRODUCE.md lists them and saves each
# script's console output to logs/<script>.log.
# Usage, from the repository root: sh run_all.sh

set -e
cd "$(dirname "$0")/analysis"
mkdir -p ../logs

for s in feature_selection correlation_tables tool_comparison group_analysis method_comparison \
         strategy_comparison make_figure1 make_figure2 c1_robustness c1_paired_bootstrap \
         c2_nested_cv symmetric_nested_cv stability_sensitivity residual_diagnostics \
         length_sensitivity union_pool
do
    echo "$s.py"
    python3 "$s.py" > "../logs/$s.log" 2>&1
done
