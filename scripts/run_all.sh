#!/usr/bin/env bash
# Regenerate every figure of the review into ./output (PDF, 600-dpi PNG and TIFF)
# and copy the submission set as output/submission/Fig1.tif ... Fig14.tif.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export FIG_OUT="${FIG_OUT:-$ROOT/output}"
mkdir -p "$FIG_OUT/submission"
cd "$ROOT/figures"
# order = figure number in the manuscript
ORDER=(fig_process fig_sources fig_datasets fig2_overview fig3_architectures fig_foundation_models
       fig4_hexafuse fig_tasks fig_task_family fig_arch_pie fig_arch_year fig_modality_family
       fig_landmark_repro fig_challenges)
for name in "${ORDER[@]}"; do
  python "$name.py"
done
i=1
for name in "${ORDER[@]}"; do
  cp "$FIG_OUT/$name.tiff" "$FIG_OUT/submission/Fig$i.tif"
  i=$((i + 1))
done
echo "Done: figures in $FIG_OUT, submission TIFFs in $FIG_OUT/submission"
