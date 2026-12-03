#!/usr/bin/env bash
# One-time setup on the HPC login node: folder, code, and a small conda environment.
# Usage:  bash setup_hpc.sh            (run from anywhere)
set -euo pipefail
BASE="$HOME/review_figures"
mkdir -p "$BASE"
cd "$BASE"
if [ ! -d multimodal-cancer-dl-review ]; then
  # private repository: clone over SSH (key added to GitHub) or HTTPS with a personal access token
  git clone git@github.com:Syedmudasar/multimodal-cancer-dl-review.git
fi
cd multimodal-cancer-dl-review
module load anaconda 2>/dev/null || module load conda 2>/dev/null || true
if ! conda env list | grep -q "^review_fig "; then
  conda env create -f environment.yml
fi
mkdir -p logs
echo "Setup finished in $BASE/multimodal-cancer-dl-review"
echo "Submit with:  sbatch hpc/run_figures.slurm"
