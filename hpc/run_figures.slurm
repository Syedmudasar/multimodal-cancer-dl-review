#!/bin/bash
#SBATCH --job-name=review_figs
#SBATCH --partition=shortq
#SBATCH --qos=shortq
#SBATCH --account=scholar
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=logs/review_figs_%j.out
#SBATCH --error=logs/review_figs_%j.err
## The figures need no GPU. If the queue only accepts GPU jobs, uncomment the next line.
##SBATCH --gres=gpu:h100_1g.12gb:1

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load anaconda 2>/dev/null || module load conda 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate review_fig
export MPLBACKEND=Agg
bash scripts/run_all.sh
python scripts/check_fonts.py output || true
echo "Finished on $(hostname) at $(date)"
