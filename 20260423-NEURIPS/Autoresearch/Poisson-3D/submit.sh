#!/bin/bash
# submit.sh — submit one Poisson-3D autoresearch experiment to SLURM.
# Usage: sbatch submit.sh
# Walltime: 4 hours (training ~90min + benchmark ~60min at N=32–128).

#SBATCH --job-name=p3d_auto
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --constraint=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -eo pipefail

source /etc/profile.d/z00_lmod.sh 2>/dev/null || source /etc/profile.d/modules.sh 2>/dev/null || true
source /cluster/tufts/paralab/tawal01/activate_pytorch310.sh
module load cuda/12.2 cudnn/8.9.7-12.x
export PYTHONPATH="/cluster/tufts/paralab/tawal01/python310_libs/lib/python3.10/site-packages:$PYTHONPATH"

cd "/cluster/tufts/paralab/tawal01/NMROM-Apr8/20260423-NEURIPS/Autoresearch/Poisson-3D"

echo "=== submit.sh: starting on $(hostname) at $(date) ==="
echo "=== python: $(which python3) ==="
python3 -u run.py
echo "=== submit.sh: done at $(date) ==="
