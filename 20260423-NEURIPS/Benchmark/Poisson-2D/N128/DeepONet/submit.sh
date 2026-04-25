#!/bin/bash
#SBATCH --job-name=bm_p2d_don_128
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --constraint=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -eo pipefail
source /etc/profile.d/z00_lmod.sh 2>/dev/null || source /etc/profile.d/modules.sh 2>/dev/null || true
source /cluster/tufts/paralab/tawal01/activate_pytorch310.sh
module load cuda/12.2 cudnn/8.9.7-12.x
export PYTHONPATH="/cluster/tufts/paralab/tawal01/python310_libs/lib/python3.10/site-packages:$PYTHONPATH"

cd "/cluster/tufts/paralab/tawal01/NMROM-Apr8/20260423-NEURIPS/Benchmark/Poisson-2D/N128/DeepONet"
echo "=== starting on $(hostname) at $(date) ==="
python3 -u experiment.py
echo "=== done at $(date) ==="
