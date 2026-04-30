#!/bin/bash
#SBATCH --job-name=h3d_N32f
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
# python/3.10.4 + cuda/12.2 + cudnn/8.9.7-12.x are now under modtree/deprecated.
module load modtree/deprecated
module load python/3.10.4 cuda/12.2 cudnn/8.9.7-12.x
export PYTHONPATH="/cluster/tufts/paralab/tawal01/python310_libs/lib/python3.10/site-packages:$PYTHONPATH"

cd "/cluster/tufts/paralab/tawal01/NMROM-Apr8/20260423-NEURIPS/Autoresearch/Heat-3D/N32_fixed"
echo "=== submit.sh: starting on $(hostname) at $(date) ==="
echo "=== python: $(which python3) ==="
python3 -u run.py
echo "=== submit.sh: done at $(date) ==="
