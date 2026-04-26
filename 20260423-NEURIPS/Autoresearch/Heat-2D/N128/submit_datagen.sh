#!/bin/bash
#SBATCH --job-name=h2d_datagen128
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --constraint=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-datagen-%j.out
#SBATCH --error=slurm-datagen-%j.err

set -eo pipefail
source /etc/profile.d/z00_lmod.sh 2>/dev/null || source /etc/profile.d/modules.sh 2>/dev/null || true
# pax cluster: spack python 3.10.4 + explicit cuda 12.2 + cudnn 8.9.7 (no module deps)
export PATH="/cluster/tufts/hpc/tools/spack/0.17.1/spack/opt/spack/linux-rhel7-ivybridge/gcc-7.3.0/python-3.10.4-xut6hisxyypyuvejvaqdq43k5o3znhjy/bin:$PATH"
export CUDA_HOME=/cluster/tufts/hpc/tools/cuda/12.2
export LD_LIBRARY_PATH="/cluster/tufts/hpc/tools/cudnn/8.9.7-12.x/cudnn-linux-x86_64-8.9.7.29_cuda12-archive/lib:/cluster/tufts/hpc/tools/cuda/12.2/targets/x86_64-linux/lib:${LD_LIBRARY_PATH}"
export PYTHONPATH="/cluster/tufts/paralab/tawal01/python310_libs/lib/python3.10/site-packages:$PYTHONPATH"
cd "/cluster/tufts/paralab/tawal01/NMROM-Apr8/20260423-NEURIPS/Autoresearch/Heat-2D/N128"

echo "=== datagen starting $(date) ==="
python3 -u - << 'PYEOF'
import fixed
print("Generating true N=128 data...")
fixed.generate_data(128, 500, 50)
print("Done.")
PYEOF
echo "=== datagen done $(date) ==="
