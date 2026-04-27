#!/bin/bash
#SBATCH --job-name=h3d_N128
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --exclude=s1cmp005,cc1gpu004
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -eo pipefail
source /etc/profile.d/z00_lmod.sh 2>/dev/null || source /etc/profile.d/modules.sh 2>/dev/null || true
# python/3.10.4 + cuda/12.2 + cudnn/8.9.7-12.x are now under modtree/deprecated.
module load modtree/deprecated
module load python/3.10.4 cuda/12.2 cudnn/8.9.7-12.x
export PYTHONPATH="/cluster/tufts/paralab/tawal01/python310_libs/lib/python3.10/site-packages:$PYTHONPATH"

cd "/cluster/tufts/paralab/tawal01/NMROM-Apr8/20260423-NEURIPS/Autoresearch/Heat-3D/N128"
echo "=== submit.sh: starting on $(hostname) at $(date) ==="
echo "=== python: $(which python3) ==="
python3 -u -c "import patch_nnls; import run; run.main()"
echo "=== submit.sh: done at $(date) ==="
