#!/bin/bash
# Submit a dry-run of every experiment to SLURM.
# Skips Heat-2D N=128 (depends on the not-yet-generated pkl).
set -eo pipefail
ROOT="/cluster/tufts/paralab/tawal01/NMROM-Apr8/20260423-NEURIPS/Benchmark"

for d in \
    "$ROOT/Poisson-2D/N64/FNO" \
    "$ROOT/Poisson-2D/N64/DeepONet" \
    "$ROOT/Poisson-2D/N128/FNO" \
    "$ROOT/Poisson-2D/N128/DeepONet" \
    "$ROOT/Poisson-3D/N32/FNO" \
    "$ROOT/Poisson-3D/N32/DeepONet" \
    "$ROOT/Poisson-3D/N64/FNO" \
    "$ROOT/Poisson-3D/N64/DeepONet" \
    "$ROOT/Heat-2D/N64/FNO" \
    "$ROOT/Heat-2D/N64/DeepONet" \
    "$ROOT/Heat-3D/N32/FNO" \
    "$ROOT/Heat-3D/N32/DeepONet" \
    "$ROOT/Heat-3D/N64/FNO" \
    "$ROOT/Heat-3D/N64/DeepONet" ; do
  pde=$(basename $(dirname $(dirname $d)))
  res=$(basename $(dirname $d))
  model=$(basename $d)
  short="${pde:0:4}_${res}_${model:0:3}"
  cat <<SBATCH > /tmp/dry_${short}.sh
#!/bin/bash
#SBATCH --job-name=dry_${short}
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --constraint=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=$d/slurm-dry-%j.out
#SBATCH --error=$d/slurm-dry-%j.err
set -eo pipefail
source /etc/profile.d/z00_lmod.sh 2>/dev/null || source /etc/profile.d/modules.sh 2>/dev/null || true
source /cluster/tufts/paralab/tawal01/activate_pytorch310.sh
module load cuda/12.2 cudnn/8.9.7-12.x
export PYTHONPATH="/cluster/tufts/paralab/tawal01/python310_libs/lib/python3.10/site-packages:\$PYTHONPATH"
cd $d
python3 -u experiment.py --dry-run
SBATCH
  jid=$(sbatch --parsable /tmp/dry_${short}.sh)
  echo "$jid  $short  $d"
done
