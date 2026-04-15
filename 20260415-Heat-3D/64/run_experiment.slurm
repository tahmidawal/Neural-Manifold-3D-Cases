#!/usr/bin/env bash
# run_experiment.slurm — Heat3D ViT-LinearCP autoresearch launcher (32^3)
#SBATCH --job-name=heat3d_vitcp_64
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=160G
#SBATCH --time=4:00:00
#SBATCH --output=slurm_%j.out
#SBATCH --error=slurm_%j.err

set -euo pipefail

STAGE="${1:-all}"   # all | data | train | rom

module load python/3.10.4 cuda/12.2 cudnn/8.9.7-12.x
export PYTHONPATH=/cluster/tufts/paralab/tawal01/python310_libs/lib/python3.10/site-packages:${PYTHONPATH:-}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR=platform

SCRIPT_DIR="/cluster/tufts/paralab/tawal01/NMROM-Apr8/20260415-Heat-3D/64"
cd "$SCRIPT_DIR"

echo "============================================"
echo "Heat3D ViT-LinearCP autoresearch ($(basename $SCRIPT_DIR))  stage=$STAGE"
echo "Node:  $(hostname)   GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo unknown)"
echo "Start: $(date)"
echo "============================================"

if [[ "$STAGE" == "data" ]]; then
  python generate_heat_data.py --grid 64
  exit 0
fi

if [[ "$STAGE" == "all" || "$STAGE" == "train" ]]; then
  python train_heat_vitcp.py
  grep -q "Training complete" training_vitcp.log || { echo "[FAIL] training"; exit 1; }
fi

if [[ "$STAGE" == "all" || "$STAGE" == "rom" ]]; then
  rm -f plots/eq_cache_vitcp.pkl
  python nm_rom_heat_vitcp.py 2>&1 | tee nm_rom_output_vitcp.log
  grep -q "NM-ROM v2 Complete" nm_rom_output_vitcp.log || { echo "[FAIL] rom"; exit 1; }
fi

grep -E "Avg speedup|Avg FOM time|Avg ROM time|Avg rel-L2|Best val loss" \
    training_vitcp.log nm_rom_output_vitcp.log 2>/dev/null || true
echo "End: $(date)"
