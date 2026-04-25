#!/bin/bash
# Submit every (PDE, resolution, model) job. Prints job IDs.
set -eo pipefail
ROOT="/cluster/tufts/paralab/tawal01/NMROM-Apr8/20260423-NEURIPS/Benchmark"

# Heat-2D N=128 needs the pkl first — submit data gen and grab its job id
H128_PKL="/cluster/tufts/paralab/tawal01/NMROM-Apr8/20260423-NEURIPS/Autoresearch/Heat-2D/N128/training_data_2d_128.pkl"
DEP=""
if [[ ! -f "$H128_PKL" ]]; then
  GEN_ID=$(sbatch --parsable "$ROOT/Heat-2D/N128/gen_data.sh")
  echo "Heat-2D N=128 data-gen job: $GEN_ID"
  DEP="--dependency=afterok:$GEN_ID"
fi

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
  jid=$(sbatch --parsable "$d/submit.sh")
  echo "$jid  $d"
done

# Heat-2D N=128 jobs depend on the data-gen
for d in "$ROOT/Heat-2D/N128/FNO" "$ROOT/Heat-2D/N128/DeepONet"; do
  jid=$(sbatch --parsable $DEP "$d/submit.sh")
  echo "$jid  $d (deps=$DEP)"
done
