#!/bin/bash
# SO101 push-T ablation, train + test in one job: 1T, 1M, 3M, seed 61 (array tasks 0-2), each at
# the released 3T's 2 420 190 parameters and 150 000 updates, on the NRD corpus (nrd_data).
# The 3T is the released so101/rot_sc8_s61 and is not trained. See reproduce/so101_ablation/README.md.
#
# Each task trains its model, then tests it on the SO101 test shots into
# reproduce/so101_ablation/test_scores_<run>.json. A task stops at the 4 h limit: submit this
# script again, unchanged, and every unfinished run continues from its last check (every 10 000
# updates); a finished run is not trained again and goes straight to its test. Repeat until every
# task's log ends with SO101_ABLATION_DONE. Submit from the repository root:
#
#   cd $WORK/Documents/NRDLab && sbatch reproduce/hpcfund/so101_ablation_train.sbatch
#
# Only some tasks:  sbatch --array=2 reproduce/hpcfund/so101_ablation_train.sbatch   (the 3M)
#
#SBATCH -J so101-ablation
#SBATCH -o outputs/hpcfund_logs/%x.%A_%a.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 04:00:00
#SBATCH -p mi3001x
#SBATCH --array=0-2

: "${WORK:?WORK is not set}"
export REPO=$WORK/Documents/NRDLab
export VENV=$REPO/.venv
unset VIRTUAL_ENV
module purge
module load gnu12 rocm
source "$REPO/recipes/batch_render/hpcfund/env.sh"
set -euo pipefail

: "${SLURM_JOB_ID:?run this through sbatch, not on the login node}"
export NRDLAB_DATA=$WORK/Documents/nrdlab/data
# Where `nrdlab hub pull so101` and `... contact-nrd --part so101_push_t-test` put their files.
export NRDLAB_CACHE=$WORK/Documents/nrdlab
export PYTHONUNBUFFERED=1

ARCHS=(1t 1m 3m)
ARCH=${ARCHS[${SLURM_ARRAY_TASK_ID:-0}]}
NAME=so101_${ARCH}_s61

cd "$REPO"
echo "node: $(hostname -s)  job: $SLURM_JOB_ID  run: $NAME"
python reproduce/so101_ablation/train.py --arch "$ARCH" --seed 61 --device cuda
echo "SO101_ABLATION_TRAINED $NAME"
python reproduce/so101_ablation/test.py "reproduce/so101_ablation/test_scores_${NAME}.json" \
  --run "$NAME" --device cuda
echo "SO101_ABLATION_DONE $NAME"
