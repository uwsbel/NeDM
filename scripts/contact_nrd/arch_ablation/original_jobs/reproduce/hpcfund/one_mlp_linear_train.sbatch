#!/bin/bash
# The 1M with the 3T's linear path (--linear) and the unified loss (--loss unified), train + test
# in one job, one array task per case:
#   0: G1     g1_1m_orig_unified_lin_s61   (as g1_1m_orig_unified_s61, plus the linear path)
#   1: SO101  so101_1m_unified_lin_s61     (as so101_1m_unified_s61, plus the linear path)
#   2: Go2    go2_1m_unified_lin_s8        (as go2_1m_unified_s8, plus the linear path)
# --linear: a ridge fit of the one-step change on the newest standardised state and command is
# added to the head's output and the head's last layer starts at zero, so training starts from the
# linear fit as the 3T's networks do (reproduce/g1_1t_fair/train.py, reproduce/go2_ablation/train.py).
# With the unified loss the output scale is then set to the loss's unit (refit_output_scale).
# LOSS=3t (sbatch --export=ALL,LOSS=3t ...) trains with the 3T's balanced terms instead.
#
# Each task trains its model, then tests it: G1 and SO101 into
# reproduce/<case>_ablation/test_scores_<run>.json, Go2 into reproduce/go2_ablation/scores_<run>.json.
# A task stops at the 4 h limit: submit this script again, unchanged, and every unfinished run
# continues from its last check; a finished run is not trained again and goes straight to its
# test. Repeat until every task's log ends with ONE_MLP_LINEAR_DONE. Submit from the repository root:
#
#   cd $WORK/Documents/NRDLab && sbatch reproduce/hpcfund/one_mlp_linear_train.sbatch
#
# Only some tasks:  sbatch --array=2 reproduce/hpcfund/one_mlp_linear_train.sbatch   (Go2)
#
#SBATCH -J 1m-linear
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
export NRDLAB_CACHE=$WORK/Documents/nrdlab/cache
export PYTHONUNBUFFERED=1

LOSS=${LOSS:-unified}
U=$([ "$LOSS" = unified ] && echo _unified || true)
CASES=(g1 so101 go2)
CASE=${CASES[${SLURM_ARRAY_TASK_ID:-0}]}
cd "$REPO"
echo "node: $(hostname -s)  job: $SLURM_JOB_ID  case: $CASE"
case $CASE in
  g1)
    NAME=g1_1m_orig${U}_lin_s61
    python reproduce/g1_ablation/train.py --arch 1m --seed 61 --budget original --linear --loss "$LOSS" --device cuda
    echo "ONE_MLP_LINEAR_TRAINED $NAME"
    python reproduce/g1_ablation/test.py "reproduce/g1_ablation/test_scores_${NAME}.json" \
      --run "$NAME" --device cuda
    ;;
  so101)
    NAME=so101_1m${U}_lin_s61
    # Where `nrdlab hub pull so101` and `... contact-nrd --part so101_push_t-test` put their files.
    export NRDLAB_CACHE=$WORK/Documents/nrdlab
    python reproduce/so101_ablation/train.py --arch 1m --seed 61 --linear --loss "$LOSS" --device cuda
    echo "ONE_MLP_LINEAR_TRAINED $NAME"
    python reproduce/so101_ablation/test.py "reproduce/so101_ablation/test_scores_${NAME}.json" \
      --run "$NAME" --device cuda
    ;;
  go2)
    NAME=go2_1m${U}_lin_s8
    python reproduce/go2_ablation/train.py --arch 1m --linear --loss "$LOSS" --device cuda   # trains, then scores
    ;;
esac
echo "ONE_MLP_LINEAR_DONE $NAME"
