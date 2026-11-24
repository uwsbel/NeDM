#!/bin/bash
# The 3M on Go2, G1 and SO101 with the ball 3M's MLPEncoder as each trunk (--mlp encoder, see
# reproduce/g1_ablation/nets.py and reproduce/ball_mlp/mlp.py). Its parameter count is not matched
# to the 3T's. Data, seed, stages, schedule and selection are those of each case's first 3M run.
# Array tasks: 0 Go2 (go2_3m_encoder_s8), 1 G1 (g1_3m_encoder_s61), 2 SO101 (so101_3m_encoder_s61).
# Pool's is reproduce/pool_ablation/train.sbatch with TRUNK=encoder.
#
# Each task trains its model, then scores it, into
#   reproduce/go2_ablation/scores_go2_3m_encoder_s8.json
#   reproduce/g1_ablation/test_scores_g1_3m_encoder_s61.json
#   reproduce/so101_ablation/test_scores_so101_3m_encoder_s61.json
# A task stops at the 4 h limit: submit this script again, unchanged, and every unfinished run
# continues from its last check; a finished run is only scored again. Done when each task's log
# ends with THREE_MLP_ENCODER_DONE. Submit from the repository root:
#
#   cd $WORK/Documents/NRDLab && sbatch reproduce/hpcfund/three_mlp_encoder_train.sbatch
#
# Only one:  sbatch --array=2 reproduce/hpcfund/three_mlp_encoder_train.sbatch   (SO101)
#
#SBATCH -J 3m-encoder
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

TASK=${SLURM_ARRAY_TASK_ID:-0}
NAMES=(go2_3m_encoder_s8 g1_3m_encoder_s61 so101_3m_encoder_s61)
NAME=${NAMES[$TASK]}
cd "$REPO"
echo "node: $(hostname -s)  job: $SLURM_JOB_ID  run: $NAME"
case $TASK in
  0)
    python reproduce/go2_ablation/train.py --arch 3m --mlp encoder --device cuda
    ;;
  1)
    python reproduce/g1_ablation/train.py --arch 3m --mlp encoder --seed 61 --device cuda
    echo "THREE_MLP_ENCODER_TRAINED $NAME"
    python reproduce/g1_ablation/test.py "reproduce/g1_ablation/test_scores_${NAME}.json" \
      --run "$NAME" --device cuda
    ;;
  2)
    # As so101_ablation_train.sbatch: where `nrdlab hub pull so101` put its files.
    export NRDLAB_CACHE=$WORK/Documents/nrdlab
    python reproduce/so101_ablation/train.py --arch 3m --mlp encoder --seed 61 --device cuda
    echo "THREE_MLP_ENCODER_TRAINED $NAME"
    python reproduce/so101_ablation/test.py "reproduce/so101_ablation/test_scores_${NAME}.json" \
      --run "$NAME" --device cuda
    ;;
esac
echo "THREE_MLP_ENCODER_DONE $NAME"
