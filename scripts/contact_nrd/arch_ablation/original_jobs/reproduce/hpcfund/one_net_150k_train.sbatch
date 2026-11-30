#!/bin/bash
# Every 1T and 1M at 150 000 updates, the 3T's total (collision 30 000 + co-training 120 000) and
# what the push-T 1T and 1M already use. Tasks 0-5 train a new run from the start, with nothing
# but the number of updates changed from its 120 000-update run (the horizon and rollout ramps are
# fractions of the stage, so they stretch with it); task 6 continues the push-T 1T, which is at
# 150 000 already. Train + test in one job, one array task per model.
#
#   task  case    model                        run                                120 000-update run
#   0     G1      1T, unified, FFN solved      g1_1t_ffn_unified_150k_s61         g1_1t_unified_s61 (FFN 736)
#   1     G1      1M, unified, linear path     g1_1m_unified_lin_150k_s61         g1_1m_unified_lin_s61
#   2     ball    1T, unified, FFN solved      ball_1t_ffn_unified_150k_s61       ball_1t_ffn_unified_s61
#   3     ball    1M, unified, linear path     ball_1m_unified_lin_150k_s61       ball_1m_unified_lin_s61
#   4     pool    1T, unified, FFN solved      pool_1t_ffn_unified_150k_s61       pool_1t_ffn_unified_s61
#   5     pool    1M, unified, linear path     pool_1m_unified_lin_150k_s61       pool_1m_unified_lin_s61
#   6     push-T  1T, unified, FFN solved      so101_1t_ffn_unified_s61           (continues at 120 000 of 150 000)
#   7     G1      3M, selected on the official score   g1_3m_official_s61         g1_3m_s61 (motion score)
#
# Task 7 is not a one-network model: it is the G1 3M (residual MLP trunks, 2 531 477 parameters,
# the 3T's stages) trained again with its checks selecting the best state on the official score,
# as the released 3T and the 3M of the other cases do; g1_3m_s61 selected on the motion score.
#
# Sizes are those of the 120 000-update runs (each log prints the count), but the G1 1T's: its
# FFN width is now solved too (747 expected, in place of 4 x 184 = 736; 2 530 920 parameters, the
# 3T has 2 530 941), where it was 2 506 632 (-0.96 %). Go2 is not part of this script.
#
# Scores: reproduce/g1_ablation/test_scores_<run>.json, reproduce/matched_ablation/test_scores_<run>.json,
# reproduce/so101_ablation/test_scores_<run>.json.
#
# A task stops at the 4 h limit: submit this script again, unchanged, and every unfinished run
# continues from its last check; a finished run is not trained again. Done when each task's log
# ends with ONE_NET_150K_DONE. Submit from the repository root:
#
#   cd $WORK/Documents/NRDLab && sbatch reproduce/hpcfund/one_net_150k_train.sbatch
#
#SBATCH -J one-net-150k
#SBATCH -o outputs/hpcfund_logs/%x.%A_%a.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 04:00:00
#SBATCH -p mi3001x
#SBATCH --array=0-7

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
export PYTHONUNBUFFERED=1
UPDATES=150000

#        0     1     2     3     4     5     6      7
CASES=(g1    g1    ball  ball  pool  pool  so101  g1)
ARCHS=(1t    1m    1t    1m    1t    1m    1t     3m)
T=${SLURM_ARRAY_TASK_ID:-0}
CASE=${CASES[$T]}
ARCH=${ARCHS[$T]}
# The published setups: 1T unified loss; 1M unified loss and linear path.
if [ "$ARCH" = 1t ]; then OPTS=(--loss unified); SUFFIX=_unified
else OPTS=(--loss unified --linear); SUFFIX=_unified_lin; fi
cd "$REPO"
echo "node: $(hostname -s)  job: $SLURM_JOB_ID  case: $CASE  arch: $ARCH  code: $(git log --oneline -1)"
case $CASE in
  g1)
    export NRDLAB_CACHE=$WORK/Documents/nrdlab/cache
    if [ "$ARCH" = 3m ]; then
      NAME=g1_3m_official_s61
      python reproduce/g1_ablation/train.py --arch 3m --seed 61 --budget matched \
        --select official --device cuda
      echo "ONE_NET_150K_TRAINED $NAME"
      python reproduce/g1_ablation/test.py "reproduce/g1_ablation/test_scores_${NAME}.json" \
        --run "$NAME" --device cuda
      echo "ONE_NET_150K_DONE $NAME"
      exit 0
    fi
    FFN=(); F=
    [ "$ARCH" = 1t ] && { FFN=(--solve-ffn); F=_ffn; }
    NAME=g1_${ARCH}${F}${SUFFIX}_150k_s61
    python reproduce/g1_ablation/train.py --arch "$ARCH" --seed 61 --budget matched \
      "${OPTS[@]}" "${FFN[@]}" --updates $UPDATES --device cuda
    echo "ONE_NET_150K_TRAINED $NAME"
    python reproduce/g1_ablation/test.py "reproduce/g1_ablation/test_scores_${NAME}.json" \
      --run "$NAME" --device cuda
    ;;
  ball|pool)
    if [ "$CASE" = ball ]; then
      FULL=bouncing_ball
      export NRDLAB_CACHE=$WORK/Documents/nrdlab/cache
    else
      FULL=pool
      export NRDLAB_CACHE=$WORK/Documents/nrdlab
    fi
    FFN=(); F=
    [ "$ARCH" = 1t ] && { FFN=(--solve-ffn); F=_ffn; }
    NAME=${CASE}_${ARCH}${F}${SUFFIX}_150k_s61
    python -m nrdlab.cli.main hub pull contact-nrd --part "${FULL}-train"
    python reproduce/matched_ablation/train.py --case "$FULL" --arch "$ARCH" --seed 61 \
      "${OPTS[@]}" "${FFN[@]}" --updates $UPDATES --device cuda
    echo "ONE_NET_150K_TRAINED $NAME"
    python reproduce/matched_ablation/test.py "reproduce/matched_ablation/test_scores_${NAME}.json" \
      --case "$FULL" --run "$NAME" --device cuda
    ;;
  so101)
    export NRDLAB_CACHE=$WORK/Documents/nrdlab
    NAME=so101_1t_ffn_unified_s61
    python reproduce/so101_ablation/train.py --arch 1t --loss unified --solve-ffn --seed 61 \
      --device cuda
    echo "ONE_NET_150K_TRAINED $NAME"
    python reproduce/so101_ablation/test.py "reproduce/so101_ablation/test_scores_${NAME}.json" \
      --run "$NAME" --device cuda
    ;;
esac
echo "ONE_NET_150K_DONE $NAME"
