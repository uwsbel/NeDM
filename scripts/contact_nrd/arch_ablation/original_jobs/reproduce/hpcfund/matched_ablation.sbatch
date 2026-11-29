#!/bin/bash
# The size-matched ablation models on the Hub (uwsbel/NeDM, contact_nrd/arch_ablation), train + test
# in one job, one array task per model. This file is NRDLab's two job scripts merged
# (reproduce/hpcfund/matched_ablation_train.sbatch and matched_ablation_fit.sbatch), with the two
# runs they superseded left out (ball_1t_unified_s61 and pool_1t_unified_s61, 3.4 % and 3.3 % above
# their 3T). The commands of every task are those of the two scripts, unchanged; it runs in an
# NRDLab checkout, as they do.
#
# Rule: the 3T as released; 3M, 1T and 1M each solved to the 3T's parameter count
# (reproduce/matched_ablation/README.md). Training as the published setups: 3M the 3T's schedule,
# 1T the unified loss, 1M the unified loss and the linear path.
#
#   task  case    model               run                            name on the Hub        parameters (3T)
#   0     G1      1T                  g1_1t_unified_s61              g1_locomotion_1t_s61   2 506 632  (2 530 941)
#   1     G1      1M                  g1_1m_unified_lin_s61          g1_locomotion_1m_s61   2 536 741
#   2     ball    3M                  ball_3m_s61                    bouncing_ball_3m_s61   2 398 389  (2 397 853)
#   3     ball    1T, FFN solved      ball_1t_ffn_unified_s61        bouncing_ball_1t_s61   2 398 808
#   4     ball    1M                  ball_1m_unified_lin_s61        bouncing_ball_1m_s61   2 397 851
#   5     pool    3M                  pool_3m_s61                    pool_3m_s61            2 404 812  (2 404 916)
#   6     pool    1T, FFN solved      pool_1t_ffn_unified_s61        pool_1t_s61            2 404 328
#   7     pool    1M                  pool_1m_unified_lin_s61        pool_1m_s61            2 405 520
#   8     push-T  3M, MLPEncoder      so101_3m_encoder_matched_s61   so101_push_t_3m_s61    2 420 030  (2 420 190)
#
# The counts are those of the runs' score files. Not here, because other job scripts trained them:
# push-T's 1T and 1M (unified_1net_train.sbatch, one_mlp_linear_train.sbatch) and the G1 3M
# (three_mlp_encoder_train.sbatch).
#
# G1 runs go to runs/ContactNRD-G1Locomotion/train-model-ablation (reproduce/g1_ablation), ball and
# pool runs to runs/ContactNRD-{Ball,Pool}/train-model-matched (reproduce/matched_ablation), the
# push-T run to runs/ContactNRD-SO101PushT/train-model-ablation (reproduce/so101_ablation). Scores:
# test_scores_<run>.json in the folder of the script that trained the run.
#
# A task stops at the 4 h limit: submit this script again, unchanged, and every unfinished run
# continues from its last check; a finished run is not trained again and goes straight to its
# test. Repeat until every task's log ends with MATCHED_ABLATION_DONE. Submit from the repository
# root:
#
#   cd $WORK/Documents/NRDLab && sbatch reproduce/hpcfund/matched_ablation.sbatch
#
# Only some tasks:  sbatch --array=2-4 reproduce/hpcfund/matched_ablation.sbatch   (the ball)
#
#SBATCH -J matched-ablation
#SBATCH -o outputs/hpcfund_logs/%x.%A_%a.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 04:00:00
#SBATCH -p mi3001x
#SBATCH --array=0-8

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

#        0        1        2        3        4        5        6        7        8
CASES=(g1       g1       ball     ball     ball     pool     pool     pool     so101)
ARCHS=(1t       1m       3m       1t       1m       3m       1t       1m       3m)
T=${SLURM_ARRAY_TASK_ID:-0}
CASE=${CASES[$T]}
ARCH=${ARCHS[$T]}
# The published setups: 1T unified loss; 1M unified loss and linear path; 3M the 3T's own terms.
case $ARCH in
  3m) OPTS=();                            SUFFIX= ;;
  1t) OPTS=(--loss unified);              SUFFIX=_unified ;;
  1m) OPTS=(--loss unified --linear);     SUFFIX=_unified_lin ;;
esac
cd "$REPO"
echo "node: $(hostname -s)  job: $SLURM_JOB_ID  case: $CASE  arch: $ARCH  code: $(git log --oneline -1)"
case $CASE in
  g1)
    export NRDLAB_CACHE=$WORK/Documents/nrdlab/cache   # where g1_locomotion-train and -test are
    NAME=g1_${ARCH}${SUFFIX}_s61
    python reproduce/g1_ablation/train.py --arch "$ARCH" --seed 61 --budget matched \
      "${OPTS[@]}" --device cuda
    echo "MATCHED_ABLATION_TRAINED $NAME"
    python reproduce/g1_ablation/test.py "reproduce/g1_ablation/test_scores_${NAME}.json" \
      --run "$NAME" --device cuda
    ;;
  ball|pool)
    if [ "$CASE" = ball ]; then
      FULL=bouncing_ball
      export NRDLAB_CACHE=$WORK/Documents/nrdlab/cache   # where bouncing_ball-train is
    else
      FULL=pool
      export NRDLAB_CACHE=$WORK/Documents/nrdlab         # where pool-train, -test and -models are
    fi
    # The 1T's width moves in steps of 8, which left it more than 3 % above the 3T: its blocks' FFN
    # width is solved as well (699 and 700, in place of 4 x 184 = 736).
    if [ "$ARCH" = 1t ]; then
      OPTS+=(--solve-ffn)
      NAME=${CASE}_1t_ffn_unified_s61
    else
      NAME=${CASE}_${ARCH}${SUFFIX}_s61
    fi
    python -m nrdlab.cli.main hub pull contact-nrd --part "${FULL}-train"
    python reproduce/matched_ablation/train.py --case "$FULL" --arch "$ARCH" --seed 61 \
      "${OPTS[@]}" --device cuda
    echo "MATCHED_ABLATION_TRAINED $NAME"
    python reproduce/matched_ablation/test.py "reproduce/matched_ablation/test_scores_${NAME}.json" \
      --case "$FULL" --run "$NAME" --device cuda
    ;;
  so101)
    # As so101_ablation_train.sbatch: where `nrdlab hub pull so101` put its files. Each
    # MLPEncoder's FFN width is solved for the TokenEncoder it replaces (core 658, collision and
    # contact 499, in place of 512).
    export NRDLAB_CACHE=$WORK/Documents/nrdlab
    NAME=so101_3m_encoder_matched_s61
    python reproduce/so101_ablation/train.py --arch 3m --mlp encoder_matched --seed 61 --device cuda
    echo "MATCHED_ABLATION_TRAINED $NAME"
    python reproduce/so101_ablation/test.py "reproduce/so101_ablation/test_scores_${NAME}.json" \
      --run "$NAME" --device cuda
    ;;
esac
echo "MATCHED_ABLATION_DONE $NAME"
