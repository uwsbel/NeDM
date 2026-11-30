#!/bin/bash
# The 3M of the bouncing ball and of the pool on the Hub (uwsbel/NeDM, contact_nrd/arch_ablation),
# train + test in one job, one array task per model. This file is the two 3M tasks of NRDLab's
# reproduce/hpcfund/matched_ablation_train.sbatch, with their commands unchanged and the test of
# each run added after its training; it runs in an NRDLab checkout, as that script does.
#
# Rule: the 3T as released; the 3M with each trunk a residual MLP (2 blocks, width 256) whose
# hidden width is solved for the parameters of the transformer trunk it replaces
# (reproduce/matched_ablation/README.md). Training: the 3T's schedule (collision 30 000 updates,
# co-training 120 000), selected on the official score.
#
#   task  case    model   run            name on the Hub        parameters (3T)
#   0     ball    3M      ball_3m_s61    bouncing_ball_3m_s61   2 398 389  (2 397 853)
#   1     pool    3M      pool_3m_s61    pool_3m_s61            2 404 812  (2 404 916)
#
# The counts are those of the runs' score files. The other models of the Hub's folder are trained
# and tested by one_net_150k_train.sbatch (every 1T, the 1M of the ball, the pool and G1, the G1
# 3M), so101_ablation_train.sbatch (push-T's 3M) and one_mlp_linear_train.sbatch (push-T's 1M).
#
# Runs go to runs/ContactNRD-{Ball,Pool}/train-model-matched (reproduce/matched_ablation). Scores:
# reproduce/matched_ablation/test_scores_<run>.json.
#
# A task stops at the 4 h limit: submit this script again, unchanged, and every unfinished run
# continues from its last check; a finished run is not trained again and goes straight to its
# test. Repeat until every task's log ends with MATCHED_ABLATION_DONE. Submit from the repository
# root:
#
#   cd $WORK/Documents/NRDLab && sbatch reproduce/hpcfund/matched_ablation.sbatch
#
# Only one task:  sbatch --array=0 reproduce/hpcfund/matched_ablation.sbatch   (the ball)
#
#SBATCH -J matched-ablation
#SBATCH -o outputs/hpcfund_logs/%x.%A_%a.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 04:00:00
#SBATCH -p mi3001x
#SBATCH --array=0-1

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

CASES=(ball pool)
CASE=${CASES[${SLURM_ARRAY_TASK_ID:-0}]}
cd "$REPO"
echo "node: $(hostname -s)  job: $SLURM_JOB_ID  case: $CASE  arch: 3m  code: $(git log --oneline -1)"
if [ "$CASE" = ball ]; then
  FULL=bouncing_ball
  export NRDLAB_CACHE=$WORK/Documents/nrdlab/cache   # where bouncing_ball-train is
else
  FULL=pool
  export NRDLAB_CACHE=$WORK/Documents/nrdlab         # where pool-train, -test and -models are
fi
NAME=${CASE}_3m_s61
python -m nrdlab.cli.main hub pull contact-nrd --part "${FULL}-train"
python reproduce/matched_ablation/train.py --case "$FULL" --arch 3m --seed 61 --device cuda
echo "MATCHED_ABLATION_TRAINED $NAME"
python reproduce/matched_ablation/test.py "reproduce/matched_ablation/test_scores_${NAME}.json" \
  --case "$FULL" --run "$NAME" --device cuda
echo "MATCHED_ABLATION_DONE $NAME"
