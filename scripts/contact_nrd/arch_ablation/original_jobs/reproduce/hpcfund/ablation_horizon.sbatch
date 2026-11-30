#!/bin/bash
# Error against open-loop horizon of the ablation's final models, one array task per case, into
# reproduce/matched_ablation/horizon_errors_<case>.json (reproduce/matched_ablation/horizon.py:
# free rollouts of every test episode from its first state, the scored body's errors at every
# model step). They replace the horizon_errors.json of the earlier releases, in their layout.
#
# Run after reproduce/hpcfund/one_net_150k_train.sbatch is done for every task: a model whose run
# is not finished stops its case's task ("no finished run named ...").
#
#   task  case     3T (released)   3M                   1T                              1M
#   0     ball     seeds 61, 62    ball_3m_s61          ball_1t_ffn_unified_150k_s61    ball_1m_unified_lin_150k_s61
#   1     pool     seeds 61, 62    pool_3m_s61          pool_1t_ffn_unified_150k_s61    pool_1m_unified_lin_150k_s61
#   2     push-T   seed 61         so101_3m_s61         so101_1t_ffn_unified_s61        so101_1m_unified_lin_s61
#   3     G1       seeds 61, 62    g1_3m_official_s61   g1_1t_ffn_unified_150k_s61      g1_1m_unified_lin_150k_s61
#
# Every 3M has residual MLP trunks at the 3T's parameter count and is selected on the official
# score; every 1T and 1M has 150 000 updates. Submit from the repository root:
#
#   cd $WORK/Documents/NRDLab && sbatch reproduce/hpcfund/ablation_horizon.sbatch
#
# Done when each task's log ends with ABLATION_HORIZON_DONE.
#
#SBATCH -J ablation-horizon
#SBATCH -o outputs/hpcfund_logs/%x.%A_%a.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 01:30:00
#SBATCH -p mi3001x
#SBATCH --array=0-3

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

case ${SLURM_ARRAY_TASK_ID:-0} in
  0)
    CASE=bouncing_ball
    export NRDLAB_CACHE=$WORK/Documents/nrdlab/cache
    MODELS=(3m_seed61=ball_3m_s61 1t_seed61=ball_1t_ffn_unified_150k_s61
            1m_seed61=ball_1m_unified_lin_150k_s61)
    ;;
  1)
    CASE=pool
    export NRDLAB_CACHE=$WORK/Documents/nrdlab
    MODELS=(3m_seed61=pool_3m_s61 1t_seed61=pool_1t_ffn_unified_150k_s61
            1m_seed61=pool_1m_unified_lin_150k_s61)
    ;;
  2)
    CASE=so101_push_t
    export NRDLAB_CACHE=$WORK/Documents/nrdlab
    MODELS=(3m=so101_3m_s61 1t=so101_1t_ffn_unified_s61 1m=so101_1m_unified_lin_s61)
    ;;
  3)
    CASE=g1_locomotion
    export NRDLAB_CACHE=$WORK/Documents/nrdlab/cache
    MODELS=(3m_seed61=g1_3m_official_s61 1t_seed61=g1_1t_ffn_unified_150k_s61
            1m_seed61=g1_1m_unified_lin_150k_s61)
    ;;
esac
cd "$REPO"
echo "node: $(hostname -s)  job: $SLURM_JOB_ID  case: $CASE  code: $(git log --oneline -1)"
ARGS=()
for m in "${MODELS[@]}"; do ARGS+=(--model "$m"); done
python reproduce/matched_ablation/horizon.py \
  "reproduce/matched_ablation/horizon_errors_${CASE}.json" --case "$CASE" "${ARGS[@]}" --device cuda
echo "ABLATION_HORIZON_DONE $CASE"
