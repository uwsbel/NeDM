#!/bin/bash
# The one-network models of Go2, G1 and SO101 retrained with the unified loss (the ball's
# option C, reproduce/ball_1t_fair/unified.py), train + test in one job. Six array tasks:
#
#   task  case   model  run name                  network (unchanged from the 3T-loss run)
#   0     go2    1T     go2_1t_unified_s8         reproduce/go2_1t_h8_fair's 1T
#   1     go2    1M     go2_1m_unified_s8         reproduce/go2_ablation's 1M
#   2     g1     1T     g1_1t_unified_s61         reproduce/g1_1t_fair's 1T (width 256)
#   3     g1     1M     g1_1m_orig_unified_s61    reproduce/g1_ablation's 1M, --budget original
#   4     so101  1T     so101_1t_unified_s61      reproduce/so101_ablation's 1T
#   5     so101  1M     so101_1m_unified_s61      reproduce/so101_ablation's 1M
#
# Only the loss changes: one one-step loss over all steps in one per-channel unit (half of each
# batch from contact steps), the rollout term in the same unit, no balancing. Data, network, seed,
# optimiser, update budget, checks and selection are those of each model's 3T-loss run.
#
# Each task trains, then scores its model the way its 3T-loss counterpart was scored:
#   go2    reproduce/go2_ablation/scores_<run>.json        (open-loop NRMSE at 1, 2, 10 s)
#   g1     reproduce/g1_1t_fair/test_scores_unified.json   (1T: motion score, with the released 3Ts)
#          reproduce/g1_ablation/test_scores_<run>.json    (1M: motion score)
#   so101  reproduce/so101_ablation/test_scores_<run>.json (motion score, position, path, angle)
#
# A task stops at the partition's 4 h limit: submit this script again, unchanged, and every
# unfinished run continues from its last check (every 10 000 updates); a finished run is not
# trained again and goes straight to its test. Repeat until every task's log ends with
# UNIFIED_1NET_DONE. Submit from the repository root:
#
#   cd $WORK/Documents/NRDLab && sbatch reproduce/hpcfund/unified_1net_train.sbatch
#
# Only some tasks:  sbatch --array=4,5 reproduce/hpcfund/unified_1net_train.sbatch   (SO101)
# Other settings:   sbatch --export=ALL,CF=0.3,RW=0 ...   (contact fraction, rollout weight)
#                   Runs are found by name, so finish or remove a run before changing these.
#
#SBATCH -J unified-1net
#SBATCH -o outputs/hpcfund_logs/%x.%A_%a.out
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -t 04:00:00
#SBATCH -p mi3001x
#SBATCH --array=0-5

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

#      task:  0      1      2      3      4      5
CASES=(go2    go2    g1     g1     so101  so101)
ARCHS=(1t     1m     1t     1m     1t     1m)
TASK=${SLURM_ARRAY_TASK_ID:-0}
CASE=${CASES[$TASK]} ARCH=${ARCHS[$TASK]}
LOSS=(--loss unified ${CF:+--contact-frac $CF} ${RW:+--rollout-weight $RW})

cd "$REPO"
echo "node: $(hostname -s)  job: $SLURM_JOB_ID  case: $CASE  arch: $ARCH  unified CF=${CF:-0.5} RW=${RW:-1}"
python -c "import sys, torch; a = torch.randn(512, 512, device='cuda'); sys.exit(0 if torch.allclose((a @ a).cpu(), a.cpu() @ a.cpu(), rtol=1e-3, atol=1e-3) else 1)"

case $CASE in
go2)
  export NRDLAB_CACHE=$WORK/Documents/nrdlab/cache
  NAME=go2_${ARCH}_unified_s8
  # Trains (or continues, or finds the finished run) and writes scores_<run>.json.
  python reproduce/go2_ablation/train.py --arch "$ARCH" --device cuda "${LOSS[@]}"
  ;;
g1)
  export NRDLAB_CACHE=$WORK/Documents/nrdlab/cache
  if [ "$ARCH" = 1t ]; then
    NAME=g1_1t_unified_s61
    RUNS=$NRDLAB_DATA/runs/ContactNRD-G1Locomotion/train-model-1t-unified
    finished() {  # the newest finished run, if any
      for run in $(ls -d "$RUNS"/*_"$NAME" 2>/dev/null | sort -r); do
        [ -f "$run/DONE" ] && { echo "$run"; return; }
      done
    }
    if [ -z "$(finished)" ]; then
      python reproduce/g1_1t_fair/train.py --seed 61 --device cuda "${LOSS[@]}"
    else
      echo "training already done: $(finished)"
    fi
    RUN=$(finished)
    [ -n "$RUN" ] || { echo "ABORT: no finished run"; exit 1; }
    echo "UNIFIED_1NET_TRAINED $NAME"
    python reproduce/g1_1t_fair/test.py "$RUN" reproduce/g1_1t_fair/test_scores_unified.json \
      --device cuda
  else
    NAME=g1_1m_orig_unified_s61
    python reproduce/g1_ablation/train.py --arch 1m --seed 61 --budget original --device cuda \
      "${LOSS[@]}"
    echo "UNIFIED_1NET_TRAINED $NAME"
    python reproduce/g1_ablation/test.py "reproduce/g1_ablation/test_scores_${NAME}.json" \
      --run "$NAME" --device cuda
  fi
  ;;
so101)
  # Where `nrdlab hub pull so101` and `... contact-nrd --part so101_push_t-test` put their files.
  export NRDLAB_CACHE=$WORK/Documents/nrdlab
  NAME=so101_${ARCH}_unified_s61
  python reproduce/so101_ablation/train.py --arch "$ARCH" --seed 61 --device cuda "${LOSS[@]}"
  echo "UNIFIED_1NET_TRAINED $NAME"
  python reproduce/so101_ablation/test.py "reproduce/so101_ablation/test_scores_${NAME}.json" \
    --run "$NAME" --device cuda
  ;;
esac
echo "UNIFIED_1NET_DONE $NAME"
