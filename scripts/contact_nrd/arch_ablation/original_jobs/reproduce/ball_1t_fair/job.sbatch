#!/bin/bash
# The ball's 1T (train.py), the matching 3T retrain, or the test of both, on one MI300X.
#
#   sbatch reproduce/ball_1t_fair/job.sbatch                         # 1T, full schedule
#   sbatch --export=ALL,MODE=core reproduce/ball_1t_fair/job.sbatch  # 1T with the 3T core network
#   sbatch --export=ALL,MODE=three reproduce/ball_1t_fair/job.sbatch # 3T retrain, seed 61
#   sbatch --export=ALL,MODE=eval,ONE_T=<run>/checkpoints/best.pt,CORE_T=<core run>/checkpoints/best.pt reproduce/ball_1t_fair/job.sbatch
#
# Why mi3001x: the site torch on the MI210s (devel, mi2101x) fails float32 matrix products
# (docs/faq.md; recipes/go2_crm/hpcfund/*.sbatch), and the 1T runs in float32. The partition caps a
# job at 4 h: if the 120 000-update co-training is not done, submit the same command again;
# train.py resumes the newest unfinished run from its checkpoints/state.pt.
#
# Set PY to the python of a venv with NRDLab's dependencies and the site's ROCm torch, and
# NRDLAB_DATA / NRDLAB_CACHE to where the contact NRD datasets and checkpoints are.
#SBATCH -J ball-1t-fair
#SBATCH -p mi3001x
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -o outputs/hpcfund_logs/%x.%j.out
set -euo pipefail
REPO=${REPO:-$SLURM_SUBMIT_DIR}
PY=${PY:-$REPO/.venv/bin/python}
MODE=${MODE:-one}
module purge
module load gnu12 rocm
cd "$REPO"
# torch (and numpy) come from the cluster's shared stack, 2.10.0 on ROCm 7.1.
TORCH_STACK=${TORCH_STACK:-/share/sw/ai/pytorch/2.10.0}
export PYTHONPATH=$REPO/src:$TORCH_STACK${PYTHONPATH:+:$PYTHONPATH} PYTHONDONTWRITEBYTECODE=1
# torch's first matrix multiply needs these on the single-GPU partitions (recipes/batch_render/hpcfund/env.sh).
export ROCBLAS_TENSILE_LIBPATH=/opt/rocm-7.2.0/lib/rocblas/library
export HIPBLASLT_TENSILE_LIBPATH=/opt/rocm-7.2.0/lib/hipblaslt/library
export OMP_NUM_THREADS=${SLURM_CPUS_ON_NODE:-8}
echo "host $(hostname) job $SLURM_JOB_ID mode $MODE"
$PY -c "import sys, torch; a = torch.randn(512, 512, device='cuda'); sys.exit(0 if torch.allclose((a @ a).cpu(), a.cpu() @ a.cpu(), rtol=1e-3, atol=1e-3) else 1)"

case $MODE in
  one)   $PY reproduce/ball_1t_fair/train.py --device cuda ;;
  core)  $PY reproduce/ball_1t_fair/train_core.py --device cuda ;;
  three) $PY -m nrdlab.cli.main train-model ContactNRD-Ball --device cuda --name ball_3t_s61 ;;
  eval)  $PY reproduce/ball_1t_fair/evaluate.py --device cuda ${ONE_T:+--one-t $ONE_T} ${CORE_T:+--core-t $CORE_T} \
           --three-t contact_nrd/bouncing_ball/seed61 ${THREE_T:+--three-t $THREE_T} \
           --out "outputs/hpcfund_logs/ball_1t_fair_eval_${SLURM_JOB_ID}.json" ;;
  *) echo "unknown MODE $MODE"; exit 2 ;;
esac
