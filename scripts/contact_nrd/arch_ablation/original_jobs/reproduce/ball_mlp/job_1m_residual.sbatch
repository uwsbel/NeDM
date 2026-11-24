#!/bin/bash
# Ball 1M with the size-matched ResidualMLP trunk (as G1, SO101, Go2 and the matched Pool), on one
# MI300X. The 3T core network alone, the 3T's co-training, seed 61; the trunk has the transformer's
# 793,344 parameters. Runs go to runs/ContactNRD-Ball/train-model-1m-residual/. From the repo root:
#   sbatch reproduce/ball_mlp/job_1m_residual.sbatch
# Resubmit the same command if it hits the 4 h limit: it resumes from checkpoints/state.pt.
#SBATCH -J ball-1m-residual
#SBATCH -p mi3001x
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -o outputs/hpcfund_logs/%x.%j.out
set -euo pipefail
REPO=${REPO:-$SLURM_SUBMIT_DIR}
PY=${PY:-$REPO/.venv/bin/python}
module purge
module load gnu12 rocm
cd "$REPO"
TORCH_STACK=${TORCH_STACK:-/share/sw/ai/pytorch/2.10.0}
export PYTHONPATH=$REPO/src:$TORCH_STACK${PYTHONPATH:+:$PYTHONPATH} PYTHONDONTWRITEBYTECODE=1
export ROCBLAS_TENSILE_LIBPATH=/opt/rocm-7.2.0/lib/rocblas/library
export HIPBLASLT_TENSILE_LIBPATH=/opt/rocm-7.2.0/lib/hipblaslt/library
# The Hub cache holding contact_nrd/bouncing_ball (not $WORK/Documents/nrdlab, which ~/.bashrc sets).
export NRDLAB_CACHE=$WORK/Documents/nrdlab/cache NRDLAB_DATA=$WORK/Documents/nrdlab/data
export OMP_NUM_THREADS=${SLURM_CPUS_ON_NODE:-8}
TRUNK=residual
echo "host $(hostname) job $SLURM_JOB_ID ball 1M, trunk $TRUNK"
$PY -c "import sys, torch; a = torch.randn(512, 512, device='cuda'); sys.exit(0 if torch.allclose((a @ a).cpu(), a.cpu() @ a.cpu(), rtol=1e-3, atol=1e-3) else 1)"
$PY reproduce/ball_mlp/train_1m.py --device cuda --trunk "$TRUNK"
