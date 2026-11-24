#!/bin/bash
# Ball 3M (MLP trunks) on one MI300X:   sbatch reproduce/ball_mlp/job_3m.sbatch
# Size-matched ResidualMLP trunks:      sbatch --export=ALL,TRUNK=residual reproduce/ball_mlp/job_3m.sbatch
# Resubmit the same command if it hits the 4 h limit: it resumes from checkpoints/state.pt.
#SBATCH -J ball-3m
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
TRUNK=${TRUNK:-encoder}   # encoder | tokenmlp | residual (see mlp.py)
echo "host $(hostname) job $SLURM_JOB_ID ball 3M, trunk $TRUNK"
$PY -c "import sys, torch; a = torch.randn(512, 512, device='cuda'); sys.exit(0 if torch.allclose((a @ a).cpu(), a.cpu() @ a.cpu(), rtol=1e-3, atol=1e-3) else 1)"
$PY reproduce/ball_mlp/train_3m.py --device cuda --trunk "$TRUNK"
