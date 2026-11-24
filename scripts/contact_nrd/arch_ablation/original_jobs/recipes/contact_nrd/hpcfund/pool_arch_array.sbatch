#!/bin/bash
# ContactNRD-Pool architecture ablations as ONE array submission: <jobid>_0 = 3Mlp, _1 = 1Mlp,
# _2 = 1Transformer. Each task: pull data (serialised by a lock, so only one task downloads and
# the rest just verify the cached files), train its variant at seed 61, then test it on the pool's
# test folder next to the released seed-61 3Transformer. The test output goes into that variant's
# own run folder (arch_compare.json + test.log), so the tasks never write the same file.
#
#   sbatch recipes/contact_nrd/hpcfund/pool_arch_array.sbatch
#   # a task that hit the 4 h cap resumes its run: resubmit just that index, e.g.
#   sbatch --array=1 recipes/contact_nrd/hpcfund/pool_arch_array.sbatch
#
# Logs: pool_arch.<jobid>_<index>.out. Each ends with POOL_ARCH_DONE <variant> <run folder>.
#SBATCH -J nrdlab-pool-arch
#SBATCH -p mi3001x
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH --array=0-2
#SBATCH -o pool_arch.%A_%a.out
set -euo pipefail
VARIANTS=(3Mlp 1Mlp 1Transformer)
VARIANT=${VARIANTS[${SLURM_ARRAY_TASK_ID:?submit with sbatch (array job)}]}
TASK=ContactNRD-Pool-$VARIANT
REPO=${REPO:-/work1/dannegrut/hwang2487/Documents/NRDLab}
module purge
module load gnu12 rocm/7.1.0 pytorch/2.10.0
PY=${PY:-$REPO/.venv/bin/python}
export NRDLAB_DATA=${NRDLAB_DATA:-$WORK/nrdlab-data}
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=$(nproc)
mkdir -p "$NRDLAB_DATA"
cd "$REPO"
echo "host $(hostname) job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} variant $VARIANT code $(git log --oneline -1) start $(date)"
$PY - <<'EOF'
import sys, torch
import nrdlab
print("torch", torch.__version__, "hip", torch.version.hip, "nrdlab from", nrdlab.__file__)
if not torch.version.hip or not torch.cuda.is_available():
    sys.exit("not a ROCm torch with a visible GPU")
a = torch.randn(512, 512, device="cuda")
ok = bool(torch.allclose((a @ a).cpu(), a.cpu() @ a.cpu(), rtol=1e-3, atol=1e-3))
print(torch.cuda.get_device_name(0), "float32 GEMM ok", ok)
sys.exit(0 if ok else 1)
EOF
NRDLAB="$PY -m nrdlab.cli.main"

# One task at a time through the pulls: the first downloads, the others wait and then only verify.
(
  flock -w 3600 9 || { echo "timed out waiting for the data lock"; exit 1; }
  echo "data lock held $(date)"
  for part in pool-train pool-test pool-models; do $NRDLAB hub pull contact-nrd --part $part; done
) 9>"$NRDLAB_DATA/.contact_nrd_pull.lock"
echo "data ready $(date)"

$NRDLAB train-model "$TASK" --device cuda --resume --name arch_s61
echo "$TASK trained $(date)"

RUN=$(ls -dt "$NRDLAB_DATA"/runs/"$TASK"/train-model/*/ 2>/dev/null | while read -r d; do
  [ -f "$d/DONE" ] && { echo "${d%/}"; break; }; done)
[ -n "$RUN" ] || { echo "no finished run of $TASK"; exit 1; }
echo "testing $RUN"
cd "$RUN" && $PY "$REPO/recipes/contact_nrd/run.py" --part arch --runs "$VARIANT=$RUN" | tee test.log
echo "POOL_ARCH_DONE $VARIANT $RUN"
