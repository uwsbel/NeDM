#!/bin/bash
# ContactNRD-Pool architecture ablations: 3Mlp, 1Mlp, 1Transformer (seed 61, the study's full Pool
# schedule) against the released seed-61 3Transformer. One variant per job, on one MI300X.
#
# Why mi3001x: the networks' trunks run in float32, and the site ROCm torch does float32 GEMMs
# wrong on the MI210 (see recipes/go2_crm/hpcfund); the job checks this first and refuses a bad
# GPU. mi3001x caps a job at 4 h, so chain copies: each one resumes the variant's unfinished run
# (train-model --resume; the run checkpoints at every check).
#
#   for v in 3Mlp 1Mlp 1Transformer; do
#     a=$(sbatch --parsable pool_arch.sbatch $v)
#     b=$(sbatch --parsable --dependency=afternotok:$a pool_arch.sbatch $v)
#     sbatch --dependency=afternotok:$b pool_arch.sbatch $v
#   done
#   # optional same-pipeline control: argument 3Transformer (trains ContactNRD-Pool itself)
#   # once all are done (logs end in POOL_ARCH_DONE), the comparison on the pool's test folder:
#   sbatch pool_arch.sbatch compare
#
# Needs: the repo's .venv (NRDLab's dependencies; its CUDA torch is shadowed by the site ROCm
# torch module) or another PY; NRDLAB_DATA (default $WORK/nrdlab-data), where the
# pool's training (pool-train) and test (pool-test, 0.97 GB) folders are pulled once.
#SBATCH -J nrdlab-pool-arch
#SBATCH -p mi3001x
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -o pool_arch.%x-%j.out
set -euo pipefail
VARIANT=${1:-${VARIANT:-}}
: "${VARIANT:?usage: sbatch pool_arch.sbatch 3Mlp|1Mlp|1Transformer|3Transformer|compare}"
REPO=${REPO:-/work1/dannegrut/hwang2487/Documents/NRDLab}
# The site ROCm torch (module pytorch/2.10.0, rocm 7.1) goes first on PYTHONPATH, so it shadows
# the CUDA torch in the repo's .venv; the venv supplies NRDLab's other dependencies.
module purge
module load gnu12 rocm/7.1.0 pytorch/2.10.0
PY=${PY:-$REPO/.venv/bin/python}
export NRDLAB_DATA=${NRDLAB_DATA:-$WORK/nrdlab-data}
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=$(nproc)
mkdir -p "$NRDLAB_DATA"
cd "$REPO"
echo "host $(hostname) job ${SLURM_JOB_ID:-} variant $VARIANT code $(git log --oneline -1) start $(date)"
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

if [ "$VARIANT" = compare ]; then
  $NRDLAB hub pull contact-nrd --part pool-test
  $NRDLAB hub pull contact-nrd --part pool-models
  latest() { ls -dt "$NRDLAB_DATA"/runs/"$1"/train-model/*/ 2>/dev/null | while read -r d; do
    [ -f "$d/DONE" ] && { echo "${d%/}"; break; }; done; }
  RUNS=""
  for v in 3Mlp 1Mlp 1Transformer; do
    r=$(latest "ContactNRD-Pool-$v"); [ -n "$r" ] || { echo "no finished run of $v"; exit 1; }
    RUNS="$RUNS${RUNS:+,}$v=$r"
  done
  r=$(latest ContactNRD-Pool) && [ -n "$r" ] && RUNS="$RUNS,3Transformer-retrained=$r" || true
  echo "comparing $RUNS"
  cd "$NRDLAB_DATA" && $PY "$REPO/recipes/contact_nrd/run.py" --part arch --case pool --runs "$RUNS"
  echo POOL_ARCH_DONE
  exit 0
fi

case "$VARIANT" in
  3Transformer) TASK=ContactNRD-Pool ;;
  3Mlp|1Mlp|1Transformer) TASK=ContactNRD-Pool-$VARIANT ;;
  *) echo "unknown VARIANT $VARIANT"; exit 1 ;;
esac
$NRDLAB hub pull contact-nrd --part pool-train
$NRDLAB train-model "$TASK" --device cuda --resume --name "arch_s61"
echo "$TASK done $(date)"
echo POOL_ARCH_DONE
