#!/bin/bash
# The architecture ablations of one contact-NRD case, in one job: 3Mlp, 1Mlp and 1Transformer
# (seed 61, the study's schedule), trained side by side on one MI300X, then next to the released
# 3Transformer checkpoints (seeds 61 and 62; not retrained) on the case's test folder
# (run.py --part arch).
#
# mi3001x caps a job at 4 h, so chain copies: each copy resumes the unfinished runs
# (train-model --resume; a run checkpoints at every check) and skips the finished ones; the
# comparison runs once all three are done, and the log then ends in ARCH_DONE <case>.
#
#   a=$(sbatch --parsable arch_case.sbatch bouncing_ball)   # likewise so101_push_t, g1_locomotion
#   b=$(sbatch --parsable --dependency=afternotok:$a arch_case.sbatch bouncing_ball)
#   sbatch --dependency=afternotok:$b arch_case.sbatch bouncing_ball
#
# Why MI300X: the networks' trunks run in float32, and the site ROCm torch does float32 GEMMs
# wrong on the MI210 (see recipes/go2_crm/hpcfund); the job checks this first.
# Needs: the repo's .venv (its CUDA torch is shadowed by the site ROCm torch module) or another
# PY; NRDLAB_DATA (default $WORK/nrdlab-data), where the case's training and test folders are
# pulled once (G1's are 19 and 2 GB). Runs are found as pool_arch.sbatch left them, so
# `arch_case.sbatch pool` goes straight to the comparison.
#SBATCH -J nrdlab-arch
#SBATCH -p mi3001x
#SBATCH -N 1
#SBATCH -n 3
#SBATCH -c 5
#SBATCH -t 04:00:00
#SBATCH -o arch_case.%x-%j.out
set -euo pipefail
CASE=${1:?usage: sbatch arch_case.sbatch bouncing_ball|so101_push_t|g1_locomotion|pool}
REPO=${REPO:-/work1/dannegrut/hwang2487/Documents/NRDLab}

module purge
module load gnu12 rocm/7.1.0 pytorch/2.10.0
PY=${PY:-$REPO/.venv/bin/python}
export NRDLAB_DATA=${NRDLAB_DATA:-$WORK/nrdlab-data}
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
NRDLAB="$PY -m nrdlab.cli.main"
mkdir -p "$NRDLAB_DATA"
cd "$REPO"
echo "host $(hostname) job $SLURM_JOB_ID case $CASE code $(git log --oneline -1) start $(date)"
$PY - <<'EOF'
import sys, torch
print("torch", torch.__version__, "hip", torch.version.hip)
if not torch.version.hip or not torch.cuda.is_available():
    sys.exit("not a ROCm torch with a visible GPU")
a = torch.randn(512, 512, device="cuda")
ok = bool(torch.allclose((a @ a).cpu(), a.cpu() @ a.cpu(), rtol=1e-3, atol=1e-3))
print(torch.cuda.get_device_name(0), "float32 GEMM ok", ok)
sys.exit(0 if ok else 1)
EOF

plan() {  # one line per ablation: variant, task, newest finished run folder (or -)
  $PY - "$CASE" <<'EOF'
import sys

from nrdlab.tasks.contact_nrd import ARCH_TASKS
from nrdlab.utils.runs import latest_run

for (case, variant), task in ARCH_TASKS.items():
    if case == sys.argv[1]:
        run = latest_run(task, "train-model", done=True)
        print(variant, task, run.root if run else "-")
EOF
}

PLAN=$(plan)
if grep -q ' -$' <<<"$PLAN"; then
  $NRDLAB hub pull contact-nrd --part "$CASE-train"
  # The index is made on first use, unlocked: make it once before the runs share it.
  $PY -c "from nrdlab.data.corpora import released_contact_nrd; released_contact_nrd('$CASE')"
  while read -r v task run; do
    [ "$run" = - ] || continue
    srun -n 1 --exact -o "arch_case.$SLURM_JOB_ID.$CASE.$v.log" \
      $NRDLAB train-model "$task" --device cuda --resume --name arch_s61 </dev/null &
  done <<<"$PLAN"
  wait
  PLAN=$(plan)
fi

RUNS=""
while read -r v task run; do
  [ "$run" != - ] || { echo "$v not finished: submit again to resume"; exit 1; }
  RUNS="$RUNS${RUNS:+,}$v=$run"
done <<<"$PLAN"
mkdir -p "$NRDLAB_DATA/arch_compare" && cd "$NRDLAB_DATA/arch_compare"
$PY "$REPO/recipes/contact_nrd/run.py" --part arch --case "$CASE" --runs "$RUNS"
echo "ARCH_DONE $CASE $(date)"
