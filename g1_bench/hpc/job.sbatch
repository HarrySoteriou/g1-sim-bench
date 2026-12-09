#!/usr/bin/env bash
# Run one command from a synced tree in the mjlab 1.6.1 environment and record provenance.
# Submit through hpc.sh. "@RUN_DIR@" in an argument becomes this job's run directory.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
set -euo pipefail
ROOT=${HPC_ROOT:?set HPC_ROOT (hpc.sh submit exports it)}
ENV=$ROOT/env/mjlab-1.6.1
RUN_DIR=$ROOT/runs/g1/$SLURM_JOB_ID
mkdir -p "$RUN_DIR"
export PATH=$ENV/venv/bin:$PATH PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export WARP_CACHE_PATH=$ROOT/cache/warp-mjlab WANDB_MODE=disabled
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 30 > "$RUN_DIR/gpu.csv" &
trap "kill $! 2>/dev/null || true; sacct -j $SLURM_JOB_ID -P --format=JobID,State,Elapsed,AllocTRES,NodeList > $RUN_DIR/sacct_at_exit.tsv || true" EXIT
{
  echo "source $(cat SOURCE_SHA) host $(hostname) start $(date -u +%FT%TZ)"
  echo "mjlab $(git -C "$ENV/src" rev-parse HEAD) uv.lock $(sha256sum < "$ENV/src/uv.lock")"
  printf 'command'; printf ' %q' "$@"; echo
  nvidia-smi
  python -c 'import importlib.metadata as m, torch, sys; print(sys.version)
print("torch cuda", torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_arch_list())
[print(d.name, d.version) for d in sorted(m.distributions(), key=lambda d: d.name.lower())]' || true
} > "$RUN_DIR/provenance.txt" 2>&1
"${@//@RUN_DIR@/$RUN_DIR}" 2>&1 | tee "$RUN_DIR/run.log"
