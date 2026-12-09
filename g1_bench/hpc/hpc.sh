#!/usr/bin/env bash
# Run committed code on a Slurm GPU partition in the pinned mjlab 1.6.1 environment.
#
# Required environment: HPC_SSH (ssh host alias), HPC_ROOT (writable directory on the cluster),
# HPC_OUTBOX (local directory for fetched runs). Optional: HPC_ACCOUNT (sbatch -A),
# HPC_PARTITION (sbatch -p).
#
#   g1_bench/hpc/hpc.sh env                               # build the environment once, on the login node
#   g1_bench/hpc/hpc.sh sync [commit]                     # copy a commit's tracked files; prints its sha
#   g1_bench/hpc/hpc.sh submit <sha> [sbatch opts] -- <command...>   # prints the job id
#   g1_bench/hpc/hpc.sh fetch <jobid>...                  # results and last checkpoint, with SHA256SUMS
#   g1_bench/hpc/hpc.sh usage [since]                     # GPU-hours of this lane's jobs from sacct
set -euo pipefail
case ${1:-} in env|sync|submit|fetch|usage)
  SSH=${HPC_SSH:?set HPC_SSH to the ssh host alias of the cluster login node}
  ROOT=${HPC_ROOT:?set HPC_ROOT to a writable directory on the cluster}
esac
OUTBOX=${HPC_OUTBOX:-}
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
remote() { ssh -o BatchMode=yes -o ConnectTimeout=20 "$SSH" "$@"; }

case ${1:-} in
env)  # mjlab's own lockfile, its CUDA 12.8 torch extra (sm_120 capable) and Python 3.12.10.
  remote "set -e; mkdir -p $ROOT/env/mjlab-1.6.1 && cd $ROOT/env/mjlab-1.6.1
    test -d src || git clone -q --depth 1 -b v1.6.1 https://github.com/mujocolab/mjlab.git src
    cd src && UV_PYTHON_INSTALL_DIR=$ROOT/python UV_CACHE_DIR=$ROOT/cache/uv UV_PROJECT_ENVIRONMENT=../venv \
      ~/.local/bin/uv sync --frozen --extra cu128 --python 3.12.10 --link-mode copy
    git rev-parse HEAD && sha256sum uv.lock" ;;
sync)
  sha=$(git -C "$repo" rev-parse --verify "${2:-HEAD}^{commit}")
  git -C "$repo" archive "$sha" | remote "mkdir -p $ROOT/src/$sha && tar -x -C $ROOT/src/$sha && echo $sha > $ROOT/src/$sha/SOURCE_SHA"
  echo "$sha" ;;
submit)
  sha=${2:-}; shift 2; opts=()
  while (( $# )) && [[ $1 != -- ]]; do opts+=("$1"); shift; done
  [[ $sha =~ ^[0-9a-f]{40}$ && ${1:-} == -- && $# -ge 2 ]] || { echo "usage: submit <sha> [opts] -- <command>" >&2; exit 2; }
  shift
  remote "cd $ROOT/src/$sha && test -f SOURCE_SHA && mkdir -p $ROOT/runs/g1 && sbatch --parsable ${HPC_ACCOUNT:+-A $HPC_ACCOUNT} ${HPC_PARTITION:+-p $HPC_PARTITION} --export=ALL,HPC_ROOT=$ROOT \
    -J g1-bench -o $ROOT/runs/g1/%j.out ${opts[*]+$(printf '%q ' "${opts[@]}")} g1_bench/hpc/job.sbatch $(printf '%q ' "$@")" ;;
fetch)
  : "${OUTBOX:?set HPC_OUTBOX to a local directory for fetched runs}"
  shift
  for job; do
    [[ $job =~ ^[0-9]+$ ]] || { echo "numeric job id required" >&2; exit 2; }
    dir=$ROOT/runs/g1/$job
    state=$(remote "sacct -j $job -X -n -P --format=State")
    [[ $state =~ ^(COMPLETED|FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY) ]] || { echo "job $job is ${state:-unknown}" >&2; exit 2; }
    remote "sacct -j $job -P --format=JobID,JobName,Partition,NodeList,State,ExitCode,Start,End,Elapsed,AllocTRES > $dir/sacct.tsv; cp $dir.out $dir/slurm.out"
    rsync -a --exclude 'model_*.pt' "$SSH:$dir/" "$OUTBOX/$job/"
    # Keep only the final checkpoint of each training run.
    ckpts=$(remote "find $dir -name 'model_*.pt' -printf '%h\n' | sort -u | while read -r d; do ls -v \$d/model_*.pt | tail -1; done")
    for ckpt in $ckpts; do
      rsync -a "$SSH:$ckpt" "$OUTBOX/$job/${ckpt#"$dir/"}"
    done
    (cd "$OUTBOX/$job" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
    echo "$OUTBOX/$job"
  done ;;
usage)
  remote "sacct -X -n -P -S ${2:-2026-12-08} --name=g1-bench --format=JobID,State,ElapsedRaw,AllocTRES" | awk -F'|' '
    { g = match($4, /gres\/gpu=[0-9]+/) ? substr($4, RSTART + 9, RLENGTH - 9) : 0; h = $3 * g / 3600; t += h
      printf "%s\t%s\t%.3f GPU-h\n", $1, $2, h } END { printf "total\t\t%.3f GPU-h\n", t }' ;;
*) sed -n '2,12p' "$0"; exit 2 ;;
esac
