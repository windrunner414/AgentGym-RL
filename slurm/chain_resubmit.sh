#!/usr/bin/env bash
# Submit a chain of dependent EMPG sbatch jobs so training can extend past
# cs321m's 8h wall-time. Each link picks up the latest checkpoint via
# `trainer.resume_mode=auto`; for that to work the EXP_NAME must stay
# constant across submissions, so we lock it here.
#
# Usage:
#   bash slurm/chain_resubmit.sh empg_alfworld 4
#       → submit slurm/empg_alfworld.sbatch four times, each chained
#         after the previous via --dependency=afterany.

set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 <jobname> [num_links=3]" >&2
  echo "       jobname is the basename of slurm/<jobname>.sbatch" >&2
  exit 2
fi

JOB="$1"
LINKS="${2:-3}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SBATCH_FILE="${ROOT}/slurm/${JOB}.sbatch"
[[ -f "${SBATCH_FILE}" ]] || { echo "missing ${SBATCH_FILE}" >&2; exit 1; }

# Lock EXP_NAME so all links share a checkpoint dir.
EXP_NAME="${EXP_NAME:-${JOB}_$(date -u +%Y%m%d_%H%M%S)}"
echo "Chaining ${LINKS}×${JOB}.sbatch under EXP_NAME=${EXP_NAME}"

prev=""
for i in $(seq 1 "${LINKS}"); do
  if [[ -z "${prev}" ]]; then
    jid=$(sbatch --parsable --export=ALL,EXP_NAME="${EXP_NAME}" "${SBATCH_FILE}")
  else
    jid=$(sbatch --parsable --dependency=afterany:"${prev}" \
                 --export=ALL,EXP_NAME="${EXP_NAME}" "${SBATCH_FILE}")
  fi
  echo "  link ${i}: jobid=${jid}  (deps: ${prev:-none})"
  prev="${jid}"
done
