#!/bin/bash
# Drip-feed the hyperparameter grid onto master-queuesave.
#
# Run this on selene, in a checkout of the commit that should be trained:
#   scripts/slurm/submit_tuning_grid.sh
#   scripts/slurm/submit_tuning_grid.sh --watch
#   scripts/slurm/submit_tuning_grid.sh --dry-run
#
# The script submits and queries SLURM. It does not train, download, or install.
# master-queuesave allows two jobs, including pending jobs and array tasks.
# Each array is one job because fold_ensemble_array.sbatch uses --array=0-1%1.
# Image-only and image-plus-metadata for one cell are submitted together, and
# only when both slots are free. A failed or missing job stops further cells.
# Delete that cell's line from jobs.tsv before submitting it again.

set -euo pipefail

WATCH=0
DRY=0
POLL_SECONDS="${POLL_SECONDS:-120}"
for arg in "$@"; do
    case "$arg" in
        --watch) WATCH=1 ;;
        --dry-run) DRY=1 ;;
        *)
            echo "Usage: scripts/slurm/submit_tuning_grid.sh [--watch] [--dry-run]" >&2
            exit 1
            ;;
    esac
done

REPO_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_DIR"
PROJECT_ROOT="/vol/miltank/projects/practical_wise2627/multimodal-uncertainty"
if [[ -z "${OUTPUT_ROOT:-}" ]]; then
    if [[ -d "${PROJECT_ROOT}/outputs" ]]; then
        OUTPUT_ROOT="${PROJECT_ROOT}/outputs"
    elif [[ -d "/vol/miltank/users/${USER}/outputs" ]]; then
        OUTPUT_ROOT="/vol/miltank/users/${USER}/outputs"
    else
        OUTPUT_ROOT="${REPO_DIR}/outputs"
    fi
fi
if [[ -z "${DATA_ROOT:-}" && -d "${PROJECT_ROOT}/data" ]]; then
    DATA_ROOT="${PROJECT_ROOT}/data"
fi
DATA_ROOT="${DATA_ROOT:-}"
export OUTPUT_ROOT DATA_ROOT
STUDY="${OUTPUT_ROOT}/hyperparameter-tuning"
mkdir -p "$STUDY" "${OUTPUT_ROOT}/slurm"
PYTHON="${REPO_DIR}/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: $PYTHON not found. On selene, wait for scripts/slurm/sync_env.sbatch." >&2
    exit 1
fi

if command -v flock >/dev/null 2>&1; then
    exec 9>"${STUDY}/submit.lock"
    if ! flock -n 9; then
        echo "Another submit_tuning_grid.sh holds ${STUDY}/submit.lock" >&2
        exit 1
    fi
else
    if ! mkdir "${STUDY}/submit.lockdir" 2>/dev/null; then
        echo "Another submit_tuning_grid.sh holds ${STUDY}/submit.lockdir" >&2
        exit 1
    fi
    trap 'rmdir "${STUDY}/submit.lockdir"' EXIT
fi

refresh_queue() {
    if [[ "$DRY" == 1 ]]; then
        : > "${STUDY}/squeue.txt"
        : > "${STUDY}/sacct.txt"
        return
    fi
    squeue -u "$USER" -h -o '%A|%T|%q' > "${STUDY}/squeue.txt"
    if [[ -s "${STUDY}/jobs.tsv" ]]; then
        local ids
        ids="$(cut -f2 "${STUDY}/jobs.tsv" | paste -sd, -)"
        sacct -j "$ids" -P -n --format=JobID,State > "${STUDY}/sacct.txt"
    else
        : > "${STUDY}/sacct.txt"
    fi
}

apply_actions() {
    local action f2 f3 f4 f5 f6 raw job_id
    local -a args
    while IFS=$'\t' read -r action f2 f3 f4 f5 f6; do
        [[ -z "${action:-}" ]] && continue
        case "$action" in
            status)
                echo "STATUS ${f2} ${f3} ${f4} ${f5}"
                ;;
            problem)
                echo "PROBLEM name=${f2} run=${f3} job=${f4} state=${f5} ${f6:-}" >&2
                ;;
            submit)
                if [[ "$DRY" == 1 ]]; then
                    echo "DRY-RUN sbatch --array=${ARRAY} --job-name=${f2} ${f4} output_root=${STUDY}"
                    continue
                fi
                # Overrides are space-separated Hydra pairs with no glob characters.
                # shellcheck disable=SC2206
                args=( $f4 )
                # deinosuchus returned EIO on the project filesystem on 2026-12-01.
                # Clear EXCLUDE_NODES to use every node again.
                exclude=( )
                if [[ -n "${EXCLUDE_NODES-deinosuchus}" ]]; then
                    exclude=( --exclude="${EXCLUDE_NODES-deinosuchus}" )
                fi
                raw="$(sbatch --parsable --array="${ARRAY}" --job-name="$f2" \
                    "${exclude[@]}" \
                    --output="${OUTPUT_ROOT}/slurm/%x-%A_%a.out" \
                    --error="${OUTPUT_ROOT}/slurm/%x-%A_%a.err" \
                    "${REPO_DIR}/scripts/slurm/fold_ensemble_array.sbatch" \
                    "${args[@]}" \
                    "output_root=${STUDY}")"
                job_id="${raw%%;*}"
                printf '%s\t%s\t%s\t%s\n' \
                    "$f3" "$job_id" "$f2" "$(date -Iseconds)" >> "${STUDY}/jobs.tsv"
                echo "Submitted ${job_id} ${f2} ${f3}"
                ;;
            *)
                echo "Unknown action: ${action}" >&2
                exit 1
                ;;
        esac
    done < "${STUDY}/next_actions.tsv"
}

while true; do
    refresh_queue
    "$PYTHON" -m src.tune mode=next "output_root=${OUTPUT_ROOT}"
    ARRAY="$(tr -d '[:space:]' < "${STUDY}/array_spec.txt")"
    if [[ -z "$ARRAY" ]]; then
        echo "Missing fold array in ${STUDY}/array_spec.txt" >&2
        exit 1
    fi
    apply_actions
    result="$(tr -d '[:space:]' < "${STUDY}/poll_result.txt")"
    case "$result" in
        done)
            echo "Grid finished."
            exit 0
            ;;
        failed)
            echo "A recorded job failed or disappeared. No further cells were submitted." >&2
            exit 1
            ;;
        submit|wait)
            if [[ "$WATCH" != 1 || "$DRY" == 1 ]]; then
                exit 0
            fi
            sleep "$POLL_SECONDS"
            ;;
        *)
            echo "Unexpected poll result: ${result}" >&2
            exit 1
            ;;
    esac
done
