"""Decide which grid pairs can be submitted under the two-job queuesave cap.

`master-queuesave` allows two jobs, and a pending job counts. One array with
`--array=0-1%1` is one of those jobs. A failed or disappeared job stops the
queue instead of being submitted again.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta

from src.tuning.grid import BRANCH_ORDER, GridTrial

MAX_CONCURRENT_JOBS = 2
GRACE = timedelta(minutes=10)
BAD_PREFIXES = (
    "FAILED",
    "TIMEOUT",
    "OUT_OF_MEMORY",
    "CANCELLED",
    "NODE_FAIL",
    "DEADLINE",
    "PREEMPTED",
    "BOOT_FAIL",
)
ACTIVE = {"pending", "running"}


@dataclass(frozen=True)
class RecordedJob:
    run_group: str
    job_id: str
    job_name: str
    submitted_at: datetime


def parse_jobs(text: str) -> list[RecordedJob]:
    jobs = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        run_group, job_id, job_name, submitted_at = line.split("\t")
        jobs.append(
            RecordedJob(
                run_group=run_group,
                job_id=job_id,
                job_name=job_name,
                submitted_at=datetime.fromisoformat(submitted_at),
            )
        )
    return jobs


def parse_squeue(text: str) -> dict[str, str]:
    """Map a queuesave job id to RUNNING if any of its tasks are running."""
    states: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        job_id, state, qos = line.split("|")
        if qos != "master-queuesave":
            continue
        if state not in {"PENDING", "RUNNING"}:
            continue
        current = states.get(job_id)
        if state == "RUNNING" or current is None:
            states[job_id] = state
    return states


def parse_sacct(text: str) -> dict[str, dict[int, str]]:
    """Task index to state for each array job. Batch and extern steps are ignored."""
    tasks: dict[str, dict[int, str]] = defaultdict(dict)
    for line in text.splitlines():
        if not line.strip():
            continue
        job_id, state = line.split("|", 1)
        if "." in job_id or "_" not in job_id:
            continue
        parent, index = job_id.rsplit("_", 1)
        if not index.isdigit():
            continue
        tasks[parent][int(index)] = state
    return tasks


def _bad(state: str) -> bool:
    return state.startswith(BAD_PREFIXES)


def classify_job(
    job: RecordedJob,
    tasks: dict[int, str],
    queue_state: str | None,
    now: datetime,
    n_folds: int = 2,
) -> str:
    if any(_bad(state) for state in tasks.values()):
        return "failed"
    required = set(range(n_folds))
    if required <= tasks.keys() and all(tasks[index].startswith("COMPLETED") for index in required):
        return "completed"
    if any(state.startswith("RUNNING") for state in tasks.values()) or queue_state == "RUNNING":
        return "running"
    if queue_state == "PENDING" or any(state.startswith("PENDING") for state in tasks.values()):
        return "pending"
    if tasks:
        return "failed"
    if now - job.submitted_at <= GRACE:
        return "pending"
    return "missing"


def poll(
    trials: list[GridTrial],
    jobs_text: str,
    squeue_text: str,
    sacct_text: str,
    now: datetime,
    max_concurrent: int = MAX_CONCURRENT_JOBS,
    n_folds: int = 2,
) -> tuple[list[str], str]:
    """Return action lines and one of submit, wait, done, failed."""
    recorded = parse_jobs(jobs_text)
    known = {trial.run_group for trial in trials}
    queue = parse_squeue(squeue_text)
    tasks = parse_sacct(sacct_text)
    states: dict[str, str] = {}
    problems: list[str] = []
    active_ids = set(queue)
    for job in recorded:
        if job.run_group not in known:
            problems.append(
                "problem\t"
                f"{job.job_name}\t{job.run_group}\t{job.job_id}\tunknown\t"
                "jobs.tsv has a run group that is not in the current grid"
            )
            if job.job_id in queue:
                active_ids.add(job.job_id)
            continue
        state = classify_job(job, tasks.get(job.job_id, {}), queue.get(job.job_id), now, n_folds)
        states[job.run_group] = state
        if state in ACTIVE:
            active_ids.add(job.job_id)
        if state in {"failed", "missing"}:
            detail = "job is not in squeue or sacct" if state == "missing" else "see the slurm log"
            problems.append(
                f"problem\t{job.job_name}\t{job.run_group}\t{job.job_id}\t{state}\t{detail}"
            )
    pairs = _pairs(trials)
    completed_pairs = 0
    blocked_pairs = 0
    remaining_pairs = 0
    hold = bool(problems)
    to_submit: list[GridTrial] = []
    for pair in pairs:
        pair_states = [states.get(trial.run_group) for trial in pair]
        missing = [trial for trial in pair if trial.run_group not in states]
        if any(state in {"failed", "missing"} for state in pair_states):
            blocked_pairs += 1
            hold = True
            continue
        if pair_states and all(state == "completed" for state in pair_states):
            completed_pairs += 1
            continue
        if not missing and any(state in ACTIVE for state in pair_states):
            hold = True
            continue
        if len(missing) == len(pair):
            remaining_pairs += 1
        if hold or to_submit:
            continue
        slots = max_concurrent - len(active_ids)
        if len(missing) <= slots:
            to_submit = missing
        hold = True
    if completed_pairs == len(pairs) and not problems:
        result = "done"
    elif problems and not active_ids:
        result = "failed"
    elif to_submit:
        result = "submit"
    else:
        result = "wait"
    lines = [
        f"submit\t{trial.job_name}\t{trial.run_group}\t{trial.override_text}" for trial in to_submit
    ]
    lines.extend(problems)
    lines.append(
        "status\t"
        f"active={len(active_ids)}\t"
        f"completed_pairs={completed_pairs}\t"
        f"remaining_pairs={remaining_pairs}\t"
        f"blocked_pairs={blocked_pairs}"
    )
    return lines, result


def _pairs(trials: list[GridTrial]) -> list[list[GridTrial]]:
    grouped: dict[str, list[GridTrial]] = defaultdict(list)
    order: list[str] = []
    branch_rank = {name: rank for rank, name in enumerate(BRANCH_ORDER)}
    for trial in sorted(
        trials,
        key=lambda item: (item.distance_from_baseline, item.index, branch_rank[item.branch]),
    ):
        if trial.trial_id not in grouped:
            order.append(trial.trial_id)
        grouped[trial.trial_id].append(trial)
    pairs = []
    for trial_id in order:
        pair = grouped[trial_id]
        if len(pair) != len(BRANCH_ORDER):
            raise ValueError(f"{trial_id} does not have both branches")
        pairs.append(pair)
    return pairs
