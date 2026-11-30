"""Plan the tuning grid, choose the next cluster jobs, or draw the figures.

    uv run python -m src.tune mode=plan
    uv run python -m src.tune mode=analyze runs_root=outputs/runs \\
        study_dir=outputs/hyperparameter-tuning/completed-one-factor
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import hydra
from omegaconf import DictConfig

from src.tuning.analyze import analyze_study
from src.tuning.grid import load_plan, load_sweep, write_plan
from src.tuning.submit import MAX_CONCURRENT_JOBS, poll


def _text(path: Path) -> str:
    if not path.is_file():
        return ""
    return path.read_text()


@hydra.main(config_path="../configs", config_name="tune", version_base="1.3")
def main(cfg: DictConfig) -> None:
    mode = str(cfg.mode)
    study_dir = Path(cfg.study_dir)
    if mode == "plan":
        path = write_plan(load_sweep(str(cfg.sweep_config)), study_dir)
        print(path)
        return
    if mode == "next":
        if int(cfg.max_concurrent_jobs) != MAX_CONCURRENT_JOBS:
            raise ValueError("master-queuesave allows two jobs at a time")
        spec = load_sweep(str(cfg.sweep_config))
        write_plan(spec, study_dir)
        trials = load_plan(study_dir / "trials.csv")
        lines, result = poll(
            trials,
            _text(Path(cfg.jobs_file)),
            _text(Path(cfg.squeue_file)),
            _text(Path(cfg.sacct_file)),
            datetime.now().astimezone(),
            max_concurrent=MAX_CONCURRENT_JOBS,
            n_folds=int(spec["n_folds"]),
        )
        Path(cfg.actions_file).write_text("\n".join(lines) + "\n")
        Path(cfg.result_file).write_text(result + "\n")
        print(result)
        return
    if mode == "analyze":
        output = analyze_study(
            Path(cfg.runs_root), study_dir, str(cfg.eval_split), int(cfg.n_folds)
        )
        print(output)
        print((output / "summary.txt").read_text())
        return
    raise ValueError("mode must be plan, next, or analyze")


if __name__ == "__main__":
    main()
