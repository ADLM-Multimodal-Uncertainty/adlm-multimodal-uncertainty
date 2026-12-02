# Remaining hyperparameter-tuning trainings

These pairs are the part of the 108-cell fold-0 search that was **not submitted**.
The search was stopped after 82 complete pairs so the finished cells could be analyzed.
`trials.yaml` in this folder is the list, with the Hydra overrides for both branches.

`hp31` (learning rate `3e-5`, class-weight power `1`, label smoothing `0.1`, batch `16`,
weight decay `0.1`) was already in the queue when the search was stopped. It is not in
`trials.yaml`.

Starting `scripts/slurm/submit_tuning_grid.sh --watch` again on selene submits these pairs
through the existing two-job queue. To train one pair by hand, pass one branch's overrides
to the array script:

```bash
sbatch --array=0 scripts/slurm/fold_ensemble_array.sbatch \
  <overrides from trials.yaml>
```

The overrides do not set `fold=`. The array task does. Run the command from the cluster
checkout after `git pull`, and keep results under the project `outputs/hyperparameter-tuning`
directory.
