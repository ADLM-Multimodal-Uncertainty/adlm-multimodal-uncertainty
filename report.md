# How we chose the training recipe

We compare image-only with image plus metadata. The claim we want is paired: at one shared recipe, did metadata change epistemic uncertainty? That recipe has to be fixed before we look at test uncertainty. This note is the path from the first runs to the recipe now stored in `configs/train/baseline.yaml`.

## 1. Earlier experiments

Seven settings, each trained as a five-member ensemble on both patient folds and both branches.

| Setting | What it changed |
| --- | --- |
| Baseline | Learning rate `1e-4`, weight decay `0.01`, class-weight power `1`, no label smoothing, batch `32`, geometric augmentation, plateau schedule |
| Flips | Augmentation |
| Crop | Augmentation |
| Mild color | Augmentation |
| Cosine | Learning-rate schedule |
| Learning rate `3e-5` | Optimizer |
| Class-weight power `0.5` | Loss weights |

Count: 7 settings × 2 branches × 2 folds × 5 seeds = **140 trainings**.

Augmentation and the cosine schedule did not beat the baseline on validation macro-F1, so those stayed fixed. Learning rate `3e-5` underfit. Power `0.5` raised accuracy and hurt macro-F1, especially on the rare classes. Those two factors were searched again in the grid, together with new levels.

## 2. Why the recipe is not chosen by epistemic uncertainty

Epistemic uncertainty here is ensemble disagreement. The settings that make members agree are often stronger regularization, less augmentation, or shorter training. Members can agree and still be wrong. The lowest-uncertainty run can be a worse model.

Picking each branch’s lowest-uncertainty setting and comparing those two numbers is not a test of metadata. The gap mixes metadata with a different recipe.

| Recipe | Image-only EU | Image + metadata EU | Paired difference |
| ------ | ------------: | ------------------: | ----------------: |
| A      | 0.30          | 0.10                | +0.20             |
| B      | 0.09          | 0.15                | −0.06             |

The same bias appears if we keep the recipe with the largest paired reduction. That cell is the most favorable one in the search. Even if the true difference were zero everywhere, the largest of many noisy estimates would still be positive. Reporting that maximum as “the” result cherry-picks the paper.

A count across recipes is a robustness summary, not a probability for a new recipe. If metadata raised uncertainty in 90 of 100 matched recipes and lowered it in 10, a general claim that fusion reduces uncertainty does not follow. Nearby cells share folds and images, so they are not 100 independent experiments. The headline is the one recipe that was locked without looking at test uncertainty. The grid shows whether that direction repeats.

So the rule is: choose one shared recipe on validation macro-F1, train both branches with it, and compute test uncertainty once. The score of a pair is the lower of the two branches, so a recipe has to work on both. It replaces the reference only if both branches gain more than 2 macro-F1 points. That margin is the fold-to-fold swing we had already seen on the ensemble baseline. Accuracy and negative log-likelihood are recorded and do not rank the pairs. We do not pick the pair with the largest uncertainty reduction.

## 3. The new grid

One model, fold 0 only. The same five factors on both branches. Augmentation, the plateau schedule, ResNet18, 30 epochs, and early stopping on validation loss stayed fixed.

| Factor | Levels |
| --- | --- |
| Learning rate | `3e-5`, `1e-4`, `3e-4` |
| Class-weight power | `0`, `0.5`, `1` |
| Label smoothing | `0`, `0.1` |
| Batch size | `16`, `32`, `64` |
| Weight decay | `0.01`, `0.1` |

3 × 3 × 2 × 3 × 2 = **108 combinations**. Each combination is two trainings, so the full grid would have been **216 trainings**.

We analyzed **82 combinations, 164 trainings**. The first successful job started at 23:39 on 30 November and the 164th finished at 23:34 on 1 December, about 24 hours of wall time, with two jobs running together. One cell was delayed by disk errors on `deinosuchus` and was rerun on another node. **25 combinations (50 trainings)** were not submitted. Their overrides are in `configs/sweep/remaining_hyperparameter_tuning/`. One more pair, `hp31`, is still waiting in the queue and is not part of the 82.

These runs are single models, so they have no epistemic uncertainty. That comparison waits until the chosen recipe is retrained as a five-member ensemble.

## 4. The recipe we kept

Every finished pair was scored by the lower branch’s fold-0 validation macro-F1.

| Recipe                                                                           | Image-only | Image + metadata | Lower branch |
| -------------------------------------------------------------------------------- | ---------: | ---------------: | -----------: |
| Old reference: lr `1e-4`, decay `0.01`, power `1`, smoothing `0`, batch `32`     | 62.11%     | 60.90%           | 60.90%       |
| lr `3e-4` only                                                                   | 65.02%     | 63.13%           | 63.13%       |
| **lr** `3e-4`**, decay** `0.1`**, power** `1`**, smoothing** `0`**, batch** `32` | **66.50%** | **64.04%**       | **64.04%**   |

Two pairs cleared the 2-point margin on both branches. The one above has the higher lower-branch score, and a better mean validation negative log-likelihood (0.900 versus 0.956 for the old reference). Learning rate `3e-4` alone also cleared the margin, but its lower branch is 63.13%.

The other factors stay at the old reference because changing them lowered the pair score. Class-weight power `0` and `0.5` drop both branches by a large amount and set melanoma and squamous-cell F1 to 0 on the one-factor slice. Label smoothing `0.1` and learning rate `3e-5` help one branch and hurt the other. Batch 16 hurts both. Batch 64 helps only the multimodal branch.

`configs/train/baseline.yaml` now uses learning rate `3e-4` and weight decay `0.1`. The sweep file still marks `1e-4` and `0.01` as the reference the grid was built around, so the search figures stay comparable.

## 5. What this does not say yet

Test epistemic uncertainty has not been computed for the new recipe. The next step is to retrain this recipe, and the old reference, as five-member ensembles, then read the paired test difference once. Until that number exists, the result of the search is a better validation macro-F1, not a claim that metadata reduced uncertainty.
