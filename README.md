# polynomial_cl_core

A small NumPy-only research instrument for one hypothesis:

> Incremental polynomial feature expansion, combined with appropriate knowledge-preservation mechanisms (replay, per-coefficient update rules), can improve a model's ability to learn **new classes** while retaining what it already knows.

The project is a continual-learning study first and a machine-learning library second. It does **not** assume the answer is yes. Every mechanism (zero-initialised expansion, per-feature and per-degree learning rates including zero rates that freeze a group, replay, the relaxed null-space update) can be switched on and off independently, and every score, coefficient and prediction change is recorded.

> This project studies _explicit_ polynomial feature expansion, which is related to polynomial kernels. It does not implement an implicit-kernel SVM.

## Research map

| | setting | question | where |
| --- | --- | --- | --- |
| **primary** | **class-incremental learning (CIL)**: ten classes arrive in five two-class experiences, one softmax head | Does expansion (with replay and update rules) let new classes arrive without erasing old ones? | `src/polynomial_cl/continual/`, `experiments/class_incremental.py`, `experiments/rate_selection.py`, notebook 02 Part I |
| CIL protocol check | ten Gaussian classes on a ring | Do replay, class masking, accuracy matrices and forgetting behave as specified? The ring is linearly solvable, so it **cannot** reward extra capacity | same |
| CIL capacity test | Split MNIST under a fixed 16-D random projection | Does polynomial capacity help on image inputs? | same |
| supporting | binary sinusoid, spatially shifting input distribution | Nonlinear representation and capacity under distribution shift. This is **not** class-incremental learning: the label set never changes | `src/polynomial_cl/binary/` (experiences, replay, sequential loop), `models/binary.py`, `training/binary.py`, `experiments/synthetic_degree_ablation.py`, notebook 02 Part II |

Class-incremental learning and sequential binary classification under a shifting input distribution are different settings, and results from one must not be presented as results for the other. Conventional joint training (notebook 01) is only a reference point: it sees all data at once, so it has no sequence of experiences and no forgetting.

This README describes the structure, protocols and commands. It records no measured results or research conclusions, with two kinds of exception: the degree-control section quotes figures from earlier executions, labelled historical (they come from an earlier API generation and were not regenerated), and "Cost of a run" quotes timings from a reference environment. Results are produced by running the notebooks and experiment scripts and are reviewed in a separate research-results change. This README is the project's only documentation file.

## Update methods and earlier names

The class-incremental code (`polynomial_cl.continual`) has exactly two update methods, `METHODS = ("ordinary", "relaxed")`. They are chosen with `method=` in Python and with `--experiment methods` or `--methods` on the command line.

ER-MLP (below) is a different _model_, not a third update method: `METHODS`, the study configurations and the schema-2.0 `method` group are unchanged by it.

| method | step | notes |
| --- | --- | --- |
| `ordinary` | the rate-weighted gradient step `D G` (`stable_cl.ordinary_step`) | every coefficient moves; takes no `beta` |
| `relaxed` | `D^(1/2) [P + beta (I - P)] D^(1/2) G` (`stable_cl.relaxed_step`) | `P` projects onto the null space of the design matrix of a few stored reference inputs per old class; `beta` in [0, 1], default 0; `beta = 1` is the ordinary step |

Whether the stored examples of old classes are added to the training set is **not** a method but the protocol option `replay` (`replay=True` by default; `replay=False` or `--no-replay` turns it off). It applies to both methods.

```python
from polynomial_cl.continual import make_feature_data, make_task_plan, run_condition

data = make_feature_data(train_x, train_y, test_x, test_y)
# task plan for seed 0 with 200 stored examples per class
tasks, memory = make_task_plan(data.train_y, 0, 200)
ordinary = run_condition("expanding", data, tasks, memory, seed=0)
# relaxed update with the default beta = 0
relaxed = run_condition("expanding", data, tasks, memory, seed=0, method="relaxed")
no_replay = run_condition("expanding", data, tasks, memory, seed=0, replay=False)
```

**Earlier names (historical, not supported).** Before the C4 migration the class-incremental code offered six strategies. Their names are rejected by the current API (`ValueError`) and by the command-line tools (a usage error). The mapping, for reading old results and old notes:

| earlier name | current equivalent |
| --- | --- |
| `ordinary` | `method="ordinary"` |
| `ordinary_no_replay` | `method="ordinary", replay=False` |
| `strategy_b` | `method="relaxed", beta=0.0` |
| `small_old_lr`, `frozen_old`, `strategy_b_new` | removed, no equivalent |

Result files written under the earlier vocabulary have a `strategy` field instead of `method`. `load_study_cells` rejects them. `load_legacy_study_cells` reads them unchanged and marks the study `"api_generation": "legacy"`, and the analysis helpers refuse to mix a legacy study with current results. Current records carry `"api_generation": "current"`. The code of the earlier API generation is kept in the git history (tag `legacy-strategies`).

The **binary** module has its own presets with similar names; they are a separate interface and are described under "Supporting experiment: binary sinusoid".

## Architecture

Binary learning and class-incremental learning are different tasks, but they share one polynomial foundation:

```text
                 polynomial_cl.features              monomial_exponents: prefix-stable order of the
                         |                           monomials; append_zero_coefficients: zero-initialised
                         |                           expansion; validate_degree
           +-------------+--------------+
           |                            |
  models/binary.py             models/multiclass.py
  one score, sigmoid, 0/1      softmax head, logits, argmax over the
  labels; raw 2-D monomials    classes in play; scaled 16-D monomials
           |                            |
  training/binary.py           training/multiclass.py
           |                            |
  binary/  sequential binary   continual/  class-incremental learning
  learning under spatial shift (Split MNIST, ordinary and relaxed updates)
```

- **Shared foundation.** Both models enumerate monomials in the same order, so the features of degree _d_ are a prefix of those of degree _d_ + 1. A model grows by appending zero coefficients, which leaves every existing output unchanged. This expansion invariant is tested on actual outputs for both model types (`tests/test_features.py`, `tests/test_multiclass_model.py`, `tests/test_binary_expansion.py`).
- **Update mathematics.** The ordinary and relaxed steps and the null-space basis are computed by the `stable_cl` package, pinned to one commit in `pyproject.toml`. Both trainers (`training/multiclass.py`, `training/binary.py`) call it, and `continual/strategies.py` only chooses the reference inputs and builds their design matrix. The source in `src/` has no second copy of that mathematics; the tests keep reference copies of the former code for their equivalence checks.
- **Binary versus multiclass.** The two models have different outputs, losses and prediction rules and share no trainer or base class. The binary model is a logistic regression on one score; the multiclass model is a softmax head whose prediction only considers the classes introduced so far.
- **Multiclass and class-incremental learning.** `polynomial_cl.continual` uses the multiclass model and its trainer and never imports binary code (enforced by `tests/test_architecture.py`). The experience sequence, replay memory, update methods and per-degree learning rates are class-incremental concerns and live there, not in the generic data or model modules.
- **Synthetic target interface.** `polynomial_cl.data.make_synthetic_dataset(target_function=..., n_samples=..., seed=..., kind=...)` takes the target geometry as an argument. `sinusoidal_target` (`y = 1 iff x2 > 0.5 sin(3 x1)`) is the default everywhere; `circular_target` (a circle of radius 0.7 at the origin) and `make_circular_target(center, radius)` give a different geometry with the same labels convention. A target only says how labels are generated; how experiences are cut from the data belongs to the experiment (`polynomial_cl.binary` cuts vertical strips).
- **Notebooks.** `notebooks/01_joint_training.ipynb` is the non-continual reference (targets, degree, training budget, Split MNIST joint training). `notebooks/02_continual_learning.ipynb` is the continual-learning study (protocol, expansion invariant, capacity, sampling and replay, the ordinary and relaxed update methods, per-degree learning rates, degree control, Split MNIST across seeds). Each section starts from a research question and states what the executed cells do and do not show.

## Setup

Only Python, NumPy, Matplotlib and Jupyter are used (no PyTorch / TensorFlow / scikit-learn / pretrained models). CPU only.

```bash
cd polynomial_cl_core
python -m venv .venv && source .venv/bin/activate     # optional
pip install -e ".[dev]"                                # numpy, matplotlib, stable-continual-learning (pinned git commit) + pytest, jupyter, nbformat, nbconvert
python -m pytest                                       # fast test suite (about a minute or two)
python -m pytest -m slow                               # executes both notebooks in a clean kernel (minutes)
jupyter lab notebooks/                                 # or: jupyter notebook
```

Notebooks are committed without outputs (small diffs); run them to regenerate every figure and table. To re-execute them headlessly:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```

The notebooks call package code only and run their own experiments (reduced where the full study is expensive); they never read result files from `results/`. Notebook 01 is the joint-training reference (synthetic sinusoid and circle targets, degree and training budget, Split MNIST joint training). Notebook 02 is the continual-learning notebook (its configuration cell sets `sampling` explicitly to `class_balanced`, the library default; `shuffled`, the protocol of the earlier experiments, appears only as the explicit contrast in I.4 and in the I.7 transfer check): Part I is class-incremental learning (protocol, expansion invariant, capacity, sampling and replay, the ordinary and relaxed update methods, per-degree learning rates, degree control, stability across seeds) and Part II is the separate binary sequential experiment. The Split MNIST cells of both notebooks are skipped, with a message, when `data/mnist` is absent; the command-line tool downloads the archives (see below). Both notebooks fall back to `../src` if `polynomial_cl` itself is not installed; its dependency `stable-continual-learning` must be installed in either case (`pip install -e ".[dev]"` installs both). The _Observed_ blocks in the notebooks are text recorded from earlier executions; the cells do not generate them.

## Primary research: class-incremental learning

### Protocol

Ten classes arrive in five experiences of two classes each (`TASK_ORDER`). One ten-output softmax head is trained on the current experience plus a fixed per-class replay memory (`replay=True`, the default; see "Update methods and earlier names"). During training **and** evaluation only the classes introduced so far compete, so the output weights of future classes are never trained. After each experience the model is evaluated on every experience seen so far, which fills a lower-triangular accuracy matrix; forgetting of an experience is the best accuracy it ever had minus its final accuracy, averaged over experiences 1-4 (the last has no later evaluation). Forgetting is computed by `polynomial_cl.metrics.forgetting`, the same function the binary experiment uses.

Three conditions share task order, replay indices, seed, optimiser and number of epochs, and differ only in polynomial degree:

| condition | degrees over the five experiences | what comparing it tells you |
| --- | --- | --- |
| `fixed_linear` | 1, 1, 1, 1, 1 | baseline: no added capacity |
| `expanding` | 1, 2, 3, 3, 3 (new coefficients start at zero; logit change asserted below 1e-5) | `expanding` vs `fixed_linear`: value of capacity |
| `fixed_capacity` | 3, 3, 3, 3, 3 | `expanding` vs `fixed_capacity`: value of adding capacity gradually |

MNIST images are normalised and mapped to 16 dimensions by a fixed random orthonormal projection (never fitted to data) before the explicit polynomial map (17, 153, 969 features at degrees 1, 2, 3). Each degree group is divided by the square root of its size so that high-degree monomials do not dominate merely by being numerous.

```bash
python experiments/class_incremental.py --dataset synthetic_2d --output results/synthetic_2d.json
python experiments/class_incremental.py --dataset split_mnist  --output results/split_mnist.json   # downloads MNIST to data/mnist
python experiments/class_incremental.py --dataset split_mnist --sampling shuffled --output results/split_mnist_shuffled.json   # the earlier (shuffled) protocol
```

### Cost of a run: diagnostics are opt-in, and timings

A class-incremental run does two kinds of work. The _learning_ work is the task plan, replay, mini-batch updates and the accuracy matrix after every experience. The _observing_ work only measures what happened: the two full training-set loss passes per experience, the per-degree-group statistics (`degree_diagnostics`), the old-class logit, flip and takeover indicators, and the null-space rank bookkeeping. On Split MNIST the observing work is roughly half of a run's time, so it is **off by default** everywhere and has to be asked for:

```python
run = run_condition(
    "expanding", data, tasks, memory, seed=0
)  # accuracy and forgetting only
run = run_condition(
    "expanding", data, tasks, memory, seed=0, diagnostics=True
)  # also the observation
run = run_comparison(data, seeds, diagnostics=True)  # the same for all three conditions
```

```bash
python experiments/class_incremental.py --dataset split_mnist --output results/split_mnist.json
python experiments/class_incremental.py --dataset split_mnist --diagnostics --output results/split_mnist_diagnostics.json
```

The same `diagnostics=` argument exists on `run_strategy_comparison`, `run_sampling_comparison`, `run_per_degree_study` (passed on to every selection and test run), `select_rate_vectors`, `evaluate_vectors` and `run_epoch_robustness`, and the same `--diagnostics` flag on `class_incremental.py` and `per_degree_lr.py`. `rate_selection.py` reads only accuracy and forgetting, so it has no such flag. The flag is stored in each run (`"diagnostics"`) and in the protocol of a result file.

`diagnostics=True` only observes. The task plan, replay, sampling, update rule, number of updates and evaluation are the same either way, so the accuracy matrix, per-class matrix, forgetting and `sampling_by_task` are bit-for-bit identical; `tests/test_lean_mode.py` checks this for every condition and update rule. A run without diagnostics also does none of the observation work, not even building the stacked training set that the loss passes read. The observation fields (`degree_diagnostics`, `reference_diagnostics_by_task`, `train_loss_by_task`, `l1_update_by_task`, `n_trainable_by_task`, `null_dim_*`, `old_*_by_task`, `ref_logit_change_by_task`, `mean_old_logit_change`, `mean_old_flip_fraction`, `mean_old_takeover_fraction` and `mean_loss_reduction`) are **absent** from such a record rather than `None`, so reading one fails loudly instead of feeding a `NaN` into a summary. Summaries (`run_strategy_comparison`, `run_sampling_comparison`, `vector_summary`, `study_rows`) cover the diagnostic metrics only for runs that recorded them. The helpers that need diagnostics (`old_class_rows`, `strategy_diagnostic_rows`, `degree_group_rows`, `plot_cil_takeover_flips`, `mean_degree_diagnostic`) raise a clear `ValueError` for a run made without them. Records written before the flag existed count as full records.

To see where time goes, pass a dict as `timings`; it is filled in place (the record itself stays deterministic):

```python
timings = {}
run_condition("expanding", data, tasks, memory, seed=0, timings=timings)
# {'training_seconds': ..., 'evaluation_seconds': ..., 'diagnostics_seconds': ...,
#  'other_seconds': ..., 'total_seconds': ...}
```

`total_seconds` covers the whole call from just after argument validation until the record is complete, and is the sum of the other four. `diagnostics_seconds` is all observation work (including the stacked training set when only the loss passes need it) and is exactly `0.0` without diagnostics; `other_seconds` is everything else, such as allocation, forgetting and building the record. Timings are never part of the record.

The polynomial design matrix (969 columns for 16 variables at degree 3) is built once per dataset by `make_feature_data`. `scaled_polynomial_features` computes each variable's powers once per chunk and forms every monomial as a product of gathered columns, instead of materialising a `(rows, 969, 16)` array. The result is bit-for-bit the previous one (it still uses the same `np.power` float32 loop, which is why even `x ** 1` is not replaced by `x`), and on the 60 000-row Split MNIST training set construction dropped from about 17 s to well under a second in the reference environment. The work is memory-bound (`np.power` itself is a small part), so the default chunk of 256 rows keeps the temporaries in cache; the result does not depend on the chunk size.

### Why old-class accuracy drops: takeover versus flips

Two different mechanisms lower the accuracy on old classes, and the accuracy matrix alone cannot separate them. A record made with diagnostics (`diagnostics=True`, `--diagnostics`) carries both:

- `old_takeover_fraction_by_task`: after training, **all** classes seen so far compete (as in the accuracy matrix) and a **new** class wins an old-class test input. This can happen although the old logits barely move.
- `old_flip_fraction_by_task`: only old classes compete, and the prediction changes between two old classes. This measures how much the old decision function itself moved.

`old_logit_change_by_task` is the largest change of any old-class logit on old-class test inputs. Large takeover with small flips points to a stability-plasticity imbalance between old and new classes; large flips point to damage to the old function.

### Update methods and replay (`--experiment methods`, `expanding` schedule)

`--experiment methods` runs `ordinary` and `relaxed` on the `expanding` schedule (the default `--experiment conditions` compares the three degree schedules with the ordinary method). `relaxed` projects every gradient onto the null space of the design matrix at `--n-ref-per-class` stored inputs per old class (the first stored replay examples, default 3), in the rate-scaled coordinates, so the logits at those inputs cannot change to first order when `--beta` is 0 (the default); `--beta` in [0, 1] relaxes the constraint and `--beta 1` is the ordinary update. Experience 1 has no old classes and is unrestricted. `--beta` and `--no-replay` apply to `--experiment methods` only; `--no-replay` leaves the stored examples out of the training set for both methods (the relaxed method still takes its reference inputs from the stored memory).

```bash
python experiments/class_incremental.py --dataset split_mnist --experiment methods --diagnostics --output results/split_mnist_methods.json
python experiments/class_incremental.py --dataset split_mnist --experiment methods --n-ref-per-class 10 --diagnostics --output results/split_mnist_relaxed_ref10.json
python experiments/class_incremental.py --dataset split_mnist --experiment methods --beta 0.5 --output results/split_mnist_relaxed_beta05.json
python experiments/class_incremental.py --dataset split_mnist --experiment methods --no-replay --output results/split_mnist_no_replay.json
```

With diagnostics on, every record carries learning indicators that exist for both methods: training loss before and after each experience, L1 size of the update, number of trainable coefficients, and the old-class change, flip and takeover diagnostics above. `null_dim` exists only for the relaxed method and is a constraint diagnostic, not a general learning indicator: it is the dimension of the allowed update space, with one basis shared by every output column (so `null_dim_new_class_columns` repeats it). `n_trainable` counts the directions that can actually move after the learning-rate vector is applied (zero-rate groups excluded).

### Per-feature learning rates and validated rate selection

`--feature-power p` gives feature i the step size `lr * (max_rms / rms_i) ** p` (p = 0: one shared rate; p = 1: diagonal preconditioning). `--validation-fraction 0.1` evaluates on a held-out part of the training data instead of the test set. `experiments/rate_selection.py` sweeps `(p, lr)` on that split, picks the best cell for each condition (or method, with `--experiment methods`) by validation accuracy only, and then reports the test result for the selected cells:

```bash
python -u experiments/rate_selection.py --dataset split_mnist --output results/rate_selection_conditions.json   # minutes
python -u experiments/rate_selection.py --dataset split_mnist --experiment methods --output results/rate_selection_methods.json
```

The seeds used for selection (`--select-seeds`, default 0 1) and for the reported test result (`--test-seeds`, default 2-6) must be disjoint: the script refuses overlapping sets, because otherwise the same stochastic runs would both choose the rates and be reported as the test estimate. Check where each selected cell lies in the grid: a selection on the boundary (`--powers`, `--lrs`) means the optimum may be outside it; widen the grid and rerun.

### Sampling policy and per-degree learning rates

Two further mechanisms are available for both update methods (`polynomial_cl.continual`).

**Sampling policy** (`sampling="class_balanced"` or `"shuffled"`; the default is `polynomial_cl.continual.sampling.DEFAULT_SAMPLING`, `class_balanced`, and the command-line tools take `--sampling`). `shuffled` is the behaviour of the earlier experiments: current and replay examples are shuffled together, so in the last experience a new class contributes about 5,900 examples per class against 200 stored for an old class. Pass `sampling="shuffled"` or `--sampling shuffled` to reproduce those runs; notebook 02 runs class-balanced throughout and uses `shuffled` only where it contrasts the two policies. The default was set from the paired comparison of `--experiment sampling` below (same seeds, methods, rates and replay memory), and the joint-training reference is unaffected (it has no replay). `class_balanced` builds every batch with (almost) equal numbers of every class seen so far; each class is read through its own shuffled cycle, a class with fewer examples than its share is repeated and never padded from another class, and classes with no examples (no replay) do not take part. Both policies make the same number of updates per epoch and use the same task plan and memory; the test set is never used. Every record stores the pool size, the number of examples actually drawn and the mean batch composition per class (`sampling_by_task`).

**Per-degree learning rates** (`learning_rate=` a scalar or a vector). This is a different mechanism from `feature_power`, which scales the step of every _individual feature_ by its RMS value; the per-degree vector sets one step size per degree _group_. Neither decides which polynomial dimensions exist (that is the degree schedule), and the two cannot be combined: setting both is rejected. The vector has one entry per polynomial degree group and position k is degree k (0: constant, 1: linear, 2: quadratic, 3: cubic); entries must be finite and non-negative, 0 freezes the group, and an all-zero vector is rejected. All groups train together in one run with their own rate in every update. A group that appears through expansion uses its own entry from the first update. The vector composes with the relaxed method, whose null-space projection is taken in the rate-scaled coordinates so the reference logits stay fixed (the ordinary method simply uses the rates); it cannot be combined with `--feature-power`, which is a different mechanism (a step size per _feature_ derived from the measured feature scale). The binary trainer's `_as_vector` is per _coefficient_ and is unrelated. Each record carries `degree_diagnostics`: per experience and degree group the rate, coefficient and trainable counts, raw-gradient and applied-step size, actual coefficient change (L1 and relative), the group's logit contribution and its contribution to old-class logit change.

```bash
python experiments/per_degree_lr.py --dataset split_mnist --experiment sampling --output results/per_degree/sampling_e3_lr0.1.json
# one JSON per (method, sampling), the full study (notebook 02 runs a reduced version itself and does not read these files). The whole study, resumable (skips finished cells):
bash experiments/run_per_degree_study.sh
python experiments/per_degree_lr.py --dataset split_mnist --experiment per-degree --methods ordinary --samplings class_balanced --output results/per_degree/cell_ordinary_class_balanced.json
python experiments/per_degree_lr.py --dataset split_mnist --experiment per-degree --methods ordinary --samplings class_balanced --no-replay --output results/per_degree_no_replay/cell_ordinary_class_balanced.json
```

Protocol of the per-degree study: every candidate is measured on a 10% validation split (seeds 0-2) for final mean accuracy, mean forgetting and newest-experience accuracy, so accuracy alone never decides. The shared rate is chosen from {0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30}; one degree group at a time is then made 0.25x, 0.5x, 2x or 4x of it; one follow-up vector takes each group's best factor; and all vectors are run on the test set with disjoint seeds 3-9. The Pareto front on (accuracy, forgetting) is recorded for every cell; where one vector is needed, the front member with the largest accuracy minus forgetting is marked `selected` (optionally with a floor `--min-current-accuracy` on newest-experience accuracy). `selected` is a convenience for reading results, not a claim of optimality. Joint (shuffled, all-class) training on the same features is available as `run_joint_reference` and is shown in notebook 01; it has no forgetting.

### ER-MLP baseline (`polynomial_cl.continual.run_er_mlp`)

Experience replay with a small ReLU network, as a secondary baseline for the same protocol. It is a NumPy implementation that takes the projected 16-dimensional inputs themselves, not polynomial features, and shares the protocol with the polynomial head:

- **Model** (`models/mlp.py`): `n_inputs -> hidden[0] -> ... -> 10` with ReLU after every hidden layer and one ten-way softmax head; `hidden=()` is a linear softmax head. Parameters are float32, He-normal for hidden layers, `1/sqrt(fan_in)` for the head, zero biases; the initialisation generator (`SeedSequence([seed, 7919])`) is separate from the batching generators.
- **Training** (`training/mlp.py`): plain SGD (no momentum, no weight decay) on the batch-mean cross-entropy. Like `fit_task`, the current rows and the replay rows are concatenated into one pool, only the classes introduced so far compete (the head columns of later classes are never read or updated), and the mini-batches come from the same injected `epoch_sampler` (`shuffled` or `class_balanced`), seeded `seed + experience`.
- **Protocol** (`continual/er_mlp.py`): the task plan is `make_task_plan`, the replay is `replay.stored_indices` (`memory_per_class` stored examples of every earlier class, `replay=False` for the no-replay ablation), and the accuracy matrix, final accuracy and forgetting are those of `run_condition`. Training reads `train_x`/`train_y` only; the evaluation arrays fill the accuracy matrix after each experience. The selection and test roles of a study are the choice of arrays: the fit and validation parts of `holdout_split`, or the training and test data.
- **Parameters.** `hidden` and `learning_rate` are required: nothing here is tuned, and no value is recommended. `epochs`, `batch_size`, `replay` and `sampling` default to the protocol's.

```python
from polynomial_cl.continual import make_task_plan, run_er_mlp

tasks, memory = make_task_plan(train_y, seed, 200)
record = run_er_mlp(
    train_x,
    train_y,
    test_x,
    test_y,
    tasks,
    memory,
    seed=seed,
    hidden=(64,),
    learning_rate=0.1,
)
```

The record keeps `run_condition`'s field names where they apply, with `method: "er_mlp"` and `spectral_bound_by_task: None` (no null-space restriction); its run entry (`seed`, `role`, `accuracy_matrix`, `spectral_bound`, `time_s`) satisfies the schema-2.0 run-entry rules. **Not yet part of a study:** a study cell, its manifest `method` group (`schema.METHODS` is `("ordinary", "relaxed")`, with degree-group `base_rates` and `degree_control`) and the `experiments` workflow describe the polynomial methods only. Running ER-MLP as a study therefore needs a decision on the schema, which this change does not make. `tests/test_er_mlp.py` checks the implementation; it measures no performance.

### How to read the results

- **Training budget and rates.** The defaults (3 epochs, one shared rate 0.1) are a fixed historical protocol, not a tuned or converged setting. Do not treat default-rate results as evidence that one condition is better. Compare conditions only at rates selected **per condition on validation data**, over several seeds, and repeat with several `--epochs` values.
- **The ring is linearly solvable.** Equal isotropic Gaussian classes have linear Bayes boundaries, so that dataset checks the machinery and cannot reward extra capacity; Split MNIST and the binary sinusoid are the capacity tests. With the default 160 training samples per class the replay memory (200 per class) holds _all_ earlier data on the ring, whereas it is a genuine 200-example budget on MNIST. A genuinely nonlinear ten-class synthetic dataset is not yet implemented.
- **Seeds.** For the class-incremental runs the data, test sets and projection are fixed; seeds change shuffling and replay selection only, so the spread across seeds understates dataset-level variability.

## Supporting experiment: binary sinusoid

Inputs live in `[-1, 1]^2`. The true rule is `y = 1 iff x2 > 0.5 sin(3 x1)` (a nonlinear boundary). Experience _k_ of 10 samples `x1` from the _k_-th vertical strip and `x2` uniformly, so each experience reveals a different part of the boundary. This is sequential binary learning under a spatially shifting input distribution, **not class-incremental learning**. Each experience has its own training split and its own fixed test split (independent random streams). The model is `f_d(x) = w . phi_d(x)` with the bias as the coefficient of the constant feature. Starting at degree 1, the degree grows by one per experience (configurable via `degrees=`). Expansion appends zero coefficients and the loop **asserts** `f_{d+1}(x) = f_d(x)` for scores and probabilities on training, test, random and out-of-region inputs before any training.

```bash
python experiments/synthetic_degree_ablation.py --seeds 0 1 2 3 4 --output results/synthetic_degree_ablation.json
```

Within each seed the same generated experiences, replay budget, epochs and optimiser are used for `expanding` (degree 1..10), `fixed_initial_degree` (degree 1) and `fixed_capacity` (degree 10 from the start).

### Synthetic target functions and the joint-training reference

The target function is a parameter of the synthetic generator (`polynomial_cl.data.synthetic`). A target maps inputs of shape `(n, 2)` to a signed score and the label is `score > 0`. `sinusoidal_target` is the rule above and the default everywhere; `circular_target` (class 1 inside a circle of radius 0.7 around the origin; `make_circular_target(center, radius)` for others) is a geometry demonstration, not a benchmark. `make_synthetic_dataset(target_function, n_samples, seed, kind="train" | "test")` draws one reproducible dataset (the two kinds use independent random streams), and `make_experiences(..., target_function=...)` cuts the same target into vertical-strip experiences. How experiences are built is separate from the target, so the same target serves joint and sequential binary training. Joint training (all data at once, no forgetting) is run by `experiments/joint_training.py`:

```bash
python experiments/joint_training.py --target sinusoidal --output results/joint_sinusoidal.json
python experiments/joint_training.py --target circular --binary-degrees 1 2 3 --output results/joint_circular.json
python experiments/joint_training.py --experiment ten_class --dataset split_mnist --output results/joint_split_mnist.json
```

### Binary presets (`make_config(name)`)

These presets belong to the binary module (`polynomial_cl.binary.STRATEGIES`). They are independent of the class-incremental `method`, `beta` and `replay` interface and are not accepted by it; the null-space step of the `strategy_b_*` presets is computed by `stable_cl`.

| name | meaning |
| --- | --- |
| `ordinary_no_replay` | one global learning rate, no replay |
| `ordinary` | one global learning rate, balanced replay |
| `frozen_old` | existing coefficients have mask False (never updated), new ones train |
| `small_old_lr` | existing coefficients use `lr_old_factor = 0.1` |
| `strategy_b_all` / `strategy_b_new` | as `ordinary`, plus **preserved old predictions**: `g(x_ref) = 0` enforced exactly on reference inputs |

- There are no separate `strategy_a_*` presets: an unconstrained `f = f_old + g` over all coefficients is the same optimisation problem as `ordinary`, and over only the new coefficients it is `frozen_old`. They are representational aliases, so they are not offered (this is tested).
- Strategy B constrains `g` only at finitely many reference inputs (the first 3 buffered inputs of every old experience, configurable). `g`'s coefficients are restricted to the null space of the reference design matrix (SVD), so `g(x_ref) = 0` holds to rounding. This says **nothing** about inputs elsewhere; the metrics measure how much old scores actually move on the full old test sets. If the constraint uses up every degree of freedom, `g` cannot learn and the run reports that (`null_dim = 0`); constraints are never relaxed automatically.
- Presets cannot be silently overridden: `make_config("ordinary_no_replay", m_replay=100)` raises.

### Replay policy

Each experience stores up to `capacity` training samples (seeded choice without replacement). A batch for experience _t_ contains `m_current` current samples plus `m_replay` samples from **each** earlier experience (int or `{exp_id: m}`), with or without replacement. If fewer than `m` rows are stored and sampling is without replacement, all stored rows are used (never padded, never taken from elsewhere). Actual per-experience counts are stored in `record.batch_counts`. `ReplayBuffer.add_experience` only accepts `Split(kind="train")`. The class-incremental runner uses a different, fixed per-class memory (`make_task_plan`), because its batches are formed from classes rather than experiences; the two replay policies are deliberately not merged.

### Metrics (per experience, identical for every strategy)

Current-experience accuracy; mean accuracy over observed experiences; `max |f_after - f_before|` over old test inputs; fraction of old test predictions that flipped; forgetting (best earlier accuracy minus current accuracy); max change of frozen coefficients (reported as unavailable when none are frozen), change in the preserved old component, maximum combined-coefficient change, and L1 update of trainable coefficients; for Strategy B also the change at reference inputs and the free dimensions left by the constraint.

Hyper-parameters of the binary experiment (`lr=0.5`, 300 epochs per experience, replay `m=100`, capacity 100) were fixed before the continual experiments were run and were not tuned afterwards; all strategies share them.

## Layout

```text
src/polynomial_cl/
  features.py       SHARED polynomial primitives: monomial_exponents (any number of variables,
                    prefix-stable order), append_zero_coefficients (zero-init expansion), validate_degree
  metrics.py        SHARED: forgetting (best minus final), mean/std over seeds, tables, plus
                    array-level measures of the binary experiment (accuracy, old-score change, flips)
  models/
    binary.py       binary logistic model on the raw float64 2-D monomial map
    multiclass.py   softmax-head semantics: logits, class-eligible prediction, zero-init expansion
    mlp.py          ER-MLP network: ReLU layers, one ten-way head, masked cross-entropy and gradients
  training/
    binary.py       gradient descent for the binary model (masks, per-coefficient rates, null space)
    multiclass.py   softmax head trainer: class masking, update masks, null-space projection;
                    mini-batch sampling is injected (never imports continual/)
    mlp.py          plain SGD for the ER-MLP network, same pool/sampler conventions as multiclass.py
  data/
    synthetic.py    target functions (sinusoid, circle), sampling/labelling, the ten-class ring
    mnist.py        offline-capable MNIST loader and the fixed random projection
    cifar100.py     checksum-verified CIFAR-100 archive, preprocessing, statistics, projection
    registry.py     one DatasetSpec per dataset id a study can name
  binary/           sequential BINARY learning under spatial shift (not class-incremental)
    data.py         vertical-strip experiences built on a target function
    replay.py       per-experience replay buffer
    experiment.py   the expansion-aware sequential loop, its strategies, joint study, summaries
  continual/        CLASS-INCREMENTAL learning (never imports the binary code)
    features.py     degree-balanced float32 scaling of the shared monomials
    experiment.py   protocol, conditions, indicators, summaries, joint reference
    experiences.py  the protocol's structure (task_order, class counts, degree rules, batch guard)
    strategies.py   the two update methods (METHODS), beta validation, reference inputs and the
                    null-space restrictions handed to the trainer (the math is stable_cl's)
    er_mlp.py       run_er_mlp: the ER-MLP baseline on the same plan, replay, sampling and metrics
    degree_control.py degree-control candidates, acquisition constraint, selection rule
    degree_rates.py per-degree rate vectors (validation, degree of every feature)
    replay.py       replay memory: per-class draw and the stored indices every use reads
    sampling.py     shuffled / class-balanced mini-batch policies handed to the trainer
    degree_study.py sampling comparison, the validated per-degree rate study, current and
                    legacy study loaders
  plotting/         synthetic.py (binary plots), continual.py (CIL plots); imported on demand
  artifacts/        result-bundle schema 2.0 and its validator (standard library only; no model code)
  study/            study configurations, the cell runner that writes bundles, provenance, the
                    resolved protocol (protocol.py), the collection check, the CIFAR-100 study
                    files made from measured values (generate.py) and the consolidated summary
                    (summary.py) (depends on continual/, data/, artifacts/ and stable_cl)
configs/            versioned study files (JSON): primary-comparison, degree-control;
                    templates/ holds the CIFAR-100 study files, completed at run time
experiments/        command-line entry points (argument parsing, configuration, writing JSON);
                    common.py holds the argument/dataset helpers they share:
                    class_incremental.py, rate_selection.py, per_degree_lr.py,
                    degree_control.py, synthetic_degree_ablation.py, joint_training.py, run_per_degree_study.sh,
                    study.py (the command line behind the `experiments` workflow)
notebooks/          01 joint training (reference); 02 continual learning: Part I class-incremental
                    (primary), Part II binary sequential learning (supporting, not CIL)
tests/              see below
```

Run the scripts as `python experiments/<name>.py` from the repository root. Reusable experiment logic lives in the package (so a notebook can import `run_comparison()` without a command-line script); `experiments/` holds executable workflows and no entry point imports another. What is shared is mathematical infrastructure (monomials, zero expansion, forgetting, mean/std aggregation); what is kept separate is the learning protocol and objective (binary logistic regression with per-experience replay versus a masked ten-class softmax with per-class memory), the model (a binary model class versus a plain coefficient array) and the feature scaling (raw monomials versus degree-balanced). The class-incremental code has no dependency on the binary model or trainer.

## Tests

`python -m pytest` runs the fast suite (about a minute or two); `python -m pytest -m slow` additionally executes every notebook top to bottom in a clean kernel (minutes; Split MNIST cells run only if `data/mnist` exists). In CI the fast suite (workflow `tests`) runs on Python 3.11 and 3.12 and the notebooks are executed top to bottom by the separate `notebooks` workflow, both on every pull request and on pushes to `main` (`notebooks` only when the package, the notebooks, the experiment scripts, the tests or the dependency pins change, since it takes minutes). Only the study workflows (`dispatch-studies`, `cifar100-study`, `summarize`) can also be started by hand.

- Shared and binary code: `test_features` (ordering, counts, the shared enumeration and zero-expansion helpers, output-level expansion invariance for binary and multiclass), `test_binary_features`, `test_binary_expansion` (exact copy, zeros, identical scores and probabilities on train/eval/random/outside inputs, invariant checked every step of the loop), `test_binary_training` (finite-difference gradient, loss decrease, reproducibility, frozen coefficients, zero-init learning, per-coefficient learning rates, preservation tests, preset-override guard), `test_binary_replay`, `test_binary_data`, `test_binary_plotting`.
- Synthetic data: `test_synthetic_data` (sinusoidal experiences bit-identical to the pre-refactor generator, circular target geometry, reproducibility, independent train/test streams, label noise), `test_joint_studies`.
- Class-incremental code: `test_class_incremental` and `test_mnist` (features, expansion invariant and its guard, masked evaluation, forgetting definition, per-class accuracy, takeover versus flip diagnostics, determinism, offline Split MNIST), `test_multiclass_model`, `test_multiclass_training`, `test_strategies` (the update restrictions of the two methods, `beta` validation, rejection of the earlier names), `test_class_incremental_plotting`, `test_reporting_rows`.
- Execution efficiency: `test_lean_mode` (feature construction bit-identical to the previous formula, matching an independent float64 evaluation, correct at chunk boundaries and free of the large temporary array; diagnostics off by default in every function that takes them and opt-in on every command line; `diagnostics=True` learns exactly what the default run learns for every condition and update rule; a default run skips every observing helper and records none of its fields; summaries, study tables and the degree studies for both kinds of run; timings only on request and attributed to the operation they name; the helpers refusing a run without diagnostics) and `test_checkout` (the tests and the experiment scripts import this checkout, and a failing script shows what it printed).
- Per-degree rates and sampling: `test_per_degree` (vector validation, per-group parameter updates, zero rates, update masks, the relaxed method, expansion, class counts, no future-class draws, reproducibility, accuracy/forgetting, current versus legacy study loading).
- Stable integration and equivalence: `test_stable_integration` and `test_binary_stable_integration` (the trainers call `stable_cl` with the effective rates; no second copy of the mathematics in `src/`), `test_equivalence_multiclass` and `test_equivalence_binary` (golden fixtures in `tests/golden`, recorded from the former implementation and not regenerated).
- Experience structure and CIFAR-100: `test_experiences` (the default protocol pinned literally, derived task orders, degree rules, any experience and class count: output width, class masking, replay, the polynomial head and ER-MLP), `test_cifar100` (a miniature archive in the real layout: digests checked before anything is unpickled, format failures, pixel layout, statistics, projection), `test_protocol_description` (the legacy fingerprint, canonical serialization, the class mapping with hand-written expectations, configuration rules, bundles, the hold-out-seed rejection, forged and missing protocol files, the collection index), `test_cifar100_study_template`; `test_cifar100_real_archive` is opt-in (`pytest -m real_data`, needs the real archive).
- ER-MLP baseline: `test_er_mlp` (construction and invalid configuration, finite-difference gradients, masking of future classes in the loss, in training and in evaluation, the linear case against `fit_task` draw for draw, replay and memory behaviour across experiences, holdout isolation, seed propagation, records and schema-2.0 run entries).
- Replay and sampling: `test_replay_sampling` (memory draw and stored-index order, policy-to-sampler mapping, the trainer's injected sampler).
- Structure: `test_architecture` (import graph without cycles, class-incremental code independent of the binary code, binary/model/trainer code independent of the class-incremental code, entry points not importing each other, no stale imports in source, tests, experiments and notebooks).
- Result bundles and studies: `test_artifact_bundle` (schema 2.0: every rejection of the validator and the valid cases), `test_study_config` (study validation by stable's rules, expansion, the shipped studies), `test_study_runner` (provenance, verified data, cells run on fake data to validated bundles, the collection check, the command line), `test_spectral_bound_record`, `test_experiments_workflow` (the reusable study workflow is read-only, validates its input, names its artifacts per study and caches the dataset by its checksums), `test_dispatch_workflows` (each workflow has exactly its own triggers, the dispatcher discovers the shipped studies, the CIFAR-100 inspection runs only for its own paths), `test_study_workflows` (the CIFAR-100 chain and the summary workflow: every artifact a step reads is one an earlier step uploads, a failure stops the chain, every command option exists), `test_generate` (study files from measured values and a validation-only selection, no placeholder survives) and `test_summary` (the consolidated summary: aggregation, missing seeds, invalid records, validation-only selection, on a tiny study that is really run).
- Workflows: `test_experiment_scripts` (the command-line tools) and `test_notebooks` (every notebook compiles, has unique valid cell ids, is committed without outputs, reads no result file, uses no retired strategy name in its class-incremental cells, passes no keyword argument that the imported package functions it calls do not accept, and executes cleanly under `-m slow`).

## Studies and result bundles

Results for the paper are produced by the `experiments` workflow (a reusable workflow that `dispatch-studies` calls once per shipped study), never by hand and never on a pull request. A **study** (`configs/*.json`, validated by `polynomial_cl.study`) fixes every choice in advance: the protocol, the dataset and its SHA-256 checksums, the selection and test seeds (disjoint), training and replay settings, the methods (`ordinary`, `relaxed` with its `beta`), and the candidates every method is run with: a learning-rate grid, or one rate vector per method, times a list of degree controls. Every method gets the same candidates and the same seeds (equal budget). Learning-rate vectors and controls are validated by `stable_cl.diagonal_rates`, the rules of the shared mathematical package.

| study | what it runs | cells | seeds per cell |
| --- | --- | --- | --- |
| `primary-comparison` | `ordinary` and `relaxed` (beta 0) on a 14-value rate grid (1e-4 to 300, a superset of the earlier 0.01 to 30 grid), no degree control | 28 | 10 |
| `degree-control` | each method at its fixed baseline rates, with the all-ones control, every single-degree control (factors 0, 0.05, 0.1, 0.25, 0.5, 0.75) and the four example vectors | 58 | 10 |

A **cell** is one candidate of one method. It is run on every selection seed (on a validation split cut from the training data) and every test seed (on the test set) and written as one **result bundle** (schema 2.0, `polynomial_cl.artifacts`): `manifest.json` (revisions, workflow run, dataset checksums, protocol fingerprint, seeds, method, replay, training, environment and the per-run accuracy matrices, spectral bounds and runtimes), `runs/<role>-<seed>.json`, `logs/` and `SHA256SUMS`. The cell runner validates the bundle before it is kept and deletes it if it is invalid. The bundles themselves select and summarise nothing; the summary stage (`summarize`, below) reads complete collections, selects on the selection runs only and reports the test runs afterwards, and recomputes every metric from the accuracy matrices (so does `polynomial_cl_bench`). Arrival accuracy is the diagonal of the matrix and forgetting is derived from it; neither is stored separately.

The workflow takes one input, `study` (a file in `configs/` without `.json`), and an optional `config_artifact` (the name of an artifact that holds `configs/<study>.json`, for a study whose file is generated, which is how `cifar100-study` passes its CIFAR-100 files). It cannot be started by hand: `dispatch-studies` and `cifar100-study` call it once per study. One job executes one **seed** (one cell, one role, one seed), so a failed seed leaves every other seed's result intact and "re-run failed jobs" repeats only the failed seeds:

1. `plan` downloads the dataset and checks it against the study's checksums once (so a wrong pin stops the run before any job starts), caches it for the seed jobs, and lists the cells and the seed jobs. GitHub generates at most 256 jobs from one matrix and the studies need more (28 or 58 cells times 10 seeds), so the job list is split into up to three chunks, each the matrix of one of the jobs `run-0`, `run-1` and `run-2`.
2. A seed job checks that it runs at the revision that triggered the run with the pinned stable revision, runs its seed and uploads its **seed record** under its own name, `seed-<study>-<run_id>-<attempt>-<cell>-<role>-<seed>` (the study is in the name because every study called by one dispatcher run has the same run id): `run.json` (the run entry exactly as it will be in the bundle), `run.log` and `execution.json` (revisions, workflow run and attempt, environment, verified dataset checksums, protocol fingerprint).
3. `collect` downloads every seed record of its study in the run and assembles one schema-2.0 bundle per cell. A cell with a missing seed is not assembled, and the missing seeds are named (`cell <id>: missing test seed 2`); the other cells are. If a seed has records from several attempts, the latest wins. It then checks the collection against the study (every planned cell exactly once; each bundle valid and equal to what the study configures; one core revision, stable revision, protocol, dataset and workflow run; one compatible environment, see below; every seed's execution record consistent with its bundle) and uploads the complete collection as one artifact, `core-results-<core_sha12>-<run_id>-<study>` (one folder per cell, `core-results-<core_sha12>-<run_id>-<cell>`), and a small index, `study-index-<run_id>-<study>`.

Each bundle keeps the identity of every one of its seed jobs under `logs/seeds/`, so a result can be traced to the execution that produced it, including the attempt it came from.

**Preservation.** GitHub keeps artifacts for at most 90 days on a public repository, and the workflow asks for exactly that. A result that has to outlive the run must be downloaded from the run and stored with the study (the `core-results-…` collection, the `study-index-…`, and for a full record the `seed-…` artifacts); the run's own metadata is what proves where it came from, and it is only available while the run exists. Publishing verified collections to a durable place (for example release assets) is a separate step that needs the consumer's agreement and is not part of this workflow.

```bash
python experiments/study.py plan --config configs/primary-comparison.json          # the cell ids
python experiments/study.py verify-data --config configs/primary-comparison.json   # downloads MNIST, checks checksums
# one seed on your own machine, then its cell (labelled local: run id 0, which no real-run check accepts):
python experiments/study.py run-seed --config configs/primary-comparison.json \
  --cell relaxed-b0-lr0.1-c1_1_1_1 --role selection --seed 0 --output seeds/s0 --allow-local
python experiments/study.py assemble --config configs/primary-comparison.json \
  --seeds seeds --output bundles --allow-local     # needs every seed of the cell; names the missing ones
# or the whole cell in one process:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python experiments/study.py run-cell --config configs/primary-comparison.json \
  --cell relaxed-b0-lr0.1-c1_1_1_1 --output bundles --allow-local
python experiments/study.py check bundles/core-results-*        # validate a bundle
```

Every bundle records where it came from, and the runner refuses to write one that cannot say so: the core revision is `GITHUB_SHA` (or a clean `git` checkout), the stable revision is the commit pip installed and must equal the commit pinned in `pyproject.toml`, and the BLAS thread count must be pinned in the environment before Python starts (the workflow does this). Every seed record keeps its complete environment (Python, NumPy, `platform.platform()` and the BLAS thread count), and the seed jobs run on separate machines, so the seed records of a cell are one environment when their **compatibility identity** is equal, not when the whole record is: Python and NumPy (full versions), the BLAS thread count, and the operating system, machine architecture and libc version read from the platform string must match exactly, while the kernel release in it is machine metadata and may differ between runners. A platform string that is not recognisably Linux is compared whole. Assembly and the collection check use the same rule and name the differing fields (`ran in another environment than selection seed 0 (numpy: '2.2.1' != '2.3.0')`). `python experiments/study.py environments --seeds <folder>` reports, field by field and read-only, how the environments of downloaded seed records differ and which of the differences assembly would refuse. `relaxed` runs also record `||A N||_2` of the null basis actually used at each experience (`spectral_bound`, computed by `stable_cl.spectral_bound`; `0.0` at the first experience, which has no reference inputs); `ordinary` records `null`.

Not decided by the code, and left as explicit choices in the study files: the grid bounds, the seed lists, `beta` (the study lists the values to run; the shipped studies run `beta = 0`), and the MNIST checksums. The four SHA-256 values in the study files were written from the published MNIST archives and could not be checked against a download when the studies were added; the `plan` job verifies them first and a mismatch stops the run, so a wrong value costs one short job. If the job reports a mismatch, compare the downloaded files with their source and correct `dataset.sha256` in both study files. The `degree-control` study is the fixed part of the earlier design (the baseline and the single-degree and example controls); the earlier second stage, which combined the best single-degree factors found in the first, depends on its results and is not part of a fixed study. It would be a second study file written from the first stage's results.

### Running every study on GitHub (both datasets)

Nothing is committed, tuned by hand or published by any workflow. The study workflows start by themselves on a qualifying push to `main` and can be started by hand: **Actions, choose the workflow, Run workflow** (the button exists once the workflow file is on the default branch).

| Workflow | Runs on | What it does |
| --- | --- | --- |
| `tests.yml`, `lint.yml` | every pull request; every push to `main` | The fast suite on Python 3.11 and 3.12; every pre-commit hook (which includes `actionlint` on all workflows). |
| `notebooks.yml` | pull requests and pushes to `main` that change `src/`, `notebooks/`, `experiments/`, `tests/`, `pyproject.toml` or the workflow | Executes both notebooks in a clean kernel. |
| `experiments.yml` | called by the two study workflows (no trigger of its own) | One study: every seed is its own job (a failed seed repeats alone), the cells are assembled into schema-2.0 bundles and the collection is checked against the study. The verified dataset is cached under a key made from its checksums, so every study of a dataset, and every later run, restores one download. |
| `dispatch-studies.yml` | pushes to `main` that change a study file (`configs/*.json`), `src/polynomial_cl/`, `experiments/study.py`, `pyproject.toml` or the study workflows; by hand; never a pull request | **Split MNIST.** Lists the shipped studies with `experiments/study.py list-studies`, calls `experiments.yml` once per study, then `summarize.yml`. One failing study does not stop the others, but then no summary is made. |
| `cifar100-study.yml` | pushes to `main` that change a CIFAR-100 template, the CIFAR-100 loader, the study generation or summary code, `experiments/study.py`, `pyproject.toml`, `cifar100-study.yml` or `experiments.yml`; by hand; never a pull request | **CIFAR-100, end to end** (below). |
| `summarize.yml` | called by both study workflows; by hand for any earlier run | The consolidated `study-summary` and `study-evidence` artifacts (below). |
| `cifar100-inspect.yml` | pull requests and pushes to `main` that change a CIFAR-100 study file or template, the CIFAR-100 loader (`cifar100.py`, the shared projection in `mnist.py`, `registry.py`), `experiments/study.py`, the real-archive smoke test, `pyproject.toml` or the workflow | Downloads the official archive on the runner, refuses it unless its MD5 is the official one, and uploads its SHA-256, the channel statistics, the real-archive smoke-test log and a spot-check image. `cifar100-study` makes the same measurement itself; this workflow also runs the real-archive smoke test and keeps the spot-check image. |

Every study of one run uses the commit that triggered it (a called workflow runs at its caller's commit), and "Re-run failed jobs" uses the same commit as the first attempt. A newer push to `main` cancels a `dispatch-studies` or `cifar100-study` run that is still going, because its results would belong to a commit that is no longer the head. Merging the change that added `summarize.yml` therefore starts both `dispatch-studies` (about 860 seed jobs) and `cifar100-study` (about 860 more); the same happens for any later change to `src/polynomial_cl/`. A change to `summarize.yml` or to `experiments/fetch_run_artifacts.py` starts neither: reporting cannot change an experiment, and a finished run is summarised by starting `summarize` by hand.

**What a called workflow changes in the record.** A called workflow sees its caller's GitHub context, so the studies of one run share one `run_id`, and a bundle's `workflow.workflow_path` is the caller's (`dispatch-studies.yml` or `cifar100-study.yml`), not `experiments.yml`. The run id, attempt and URL are those of that run. Two studies from the same run therefore have the same run id: tell them apart by the study name that is part of every artifact name, and do not merge two studies' collections into one folder, because a cell id is only unique within its study.

#### Split MNIST

Start `dispatch-studies` (Actions, `dispatch-studies`, Run workflow, or push to `main`). It runs `primary-comparison` (28 cells, 280 seed jobs) and `degree-control` (58 cells, 580 seed jobs), then summarises both. The result is in the run's `study-summary` artifact.

#### CIFAR-100

Start `cifar100-study` (Actions, `cifar100-study`, Run workflow; no inputs). One run does everything, in order:

1. `prepare` downloads the official archive from <https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz> (restored from the cache instead when an earlier run saved it), refuses it unless its MD5 is the official `eb9058c3a382ffc7106e4002c42a8d85`, records its SHA-256 and the channel statistics, writes `primary-comparison-cifar100` from the template (`make-config`; no placeholder can survive, the file is validated before it is written) and uploads the report (`cifar100-archive-report-<run id>`) and the study file (`study-config-<run id>-primary`).
2. `primary` runs that study (28 cells, 280 seed jobs): ordinary against relaxed over the 14-value learning-rate grid, 3 validation seeds and 7 test seeds. This is the only grid; nothing larger is launched.
3. `select` summarises the primary collection and selects, per method, the learning rate with the highest mean **validation** accuracy. It writes `degree-control-cifar100` with that rate in all four per-degree slots (`study-config-<run id>-degree`) and uploads the selection (`cifar100-primary-selection-<run id>`).
4. `degree` runs the degree-control study (58 cells, 580 seed jobs): the same control candidates as the Split MNIST study, at the selected rates.
5. `summary` produces `study-summary` and `study-evidence` for both CIFAR-100 studies. It runs only when both studies are complete.

If any stage fails (a seed, a cell, a collection check, the selection), the run fails and every later stage is skipped; nothing reports success for an incomplete result. "Re-run failed jobs" repeats only what failed. To use another archive source or a different grid, change the template; the loader still refuses any archive whose MD5 is not the official one.

A fixed rule can leave a degree-control method without a selection. The degree-control rule (the same as for Split MNIST) only admits a candidate whose seed-mean accuracy on every experience right after learning it is at least 0.5, on validation runs, and never falls back to a candidate that fails. If no CIFAR-100 candidate reaches 0.5, the summary says so (`none feasible`), reports only the all-ones baseline, and no degree-rate vector is selected. The floor is a declared constant of the rule (`ACQUISITION_FLOOR`); changing it is a methodological decision that must be made before the results are looked at, not after.

### Consolidated results: `study-summary` and `study-evidence`

A study produces several hundred per-seed artifacts. The `summarize` stage collects them inside the run, so only two small artifacts need to be downloaded:

- **`study-summary`**: `summary.json` (machine-readable) and `report.md` (readable; also written to the run's summary page).
- **`study-evidence`**: every result bundle of every summarised study (all per-seed records, accuracy matrices, logs, checksums) in `collections/<study>/`, and `records.json` with every seed's metrics. 90 days.

The per-seed `seed-…` artifacts and the `core-results-…` collections are not touched; the summary replaces nothing. Before anything is written the summary stage checks each study with the same collection check the workflow uses (every planned cell exactly once, every seed present, every bundle valid, one revision), and stops with the list of problems if a seed is missing or a record is invalid; nothing is uploaded then and the job fails.

**Selection uses validation results only.** `select` is given the selection-role runs and nothing else. The rules are the ones this repository already uses, fixed before any result is seen: for a learning-rate grid, per method the highest mean validation accuracy (a tie goes to less forgetting); for fixed rates with degree controls, `degree_control.choose_feasible` (arrival-accuracy floor, then the accuracy/forgetting Pareto front, then the largest accuracy minus forgetting; no feasible candidate means no selection). Test runs are read only afterwards, for the selected cells and for the baselines, and `validation_candidates` lists validation numbers only.

`summary.json` (`format` `polynomial-cl-study-summary/1`) holds, per study: the study name, dataset (id, SHA-256 of every file, projection, normalization), protocol and its fingerprint, seeds, training, replay and `n_ref_per_class`, the number of cells and runs per cell, the core and stable revisions, the workflow run, the selection rule, and `rows`. Each row is one method with its `role` (`selected`, or `baseline` for the all-ones control of a degree-control study), the `base_rates`, `degree_control` and `effective_rates` vectors, whether a grid-selected rate is at the edge of the grid, and for `validation` and `test`: the number and ids of seeds, accuracy and forgetting (mean and sample standard deviation), and per experience the accuracy right after learning it (`arrival_accuracy_by_experience`, so reduced forgetting cannot hide weaker initial learning), the mean over all experiences seen so far after each experience, and the accuracy on each experience at the end. `baseline_comparisons` are paired differences by test seed: relaxed minus ordinary for a grid study, selected control minus the all-ones control for a degree-control study. A bundle with run id `0` was produced locally; the report says so.

**Retrieving it.** Open the run (the URL of the run, from the Actions tab), scroll to Artifacts, download `study-summary`. Or, with the GitHub CLI: `gh run download <run id> --name study-summary`. To summarise a run that already finished (for example the Split MNIST run made before `summarize` existed, or a CIFAR-100 run whose summary stage failed), start `summarize` by hand: Actions, `summarize`, Run workflow, enter the run id (the number in the run's URL) and the studies (`primary-comparison degree-control`, or `primary-comparison-cifar100 degree-control-cifar100`); the artifacts are attached to that new run. Nothing is recomputed or rerun: it reads the finished run's collections. The collections must still be within their 90-day retention. Locally:

```bash
export GITHUB_TOKEN=...   # or `gh auth login`; reading artifacts needs only repository read access
python experiments/fetch_run_artifacts.py --run <run id> --repo kobros-tech/polynomial_cl_core \
  --studies "primary-comparison degree-control" --collections collections --generated generated
python experiments/study.py summarize --study configs/primary-comparison.json \
  --study configs/degree-control.json --collections collections \
  --summary-output summary --evidence-output evidence    # for CIFAR-100: --study generated/<study>.json
```

The artifacts are fetched by `experiments/fetch_run_artifacts.py`, not by `actions/download-artifact` with a run id. That action never reads the last page of a run's artifact list, so in a run with several hundred seed artifacts it cannot see the oldest ones, which are the generated CIFAR-100 study files, and a pattern that matches nothing is not an error. The script lists every page, refuses a list whose length differs from the run's artifact count, requires exactly one collection per study and every generated study file, downloads by artifact id, and prints what it found and where it put it.

What is not covered: ER-MLP produces no result bundle yet, because schema 2.0 has no method group for it (its `method` keys, `base_rates` and `degree_control` describe the polynomial methods only); a bundle for it needs a schema decision. The older sampling-policy, epochs and joint-training scripts in `experiments/` are the pre-migration pipeline and are not part of the studies.

### Other experience structures and CIFAR-100

The protocol is one object, `task_order` (`polynomial_cl.continual.experiences`): the classes of every experience, as consecutive _internal_ labels. The number of classes (the output width), the accuracy-matrix size, the class masking and the replay all follow from it, for the polynomial head and for ER-MLP. The default is the original five experiences of two classes; nothing in the Split MNIST results moves (the default tables are pinned by tests and the protocol fingerprint `0b1be33a…` is unchanged). `run_condition`, `run_er_mlp` and `make_task_plan` take `task_order=`; for any other protocol the polynomial degrees must be passed explicitly (`degrees=`), they are never inferred.

**One source of truth for the order.** A study of another dataset states `protocol.class_order` (the dataset's original labels in the order they are introduced) and `protocol.experience_sizes`. The internal label of an original class is its position in `class_order`; experience `t` holds the next `experience_sizes[t]` internal labels. The study file also states `protocol.degrees` (explicit, one per experience), `dataset.n_components` and `dataset.normalization`: Split MNIST takes no class order, sizes, dimension or normalisation from the file (it may state `degrees` and `validation_seed`); any other dataset must give all of them. A first experience of a single class is allowed, but nothing is learnt in it (the softmax over one class is trivial). Rules that come from a component and not from the protocol are checked when the study is read: degrees lie in 0..3 and never decrease (the polynomial head grows by zero-padding), `class_balanced` sampling needs `batch_size` at least the number of classes in the largest training pool (below that classes silently drop out of batches; the sampler itself keeps that behaviour), and the relaxed method at beta 0 needs fewer reference inputs than active features at every experience (otherwise its null space is empty and it learns nothing).

**The resolved protocol and `logs/protocol.json`.** `resolve_protocol(config)` turns the study file into one object that the runner uses for the label mapping, the split, the degrees and the projection, and that the bundle's description is generated from; before it writes a bundle the runner checks that the run really did what that object says (matrix size, degrees, which classes were in each pool, the real replay memory). Every bundle contains `logs/protocol.json` = `{"description", "resolved", "resolved_sha256"}`: _resolved_ is complete (class order and the full original-to-internal mapping, experience sizes, degrees, split rule, fraction and seed, projection and its seed, preprocessing and its constants), _description_ is what `protocol.fingerprint` hashes (for Split MNIST exactly the historical object, so the fingerprint is unchanged; for other datasets it is the resolved section itself), and `resolved_sha256` is the hash of the resolved section. `experiments/study.py check-collection` rebuilds the expected file from the study file alone and requires every bundle's to be byte-identical to it, so changing anything resolved, for example the hold-out seed, is rejected even when the legacy fingerprint is not affected; the index records both `protocol.fingerprint` and `resolved_sha256`. Per-bundle results (seeds, metrics, method, rates, times) are _not_ in that file and are expected to differ between bundles. The file is canonical JSON: keys sorted by code point at every level, separators `,` and `:` only, pure ASCII (every string in it is validated to be ASCII), no NaN or infinity, integers within 2^53 - 1, floats as Python's shortest round-trip text, the hashed text without a trailing newline and the file equal to that text plus exactly one `\n`.

**CIFAR-100** (`polynomial_cl.data.cifar100`, dataset id `split-cifar100`). The source is the "python version" archive `cifar-100-python.tar.gz` of <https://www.cs.toronto.edu/~kriz/cifar.html> (official MD5 `eb9058c3a382ffc7106e4002c42a8d85`); the study pins its SHA-256 and the loader checks both digests _before_ it opens the archive, because its members are pickles. Images are `uint8` `(N, 3, 32, 32)`, channels first (R, G, B), converted to float32 in [0, 1], normalised per channel with constants from the study file (checked against the verified training images every time the data is loaded, to 1e-6), flattened and projected by the same seeded orthonormal Gaussian projection used for MNIST (`make_projection`, here 3072 to `n_components`; fixed across experiences and seeds). Labels are the 100 fine labels; there is no augmentation. The official test set is untouched and the validation set is cut from the training data by the existing random `holdout_split` (fraction and seed in the study file, not stratified: about 50 validation images per class, between 36 and 68 for the default seed).

`configs/templates/primary-comparison-cifar100.template.json` is the CIFAR-100 counterpart of `primary-comparison`. It cannot be parsed until two measured values are filled in. `cifar100-study` does that on its runner (`make-config`, see above); to do it by hand, download the archive, then

```bash
python experiments/study.py inspect-cifar100 --archive cifar-100-python.tar.gz   # prints sha256 and channel statistics; refuses any file whose MD5 is not the official one
CIFAR100_ARCHIVE=cifar-100-python.tar.gz python -m pytest -m real_data tests/test_cifar100_real_archive.py -s   # the acceptance check of the loader on the real file
```

and complete the template without typing the values (`python experiments/study.py inspect-cifar100 --archive cifar-100-python.tar.gz > report.json`, then `python experiments/study.py make-config --template configs/templates/primary-comparison-cifar100.template.json --report report.json --output generated`; the degree-control template additionally takes `--selection <summary.json of the primary study>`). The completed files are generated, not committed. Look at the `cifar100-spotcheck.png` the second command writes: no program can check the channel order.

The protocol parameters of the template are choices made on engineering grounds and are not tuned: ten experiences of ten classes in label order; degrees `(1, 2, 3, 3, 3, 3, 3, 3, 3, 3)` (the rule `min(t + 1, 3)` of the five-experience schedule, written out; full capacity from the third experience; a schedule with degree 1 at the second experience is refused because the relaxed method then has no null space); 16 projected dimensions (as for MNIST; most of the 3072 input dimensions are discarded, and larger values grow the cubic feature count quickly: 16 gives 969 features, 32 gives 6545); the existing hold-out (fraction 0.1, seed 123); 20 stored examples per class (the total memory of the MNIST study, 2000, spread over 100 classes; copying 200 would store 43 to 46 per cent of every class); the seeds, rates, methods, epochs and batch size of the MNIST study. Every one of these is a line in the study file and can be changed there; none has been shown to be a good choice.

## Reproducibility

Everything is driven by explicit seeds (`np.random.default_rng([seed, experience, stream])` for the binary task; `default_rng(seed)` for task plans and `seed + experience` for training shuffles in the class-incremental runner). Re-running a notebook gives the same numbers. Generated experiment files go to `results/` (git-ignored); the tools need the package installed (`pip install -e .`).

## Degree-control experiment

### Mechanism

`run_condition(..., degree_control_factors=[m0, m1, m2, m3])` multiplies the per-degree learning rates by factors in [0, 1]: the effective rate of degree `d` is `eta_d * m_d`, and 0 freezes that degree. The result is one rate per feature, `d_j = eta_deg(j) * m_deg(j)` (`degree_rates.diagonal_learning_rates`), applied to the diagonal step every method already uses; it is never materialised as a matrix. A feature that appears through expansion takes the rate of its own degree from its first update, and all factors equal to 1 reproduce the uncontrolled run bit for bit.

Compatibility with `feature_power`: a control that changes anything (some factor below 1) cannot be combined with `feature_power > 0` and raises `ValueError`. An all-ones control is the identity, is treated as no control, and is accepted with `feature_power`. A per-degree rate _vector_ (`learning_rate=[...]`) is rejected together with `feature_power` whether or not a control is given.

The relaxed method computes its null-space projection for the controlled step, so what it preserves (at `beta = 0`) is the logits on its _selected reference examples_. That is not the same as retaining the old-data distribution: the old-class accuracy can still fall, and the experiment below measures it.

Degree control is an experimental mechanism for controlling degree-wise plasticity. Nothing here shows that it improves retention; see the results and their limits below.

### Candidate selection (`experiments/degree_control.py`, `polynomial_cl/continual/degree_control.py`)

Per method (`ordinary` and `relaxed` with `beta = 0`, each with its fixed rate vector from `BASELINES`, class-balanced sampling), on **validation data only**:

- **A, single degrees.** The all-ones baseline, then one degree at a time with each factor in `0, 0.05, 0.1, 0.25, 0.5, 0.75` and the other degrees at 1.
- **B, a limited set, no grid search.** (i) Combinations of two or more degrees whose best single-degree candidate beat the baseline's accuracy minus forgetting _and_ is feasible. (ii) Four fixed example vectors, which are **always evaluated**, independently of how their single-degree parts scored or whether those were feasible. Each is then selected or rejected only on its own measured metrics.
- **Selection rule.** (1) The acquisition constraint below. (2) Among the feasible candidates, the Pareto front of final accuracy and forgetting. (3) The largest accuracy minus forgetting on that front. It is applied to all of A and B ("best overall"), to A alone ("best individual") and to B alone ("best multiple").
- **C, final comparison.** The baseline and the selected configurations are run once on the test set with the test seeds, paired by seed with the baseline. The selection seeds (`--select-seeds`) and test seeds (`--test-seeds`) must be non-empty, free of duplicates, and disjoint; the script and `run_degree_control_study` reject anything else before training. Test data never enters selection.

### Acquisition constraint

A candidate is feasible only if, for **every** experience, its seed-mean accuracy right after that experience was learned (`accuracy_matrix[t][t]`) is at least `--min-acquisition` (default `ACQUISITION_FLOOR = 0.5`). Without it, accuracy minus forgetting can reward a configuration that does not learn an experience on arrival and recovers it later through replay.

- The constraint is applied to the **seed mean** on validation data; an individual seed can be below the floor.
- 0.5 is an experimental constraint, not an independently established threshold: it was set in the code before the first run but with earlier poor first-experience results in view. Do not tune it against test results; if you change it, fix the new value before running.
- There is **no fallback**. If no candidate is feasible, the choice is `null` and the result lists it under `no_feasible_candidate`. The baseline is always run and reported, feasible or not.

### Reported quantities (distinct, never under one name)

- `final_mean_accuracy`, `mean_forgetting` (best accuracy an experience ever had minus its final accuracy, averaged over the experiences that have a later evaluation) and `final_current_accuracy`.
- `immediate_accuracy_by_experience`: the seed mean of the accuracy on each experience right after it was learned.
- `min_mean_immediate_accuracy`: the minimum of that list. **This is what the floor is applied to** (on validation data); it is also reported for the test runs, where it is informative only.
- `worst_immediate_accuracy`: a _per-run_ value, the worst experience within one run. Its `summary` entry is the mean over seeds of those per-run minima, which is never larger than `min_mean_immediate_accuracy` and smaller whenever the seeds disagree about which experience is worst. The floor is never applied to it.

### Historical result of one saved run (Split MNIST, earlier API generation)

This record and the transfer figures quoted in the bullets below are historical. They were recorded with the earlier API generation, when the relaxed method was called `strategy_b`, and was not regenerated by the C5 documentation change. Only the two methods that still exist are listed; the third configuration of that study (`frozen_old`) was removed with its strategy.

`python experiments/degree_control.py --dataset split_mnist --output results/degree_control.json`: 10% of the training set held out for validation, selection seeds 0-2, test seeds 3-9, 3 epochs, batch size 128, 200 replay examples per class, 3 reference examples per class, floor 0.5. The run is deterministic; the generated JSON is not part of the repository. The table shows the baseline and the configuration selected as best overall (test seeds, means over 7 seeds).

| Method | Selected factors | Accuracy (baseline → selected) | Forgetting (baseline → selected) | Second experience on arrival (baseline → selected) |
| --- | --- | --- | --- | --- |
| `ordinary` | `[0.05, 0.05, 0, 1]` | 0.7689 → 0.7595 | 0.0968 → 0.0739 | 0.867 → 0.786 |
| `relaxed` (`beta = 0`) | `[1, 0.25, 0, 1]` | 0.7585 → 0.7538 | 0.0852 → 0.0669 | 0.839 → 0.716 |

For each method the selected configuration had lower final accuracy (by 0.0048 to 0.0094) and lower forgetting (by 0.0183 to 0.0229) than its baseline in all 7 test seeds. The worst-case `min_mean_immediate_accuracy` on the test runs was 0.706 → 0.680 (`ordinary`) and 0.656 → 0.642 (`relaxed`); in both it is the last experience. On validation data 3 of 33 (`ordinary`) and 6 of 33 (`relaxed`) candidates were infeasible. For example `m[1,0,0.05,1]` reaches only 0.485 on the first experience under `ordinary`, and an unconstrained accuracy-minus-forgetting rule would have chosen it.

Notebook 02 (I.7) first checks the mechanism (an all-ones control reproduces the uncontrolled run in every recorded quantity; a zero factor gives exactly zero coefficient change in its degree group), then re-runs the validation stage of this study (selection seeds 0-2, 10% validation split) and confirms that the rule selects the two vectors above, with a plot of eligible and infeasible candidates. The test comparison itself uses those fixed vectors: it re-runs them on the test seeds under both sampling policies, paired by seed with their baselines. `experiments/degree_control.py` fixes `class_balanced`, so the `shuffled` rows are a transfer check of vectors chosen under the other policy.

### What this does and does not show

- The results are evidence from this experiment of a **plasticity-retention trade-off**: under the acquisition constraint, the selected configurations have lower measured forgetting and slightly lower final accuracy than their baselines. They do not show that degree control improves retention, and lower forgetting is not by itself better continual learning.
- The floor is permissive. Every selected configuration passes it while learning the second experience 8 to 12 points worse on arrival than its baseline (table above), and both set the degree-2 factor to 0. This experiment cannot separate "retains more" from "learns less strongly"; per-experience arrival accuracy has to be read together with forgetting.
- The relaxed method (`beta = 0`) preserves its reference logits; the table does not measure old-data retention separately, and its forgetting is still non-zero.
- Selection ran under class-balanced sampling only. The notebook's I.7 transfer rows (same vectors, `shuffled` sampling, test seeds 3-9) show that the trade-off did not transfer: final accuracy was lower in 7 of 7 seeds for both methods, but forgetting was higher for `ordinary` (0.5045 to 0.5644) and slightly lower only for `relaxed` (0.4281 to 0.4182, lower in 5 of 7 seeds). The trade-off is therefore specific to the balanced protocol and to the base rates chosen for it. These are produced by running the notebook, not stored in a result file; the figures quoted here are historical in the same sense as the table above.
- One dataset (Split MNIST with a fixed random projection, `--projection-seed 0`), one set of base rates per method, one floor, selection on three seeds of a 10% validation split. The seven test seeds vary the task plan and shuffling, not the data or the projection. The consistent direction over seeds is not a significance test and not evidence of generalisation. How the result changes with the floor was not studied.
- No configuration is claimed to be optimal. The selected vectors are what this protocol chose on this validation split.
