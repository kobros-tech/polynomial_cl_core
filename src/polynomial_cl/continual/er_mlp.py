# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""ER-MLP, the experience-replay baseline of the class-incremental protocol (NumPy only).

A ReLU network (``polynomial_cl.models.mlp``) is trained with plain SGD
(``polynomial_cl.training.mlp``) on the same protocol as the polynomial head of
``run_condition``:

* the **task plan** is the core's ``make_task_plan``: the shuffled training indices of every
  experience and one fixed replay memory per class, drawn once per seed;
* **replay** is the memory of every earlier class (``replay.stored_indices``), concatenated to
  the current experience's rows; ``replay=False`` is the no-replay ablation;
* **sampling** is the core's policy (``sampling.epoch_sampler``), with the Generator of
  experience ``t`` seeded ``seed + t``, exactly as for the polynomial head;
* only the classes introduced so far compete, in training and in evaluation;
* the accuracy matrix, final accuracy and forgetting are the definitions of ``run_condition``
  (``polynomial_cl.metrics.forgetting``): row ``t`` holds the accuracy on every experience seen
  through ``t`` after training on experience ``t``.

The inputs are the projected vectors themselves (``load_projected_mnist``), not polynomial
features. Training reads ``train_x``/``train_y`` only; ``eval_x``/``eval_y`` are touched after
each experience to fill the accuracy matrix. The hold-out protocol is therefore the caller's
choice of arrays, as for the polynomial head: the selection role passes the fit part of
``holdout_split`` as ``train_*`` and its validation part as ``eval_*``; the test role passes
the training data and the test set.

``hidden`` and ``learning_rate`` have no defaults: nothing here is tuned, and this module makes
no claim about which values are good.
"""

from __future__ import annotations

import time

import numpy as np

from ..metrics import forgetting as forgetting_from_matrix
from ..models.mlp import init_params, logits
from ..models.multiclass import predict
from ..training.mlp import fit_task_mlp
from .experiences import check_task_order, seen_counts
from .experiences import n_classes as count_classes
from .experiment import BATCH_SIZE, EPOCHS, TASK_ORDER
from .replay import stored_indices
from .sampling import DEFAULT_SAMPLING, epoch_sampler


def _accuracy_by_task(params, eval_x, eval_y, n_tasks_seen, task_order):
    """Accuracy on every experience seen so far (NaN for later ones).

    The prediction is the argmax over the classes introduced so far only, the rule of
    ``experiment.accuracy_by_task`` for the polynomial head.
    """
    accuracy = np.full(len(task_order), np.nan)
    n_seen = seen_counts(task_order)[n_tasks_seen - 1]
    predictions = predict(logits(params, eval_x, n_seen))
    for task, classes in enumerate(task_order[:n_tasks_seen]):
        rows = np.isin(eval_y, classes)
        accuracy[task] = np.mean(predictions[rows] == eval_y[rows])
    return accuracy


def run_er_mlp(
    train_x,
    train_y,
    eval_x,
    eval_y,
    task_indices,
    memory_indices,
    *,
    seed,
    hidden,
    learning_rate,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    replay=True,
    sampling=DEFAULT_SAMPLING,
    timings=None,
    task_order=TASK_ORDER,
):
    """Run ER-MLP over every experience; returns a JSON-serialisable record.

    ``task_order`` is the protocol (``experiences``), by default the five two-class
    experiences; the output width and the accuracy matrix follow from it.

    ``task_indices`` and ``memory_indices`` are the two results of ``make_task_plan`` on
    ``train_y`` for this seed, and index ``train_x``. ``hidden`` is the tuple of hidden-layer
    widths (``()`` is a linear softmax head). With ``replay=False`` the stored examples are not
    added to the training set. ``timings`` (an optional dict, filled in place so the record
    stays deterministic) receives the wall-clock seconds in the keys ``run_condition`` uses;
    ``diagnostics_seconds`` is 0.0 because this run has no diagnostics.

    The record keeps the field names of ``run_condition``'s record where they apply
    (``accuracy_matrix`` with ``None`` above the diagonal, ``final_mean_accuracy``,
    ``final_current_accuracy``, ``forgetting_by_task``, ``mean_forgetting``, ``sampling_by_task``,
    ...). ``spectral_bound_by_task`` is ``None``, as for the ordinary method: there is no
    null-space restriction. Raises ``TrainingDiverged`` if the loss or weights become
    non-finite.
    """
    run_started = time.perf_counter()
    train_x, train_y = np.asarray(train_x), np.asarray(train_y)
    eval_x, eval_y = np.asarray(eval_x), np.asarray(eval_y)
    if train_x.ndim != 2 or eval_x.ndim != 2 or train_x.shape[1] != eval_x.shape[1]:
        raise ValueError(
            "train_x and eval_x must be 2D with the same number of columns"
        )
    if len(train_y) != len(train_x) or len(eval_y) != len(eval_x):
        raise ValueError("every row of train_x and eval_x needs one label")
    task_order = check_task_order(task_order)
    n_tasks = len(task_order)
    seen_after = seen_counts(task_order)
    if len(task_indices) != n_tasks:
        raise ValueError(f"task_indices must have one entry per experience ({n_tasks})")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    use_replay = bool(replay)
    sampler = epoch_sampler(sampling)  # raises on an unknown policy
    params = init_params(
        hidden, seed, n_inputs=train_x.shape[1], n_outputs=count_classes(task_order)
    )
    eval_features = np.asarray(eval_x, dtype=params.weights[0].dtype)

    matrix = np.full((n_tasks, n_tasks), np.nan)
    sampling_log, replay_used = [], []
    spent = {"training": 0.0, "evaluation": 0.0}
    for task, indices in enumerate(task_indices):
        old_classes = seen_after[task - 1] if task else 0
        if task and use_replay:
            replay_rows = stored_indices(memory_indices, old_classes)
        else:
            replay_rows = np.empty(0, dtype=np.int64)
        replay_used.append(len(replay_rows))
        fit_stats = {}
        mark = time.perf_counter()
        fit_task_mlp(
            params,
            train_x[indices],
            train_y[indices],
            train_x[replay_rows],
            train_y[replay_rows],
            epochs=epochs,
            learning_rate=learning_rate,
            batch_size=batch_size,
            seed=seed + task,
            eligible_classes=np.arange(seen_after[task]),
            epoch_sampler=sampler,
            stats=fit_stats,
        )
        spent["training"] += time.perf_counter() - mark
        sampling_log.append(
            {"policy": sampling}
            | {
                k: fit_stats.get(k)
                for k in (
                    "pool_sizes_by_class",
                    "samples_drawn_by_class",
                    "n_updates",
                    "examples_processed",
                    "examples_available",
                    "mean_batch_composition",
                )
            }
        )
        mark = time.perf_counter()
        matrix[task, : task + 1] = _accuracy_by_task(
            params, eval_features, eval_y, task + 1, task_order
        )[: task + 1]
        spent["evaluation"] += time.perf_counter() - mark

    forgetting = [float(v) for v in forgetting_from_matrix(matrix, n_tasks - 1)]
    record = {
        "method": "er_mlp",
        "api_generation": "current",
        "replay": use_replay,
        "seed": seed,
        "diagnostics": False,
        "hidden": [int(h) for h in hidden],
        "learning_rate": float(learning_rate),
        "n_parameters": params.n_parameters,
        "spectral_bound_by_task": None,
        "accuracy_matrix": [
            [float(v) if np.isfinite(v) else None for v in row] for row in matrix
        ],
        "final_mean_accuracy": float(np.nanmean(matrix[-1])),
        "final_current_accuracy": float(matrix[-1, -1]),
        "forgetting_by_task": forgetting,
        "sampling": sampling,
        "sampling_by_task": sampling_log,
        "replay_examples_by_task": replay_used,
        "current_accuracy_by_task": [float(matrix[t, t]) for t in range(n_tasks)],
        "mean_old_accuracy_by_task": [None]
        + [float(np.mean(matrix[t, :t])) for t in range(1, n_tasks)],
        "mean_accuracy_by_task": [
            float(np.mean(matrix[t, : t + 1])) for t in range(n_tasks)
        ],
        # The last experience has no later evaluation, so it is excluded from the mean.
        "mean_forgetting": float(np.mean(forgetting[:-1])),
    }
    if timings is not None:  # last, so the whole call is inside the total
        total = time.perf_counter() - run_started
        timings.update(
            training_seconds=spent["training"],
            evaluation_seconds=spent["evaluation"],
            diagnostics_seconds=0.0,
            other_seconds=total - sum(spent.values()),
            total_seconds=total,
        )
    return record
