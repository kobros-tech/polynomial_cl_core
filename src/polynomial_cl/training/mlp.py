# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Plain SGD for the ER-MLP model of ``polynomial_cl.models.mlp`` (NumPy only).

``fit_task_mlp`` is the counterpart of ``fit_task`` in ``training.multiclass`` and follows its
conventions, so that the two models see the same training pool and the same mini-batches:

* the current experience's rows and the replay rows are **concatenated** (replay after the
  current rows) into one pool for this call only;
* the softmax competition and the gradient are restricted to ``eligible_classes``;
* one ``numpy`` Generator, seeded with ``seed``, serves every epoch; every epoch makes
  ``ceil(rows / batch_size)`` updates;
* ``epoch_sampler=None`` shuffles all rows every epoch and reads each once; otherwise it is the
  callable ``epoch_sampler(label_columns, n_updates, batch_size, rng)`` that
  ``polynomial_cl.continual.sampling.epoch_sampler`` returns for a policy name (this module
  never imports ``continual``: the sampler is injected);
* ``stats``, if given, receives the same sampling accounting as ``fit_task``.

The optimiser is plain SGD on the batch-mean cross-entropy: no momentum, no weight decay.
A loss or weights that become non-finite raise ``TrainingDiverged``; a diverged run has no
valid result and is never returned as one.
"""

from __future__ import annotations

import numpy as np

from ..models.mlp import MLPParams, loss_and_gradients


class TrainingDiverged(RuntimeError):
    """The loss or the weights became non-finite; the run has no valid result."""


def fit_task_mlp(
    params: MLPParams,
    features: np.ndarray,
    labels: np.ndarray,
    replay_features: np.ndarray,
    replay_labels: np.ndarray,
    *,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    seed: int,
    eligible_classes: np.ndarray,
    epoch_sampler=None,
    stats: dict | None = None,
) -> MLPParams:
    """Train on the current task's examples plus replay examples; ``params`` is updated in place.

    ``eligible_classes`` (sorted, unique) are the classes in play; every label must belong to
    them, and the head columns of all other classes are neither read nor changed. Returns
    ``params``.
    """
    if features.ndim != 2 or len(features) == 0:
        raise ValueError("features must be a non-empty 2D array")
    if features.shape[1] != params.weights[0].shape[0]:
        raise ValueError("features must have one column per model input")
    if labels.shape != (len(features),):
        raise ValueError("labels must have one entry per feature row")
    if len(replay_labels):
        if replay_features.ndim != 2 or replay_features.shape[1] != features.shape[1]:
            raise ValueError("replay_features must match the current feature dimension")
        if replay_labels.shape != (len(replay_features),):
            raise ValueError("replay labels must match replay feature rows")
        features = np.concatenate((features, replay_features), axis=0)
        labels = np.concatenate((labels, replay_labels), axis=0)
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    n_outputs = params.weights[-1].shape[1]
    eligible = np.asarray(eligible_classes, dtype=np.int64)
    if (
        eligible.ndim != 1
        or len(eligible) == 0
        or np.any(eligible < 0)
        or np.any(eligible >= n_outputs)
        or np.any(np.diff(eligible) <= 0)
    ):
        raise ValueError("eligible_classes must be sorted, unique, and in range")
    labels = labels.astype(np.int64, copy=False)
    if not np.isin(labels, eligible).all():
        raise ValueError("labels must belong to eligible_classes")
    features = np.asarray(features, dtype=params.weights[0].dtype)

    label_columns = np.searchsorted(eligible, labels)
    rng = np.random.default_rng(seed)
    n_updates_per_epoch = -(-len(labels) // batch_size)
    drawn = np.zeros(n_outputs, dtype=np.int64)
    n_updates = 0

    def batches():
        for _ in range(epochs):
            if epoch_sampler is None:
                order = rng.permutation(len(labels))
                for start in range(0, len(labels), batch_size):
                    yield order[start : start + batch_size]
            else:
                yield from epoch_sampler(
                    label_columns, n_updates_per_epoch, batch_size, rng
                )

    # Overflow and invalid values are reported as divergence, not as warnings.
    with np.errstate(over="ignore", invalid="ignore"):
        for batch in batches():
            yb = label_columns[batch]
            drawn += np.bincount(eligible[yb], minlength=n_outputs)
            loss, grad_w, grad_b = loss_and_gradients(
                params, features[batch], yb, eligible
            )
            if not np.isfinite(loss):
                raise TrainingDiverged(f"non-finite loss at update {n_updates}")
            for w, g in zip(params.weights, grad_w):
                w -= learning_rate * g
            if params.use_bias:
                for b, g in zip(params.biases, grad_b):
                    b -= learning_rate * g
            n_updates += 1
    if not all(np.all(np.isfinite(a)) for a in params.arrays()):
        raise TrainingDiverged("non-finite weights after training")
    if stats is not None:
        stats["samples_drawn_by_class"] = drawn.tolist()
        stats["n_updates"] = n_updates
        stats["examples_processed"] = int(drawn.sum())
        stats["examples_available"] = int(epochs * len(labels))
        stats["mean_batch_composition"] = (drawn / n_updates).tolist()
        stats["pool_sizes_by_class"] = np.bincount(
            eligible[label_columns], minlength=n_outputs
        ).tolist()
    return params
