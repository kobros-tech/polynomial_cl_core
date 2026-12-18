# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""A small ReLU network with one softmax head: the model of the ER-MLP baseline (NumPy only).

The network maps the projected inputs directly to ten class logits::

    n_inputs -> hidden[0] -> ... -> hidden[-1] -> 10        (ReLU after every hidden layer)

``hidden=()`` is a linear softmax head (with a bias unless ``use_bias=False``). It takes the
raw projected inputs, not the polynomial features, and shares nothing with the polynomial
head in ``polynomial_cl.models.multiclass`` except the prediction rule: ``predict`` of that
module is applied to the logits of this one, so only the classes in play compete.

Two properties of the class-incremental protocol live here, as they do for the polynomial
head, because they are properties of the model's outputs:

* **Class eligibility.** ``loss_and_gradients`` takes the softmax over the ``eligible`` output
  columns only. The gradient of every other column is exactly zero, so no update can move the
  output weights of a class that has not been introduced yet.
* **Fixed output width.** All ten output columns exist from the start; nothing is expanded.

Initialisation is He-normal for the hidden layers, ``1 / sqrt(fan_in)`` for the head and zero
biases. Its generator is ``SeedSequence([seed, 7919])``, separate from every batching
generator (those are seeded with ``seed + experience``), so initialisation and sampling
cannot interfere. The optimiser is in ``polynomial_cl.training.mlp``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_OUTPUTS = 10
_INIT_STREAM = 7919  # second entry of the initialisation SeedSequence


@dataclass
class MLPParams:
    """Layer parameters; ``weights[l]`` is ``(fan_in, fan_out)``, the last one is the head."""

    weights: list
    biases: list
    use_bias: bool = (
        True  # False: no bias is read, updated or counted (bias-free core head)
    )

    def arrays(self):
        """Every parameter array, weights first (the order the optimiser updates them in)."""
        return [*self.weights, *self.biases]

    @property
    def n_parameters(self) -> int:
        """Number of trainable parameters (biases count only when they are used)."""
        biases = sum(b.size for b in self.biases) if self.use_bias else 0
        return int(sum(w.size for w in self.weights) + biases)


def _check_hidden(hidden):
    try:
        hidden = tuple(hidden)
    except TypeError:
        raise ValueError("hidden must be a sequence of positive integers") from None
    if not all(
        isinstance(h, (int, np.integer)) and not isinstance(h, bool) and h >= 1
        for h in hidden
    ):
        raise ValueError("hidden must be a sequence of positive integers")
    return tuple(int(h) for h in hidden)


def init_params(
    hidden,
    seed: int,
    *,
    n_inputs: int,
    n_outputs: int = N_OUTPUTS,
    dtype=np.float32,
    use_bias: bool = True,
    zero: bool = False,
) -> MLPParams:
    """New parameters: He-normal hidden layers, ``1/sqrt(fan_in)`` head, zero biases.

    ``zero=True`` gives an all-zero model (used to compare with the zero-initialised
    polynomial head). The result depends on ``hidden``, ``seed`` and ``n_inputs`` only.
    """
    hidden = _check_hidden(hidden)
    if not isinstance(n_inputs, (int, np.integer)) or n_inputs < 1:
        raise ValueError("n_inputs must be a positive integer")
    if not isinstance(n_outputs, (int, np.integer)) or n_outputs < 1:
        raise ValueError("n_outputs must be a positive integer")
    sizes = [int(n_inputs), *hidden, int(n_outputs)]
    rng = np.random.default_rng(np.random.SeedSequence([seed, _INIT_STREAM]))
    weights, biases = [], []
    for layer, (fan_in, fan_out) in enumerate(zip(sizes[:-1], sizes[1:])):
        last = layer == len(sizes) - 2
        std = np.sqrt((1.0 if last else 2.0) / fan_in)
        w = (
            np.zeros((fan_in, fan_out))
            if zero
            else rng.normal(0.0, std, (fan_in, fan_out))
        )
        weights.append(w.astype(dtype))
        biases.append(np.zeros(fan_out, dtype=dtype))
    return MLPParams(weights, biases, bool(use_bias))


def logits(
    params: MLPParams, features: np.ndarray, n_classes: int | None = None
) -> np.ndarray:
    """Class logits; with ``n_classes`` only the first output columns (the eligible classes).

    ``n_classes`` selects the head columns before the product, as ``models.multiclass.logits``
    does. Predict with ``models.multiclass.predict(logits(...))``.
    """
    activation = features
    for w, b in zip(params.weights[:-1], params.biases[:-1]):
        activation = np.maximum(activation @ w + (b if params.use_bias else 0), 0)
    head, bias = params.weights[-1], params.biases[-1]
    if n_classes is not None:
        head, bias = head[:, :n_classes], bias[:n_classes]
    return activation @ head + (bias if params.use_bias else 0)


def loss_and_gradients(params: MLPParams, x, y_columns, eligible):
    """Mean cross-entropy over the ``eligible`` output columns and its exact gradients.

    ``y_columns`` indexes into ``eligible`` (the label's position among the eligible classes).
    Returns ``(loss, grad_weights, grad_biases)``, parallel to ``params.weights`` and
    ``params.biases``; the gradient of every non-eligible head column is exactly zero.
    """
    n_layers = len(params.weights)
    activations, pre = [x], []
    a = x
    for w, b in zip(params.weights[:-1], params.biases[:-1]):
        z = a @ w + (b if params.use_bias else 0)
        pre.append(z)
        a = np.maximum(z, 0)
        activations.append(a)
    w_out = params.weights[-1][:, eligible]
    scores = a @ w_out + (params.biases[-1][eligible] if params.use_bias else 0)
    shifted = scores - scores.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    rows = np.arange(len(y_columns))
    loss = float(-np.mean(log_probs[rows, y_columns]))
    d_scores = np.exp(log_probs)
    d_scores[rows, y_columns] -= 1.0
    d_scores /= len(y_columns)

    grad_w = [np.zeros_like(w) for w in params.weights]
    grad_b = [np.zeros_like(b) for b in params.biases]
    grad_w[-1][:, eligible] = a.T @ d_scores
    if params.use_bias:
        grad_b[-1][eligible] = d_scores.sum(axis=0)
    d_a = d_scores @ w_out.T
    for layer in range(n_layers - 2, -1, -1):
        d_z = d_a * (pre[layer] > 0)
        grad_w[layer] = activations[layer].T @ d_z
        if params.use_bias:
            grad_b[layer] = d_z.sum(axis=0)
        d_a = d_z @ params.weights[layer].T
    return loss, grad_w, grad_b
