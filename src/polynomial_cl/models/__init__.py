# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Prediction models on the shared polynomial foundation (``polynomial_cl.features``).

* ``binary``: the binary polynomial logistic model (one score, sigmoid, 0/1 labels).
* ``multiclass``: the softmax head used by class-incremental learning, a plain
  ``(n_features, n_classes)`` coefficient array with its logits, class-eligible prediction
  rule and zero-initialised expansion as functions.
* ``mlp``: the ReLU network of the ER-MLP baseline (raw projected inputs, one ten-way softmax
  head), with its masked cross-entropy and gradients. It is predicted with
  ``multiclass.predict``.

``binary`` and ``multiclass`` are independent: neither imports the other, and class-incremental
code uses only ``multiclass`` and ``mlp``. Their optimisers are in ``polynomial_cl.training``.
"""
