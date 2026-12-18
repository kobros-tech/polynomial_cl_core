# Copyright (c) 2026 Mohamed Alkobrosli
# SPDX-License-Identifier: MIT

"""Optimisers. ``training.binary`` trains the binary model; ``training.multiclass`` trains the
softmax head (``polynomial_cl.models.multiclass``) of the class-incremental experiments;
``training.mlp`` trains the ER-MLP baseline network (``polynomial_cl.models.mlp``) with plain
SGD. They share no trainer because their loss, outputs and update semantics differ.
"""
