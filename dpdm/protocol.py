"""Shared history sampling and cache identity."""

import hashlib

import numpy as np

SHOTS = 4


def select(rows, split):
    return np.array([i for i, r in enumerate(rows) if r.split == split])


def sample(rows, seed):
    return np.random.default_rng(seed).permutation(select(rows, "history"))


def fingerprint(rows):
    return hashlib.sha256(repr(rows).encode()).hexdigest()
