"""Geometry-Supported Residual Feature Selection (GSR-FS)."""

from math import ceil
from numbers import Integral, Real

import numpy as np
from scipy.optimize import lsq_linear, nnls
from scipy.sparse import csr_matrix
from scipy.special import xlogy


_EPS = 1e-12


def _sample_pairs(n_samples, max_pairs, rng):
    if n_samples * (n_samples - 1) // 2 <= max_pairs:
        return np.triu_indices(n_samples, k=1)

    # Each round matches every observation once, with a bye for odd sample counts.
    players = rng.permutation(n_samples)
    if n_samples % 2:
        players = np.append(players, -1)
    half = players.size // 2
    left = np.empty(max_pairs, dtype=np.intp)
    right = np.empty(max_pairs, dtype=np.intp)
    start = 0
    while start < max_pairs:
        first, second = players[:half], players[:half - 1:-1]
        valid = (first >= 0) & (second >= 0)
        first, second = first[valid], second[valid]
        take = min(first.size, max_pairs - start)
        left[start:start + take] = np.minimum(first[:take], second[:take])
        right[start:start + take] = np.maximum(first[:take], second[:take])
        start += take
        players[1:] = np.roll(players[1:], 1)
    return left, right


def _robust_scale(X):
    centered = X - np.median(X, axis=0)
    scale = 1.4826 * np.median(np.abs(centered), axis=0)
    lower, upper = np.percentile(X, [25, 75], axis=0)
    scale = np.where(scale > _EPS, scale, (upper - lower) / 1.349)
    scale = np.where(scale > _EPS, scale, X.std(axis=0))
    scale = np.where(scale > _EPS, scale, 1.0)
    return np.clip(centered / scale, -4.5, 4.5)


def _statistics(geometry, reference_root, incidence):
    pair_mass = geometry / (geometry.sum(axis=0) + _EPS)
    affinity = np.einsum("ij,ij->j", np.sqrt(pair_mass), reference_root)

    endpoint_mass = incidence @ geometry
    endpoint_mass /= endpoint_mass.sum(axis=0) + _EPS
    entropy = -xlogy(endpoint_mass, endpoint_mass + _EPS).sum(axis=0)
    coverage = np.exp(entropy) / incidence.shape[0]
    return affinity, coverage


def _effective_support(X, geometry, left, right, n_permutations, rng):
    profile = geometry / (geometry.sum(axis=0) + _EPS)
    reference = np.maximum(profile.sum(axis=1, keepdims=True) - profile, 0)
    reference /= max(X.shape[1] - 1, 1)
    reference_root = np.sqrt(reference / (reference.sum(axis=0) + _EPS))
    n_samples = X.shape[0]
    incidence = csr_matrix((np.ones(left.size * 2), (np.r_[left, right], np.tile(np.arange(left.size), 2))),
                           shape=(n_samples, left.size))

    observed_affinity, observed_coverage = _statistics(geometry, reference_root, incidence)
    null_affinity = np.empty((n_permutations, X.shape[1]))
    null_coverage = np.empty_like(null_affinity)
    for index in range(n_permutations):
        order = rng.permutation(n_samples)
        permuted = (X[order[left]] - X[order[right]]) ** 2
        null_affinity[index], null_coverage[index] = _statistics(permuted, reference_root, incidence)

    center = np.median(null_affinity, axis=0)
    spread = 1.4826 * np.median(np.abs(null_affinity - center), axis=0)
    spread = np.maximum(np.where(spread > _EPS, spread, null_affinity.std(axis=0, ddof=1)), _EPS)
    observed = np.maximum((observed_affinity - center) / spread, 0) * observed_coverage ** 2
    null = np.maximum((null_affinity - center) / spread, 0) * null_coverage ** 2
    return observed, null.max(axis=1)


def _select_geometry(geometry, support, limit, threshold):
    geometry /= np.linalg.norm(geometry, axis=0) + _EPS
    target_norms = np.sqrt(np.einsum("ij,ij->j", geometry, geometry) + _EPS)
    ranked = np.argsort(-support, kind="stable")
    available = np.ones(support.size, dtype=bool)
    selected = []
    for _ in range(limit):
        best_score = -1.0
        best_feature = support.size
        basis = geometry[:, selected] if selected else None
        for feature in ranked[available[ranked]]:
            score = support[feature]
            if score < best_score:  # Residual novelty only decreases effective support.
                break
            if score > 0 and basis is not None:
                target = geometry[:, feature]
                try:
                    residual = nnls(basis, target)[1]
                except (RuntimeError, np.linalg.LinAlgError):
                    residual = np.linalg.norm(lsq_linear(basis, target, bounds=(0, np.inf)).fun)
                score *= min(1.0, residual / target_norms[feature]) if residual > _EPS else 0.0
            if score > best_score or (score == best_score and feature < best_feature):
                best_score, best_feature = score, feature
        if threshold is not None and (best_score <= 0 or best_score < threshold):
            break
        selected.append(best_feature)
        available[best_feature] = False
    return np.asarray(selected, dtype=int)


def select_gsr_features(X, n_features, n_permutations, max_pairs, alpha, random_state):
    """Return the greedy order, marginal support, max-null cutoff and adjusted p-values."""
    n_samples, n_columns = X.shape
    if n_samples < 2:
        raise ValueError("GSR-FS requires at least two samples.")
    if n_features is not None and (isinstance(n_features, bool) or not isinstance(n_features, Integral)
                                   or not 1 <= n_features <= n_columns):
        raise ValueError(f"n_features must be None or an integer in [1, {n_columns}] for GSR-FS.")
    if isinstance(n_permutations, bool) or not isinstance(n_permutations, Integral) or n_permutations < 2:
        raise ValueError("n_permutations must be an integer of at least 2.")
    if isinstance(max_pairs, bool) or not isinstance(max_pairs, Integral) or max_pairs < 1:
        raise ValueError("max_pairs must be a positive integer.")
    if not isinstance(alpha, Real) or not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1).")

    pair_seed, permutation_seed = np.random.SeedSequence(random_state).spawn(2)
    left, right = _sample_pairs(n_samples, max_pairs, np.random.default_rng(pair_seed))
    X = _robust_scale(X)
    geometry = (X[left] - X[right]) ** 2
    support, max_null = _effective_support(X, geometry, left, right, n_permutations, np.random.default_rng(permutation_seed))
    threshold = np.sort(max_null)[ceil((n_permutations - 1) * (1 - alpha))]
    adjusted_p = (1 + (max_null[:, None] >= support).sum(axis=0)) / (n_permutations + 1)
    limit = n_columns if n_features is None else n_features
    order = _select_geometry(geometry, support, limit, threshold if n_features is None else None)
    return order, support, threshold, adjusted_p
