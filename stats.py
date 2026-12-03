"""Uncertainty estimates for comparing models on the same test examples."""
import random


def bootstrap_ci(values, rounds=2000, seed=0):
    """95% percentile bootstrap interval for the mean."""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]
