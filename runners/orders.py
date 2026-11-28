"""Halving-step pairs and triples for the manuscript self-convergence tables."""
import math


def halving_pairs(levels):
    levels = sorted(levels, reverse=True)
    for coarse in levels:
        matches = [fine for fine in levels if math.isclose(coarse, 2 * fine, rel_tol=1e-12)]
        if len(matches) > 1:
            raise ValueError("Duplicate time-step levels")
        if matches:
            yield coarse, matches[0]


def halving_triples(levels):
    pairs = dict(halving_pairs(levels))
    for coarse, fine in pairs.items():
        if fine in pairs:
            yield coarse, fine, pairs[fine]
