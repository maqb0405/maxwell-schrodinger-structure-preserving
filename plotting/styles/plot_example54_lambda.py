"""Axis scaling for the two Example 5.4 multiplier plots."""

import math

import numpy as np


def scaled_limits(values, scale):
    scaled = values / scale
    ymin = float(np.min(scaled))
    ymax = float(np.max(scaled))
    pad = max(0.08 * (ymax - ymin), 1.0)
    lo = math.floor((ymin - pad) / 5.0) * 5.0
    hi = math.ceil((ymax + pad) / 5.0) * 5.0
    if lo == hi:
        lo -= 5.0
        hi += 5.0
    return lo * scale, hi * scale


def choose_scale(values):
    max_abs = float(np.max(np.abs(values)))
    if max_abs == 0.0:
        return 1.0
    return 10.0 ** math.floor(math.log10(max_abs))
