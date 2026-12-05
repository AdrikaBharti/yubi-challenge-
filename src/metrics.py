"""Tools to measure how good our predictions and ranges are."""
import numpy as np


def mae(y_true, y_pred):
    """Mean Absolute Error: on average, how far off is the point guess (in bps)?"""
    return float(np.mean(np.abs(y_true - y_pred)))


def coverage(y_true, lo, hi):
    """Fraction of true values that landed inside [lo, hi]. Promise 90% -> want ~0.90."""
    return float(np.mean((y_true >= lo) & (y_true <= hi)))


def mean_width(lo, hi):
    """Average range width. Smaller = sharper. Only meaningful if coverage is honest."""
    return float(np.mean(hi - lo))