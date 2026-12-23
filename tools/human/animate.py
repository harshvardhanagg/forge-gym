"""Timing curves and small helpers for animation data."""
import numpy as np


def ramp(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def speed_curve(rise, fall, dip=0.0, dip_at=0.42, dip_width=0.14, n=400):
    """Progress 0..1 over normalised time for a lift phase. A dip slows the bar at the sticking point."""
    t = np.linspace(0, 1, n)
    v = ramp(t / rise) * ramp((1 - t) / fall) * (1 - dip * np.exp(-((t - dip_at) / dip_width) ** 2))
    s = np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2)])
    return lambda x: np.interp(x, t, s / s[-1])


def continuous(quats):
    q = np.array(quats, float)
    for i in range(1, len(q)):
        flip = (q[i] * q[i - 1]).sum(axis=1) < 0
        q[i, flip] *= -1
    return q
