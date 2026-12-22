"""Writes an exercise animation: quaternion tracks for the bones that move, constants for the rest."""
import json
import os

import numpy as np

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'form', 'data'))


def ramp(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def speed_curve(rise, fall, dip=0.0, dip_at=0.42, dip_width=0.14, n=400):
    """Progress 0..1 over normalised time for a lift phase. A dip slows the bar at the sticking point."""
    t = np.linspace(0, 1, n)
    v = ramp(t / rise) * ramp((1 - t) / fall) * (1 - dip * np.exp(-((t - dip_at) / dip_width) ** 2))
    s = np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2)])
    return lambda x: np.interp(x, t, s / s[-1])


def export(name, fps, takes, meta):
    """takes: {take name: {'quats': F x B x 4, 'root': F x 3, 'bar': F x 3, 'metrics': {..: F}}}"""
    stacks = {k: continuous(v['quats']) for k, v in takes.items()}
    first = next(iter(stacks.values()))
    spread = np.max([np.abs(q - first[:1]).max(axis=(0, 2)) for q in stacks.values()], axis=0)
    moving = np.where(spread > 2e-4)[0]
    blob, header = bytearray(), {**meta, 'fps': fps, 'moving': moving.tolist(), 'still': first[0].round(5).tolist(), 'takes': {}}

    def put(array):
        while len(blob) % 4:
            blob.append(0)
        start = len(blob)
        blob.extend(array.tobytes())
        return start

    for key, take in takes.items():
        frames = len(take['quats'])
        header['takes'][key] = {
            'frames': frames,
            'quats': put(np.round(stacks[key][:, moving] * 32767).astype('<i2')),
            'root': put(np.asarray(take['root'], '<f4')),
            'bar': put(np.asarray(take['bar'], '<f4')),
            'metrics': {m: put(np.asarray(v, '<f4')) for m, v in take['metrics'].items()},
        }
    text = json.dumps(header, separators=(',', ':')).encode()
    text += b' ' * (-(len(text) + 8) % 4)
    target = os.path.join(OUT, name)
    with open(target, 'wb') as handle:
        handle.write(b'FRG1' + len(text).to_bytes(4, 'little') + text + bytes(blob))
    print(f'{name}: {os.path.getsize(target) / 1024:.0f} KB, {len(moving)} moving bones, {list(takes)}')


def continuous(quats):
    q = np.array(quats, float)
    for i in range(1, len(q)):
        flip = (q[i] * q[i - 1]).sum(axis=1) < 0
        q[i, flip] *= -1
    return q
