"""Physical sanity checks every exercise has to pass before it ships."""
import numpy as np

from rig import from_quat


def world(rig, quats, root):
    pos, rot = np.empty_like(rig.rest), np.empty((len(rig.names), 3, 3))
    for i, p in enumerate(rig.parents):
        local = from_quat(quats[i])
        rot[i] = local if p < 0 else rot[p] @ local
        pos[i] = root if p < 0 else pos[p] + rot[p] @ (rig.rest[i] - rig.rest[p])
    return pos, rot


def report(label, value, limit, unit, ok=None):
    good = value <= limit if ok is None else ok
    print(f"  {'ok  ' if good else 'FAIL'} {label}: {value:.2f} {unit} (limit {limit} {unit})")
    return good


def common(rig, take, fps):
    """Checks that apply to any exercise."""
    frames = [world(rig, q, r) for q, r in zip(take['quats'], take['root'])]
    pos, rot = np.array([f[0] for f in frames]), np.array([f[1] for f in frames])
    step = np.einsum('fbij,fbij->fb', rot[1:], rot[:-1])
    turn = np.degrees(np.arccos(np.clip((step - 1) / 2, -1, 1)))
    worst = np.unravel_index(turn.argmax(), turn.shape)
    results = [report(f'fastest joint turn per frame ({rig.names[worst[1]]} at {worst[0] / fps:.2f} s)', turn.max(), 14, 'deg')]
    left = [i for i, n in enumerate(rig.names) if n.endswith('.L')]
    right = [rig.id[rig.names[i][:-1] + 'R'] for i in left]
    mirror = np.abs(pos[:, left] * [-1, 1, 1] - pos[:, right]).max() * 1000
    results.append(report('left/right difference', mirror, 3, 'mm'))
    return pos, rot, results


def squat(rig, take, fps, toes, mid_foot):
    pos, rot, results = common(rig, take, fps)
    at = lambda n: pos[:, rig.id[n]]  # noqa: E731
    bar = np.array(take['bar'])
    results.append(report('foot slip', np.ptp(at('foot.L'), axis=0).max() * 1000, 0.5, 'mm'))
    hand = at('wrist.L') - bar
    results.append(report('grip slip along the bar', np.ptp(hand[:, 0]) * 1000, 1, 'mm'))
    results.append(report('hand to bar distance change', np.ptp(np.linalg.norm(hand[:, 1:], axis=1)) * 1000, 1, 'mm'))
    line = mid_foot * np.cos(np.radians(toes))
    results.append(report('bar away from mid-foot', np.abs(bar[:, 2] - line).max() * 1000, 5, 'mm'))
    knee, ankle, hip = at('lowerleg01.L'), at('foot.L'), at('upperleg01.L')
    a, b = knee - hip, ankle - knee
    flexion = np.degrees(np.arccos(np.clip((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1), -1, 1)))
    yaw = np.radians(toes)
    off = (knee - ankle) @ np.array([np.cos(yaw), 0, -np.sin(yaw)])
    results.append(report('knee off the toe line once bent', np.abs(off[flexion > 60]).max() * 100, 1.5, 'cm'))
    drop = (knee[:, 1] - hip[:, 1]).max() * 100
    results.append(report('hip below knee at the bottom', drop, 12, 'cm', 0 < drop < 12))
    shin = rot[:, rig.id['lowerleg01.L'], :, 2]
    results.append(report('shin facing forward (worst)', shin[:, 2].min(), 0.7, '', shin[:, 2].min() > 0.7))
    return all(results)
