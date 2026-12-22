"""High-bar back squat, solved from technique criteria and measured kinematics.

Sources: Myer 2014 (10.1519/SSC.0000000000000103), Comfort 2018 (10.1519/SSC.0000000000000398),
Larsen 2021 (10.3389/fspor.2021.719013), NSCA lifting proficiencies, NASM squat guide.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import check  # noqa: E402
from animate import export, ramp, speed_curve  # noqa: E402
from rig import Rig, axis_angle, rx, ry, two_bone, unit  # noqa: E402

UP = np.array([0.0, 1.0, 0.0])
BAR_RADIUS = 0.0145
MID_FOOT = 0.0695

STANCE = 0.205        # ankle distance from the midline: heels about shoulder-width
TOES_OUT = 18.0
GRIP = 0.365          # hand distance from the midline: just outside the shoulders
BAR_REST = np.array([0.0, 1.497, -0.068])

STANDING_KNEE = 5.0   # straight but not jammed
BOTTOM_KNEE = 126.0   # knee flexion at the bottom, degrees (Larsen 2021: 126 +/- 5)
SHIN_AT_BOTTOM = 25.5
SHIN_STANDING = 6.2


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)


def root(f, guess, reach, bounds, steps=18):
    """Zero of an increasing function, searching near a guess first."""
    lo, hi = max(guess - reach, bounds[0]), min(guess + reach, bounds[1])
    if f(lo) > 0 or f(hi) < 0:
        (lo, hi), steps = bounds, 28
    for _ in range(steps):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if f(mid) > 0 else (mid, hi)
    return (lo + hi) / 2


class Squat:
    def __init__(self, rig, **overrides):
        self.rig = rig
        self.p = dict(stance=STANCE, toes=TOES_OUT, grip=GRIP, knee_in=0.0, heel=0.0, round_back=0.0, shin=SHIN_AT_BOTTOM,
                      lean=0.0, gaze=1.0, breath=0.0, bar=BAR_REST)
        self.p.update(overrides)
        self.near = None

    def foot(self, s, heel=0.0):
        sign = 1 if s == 'L' else -1
        turn = ry(sign * (self.p['toes'] - self.rig.foot_yaw))
        ankle = np.array([sign * self.p['stance'], self.rig['foot.L'][1], 0.0])
        yaw = np.radians(sign * self.p['toes'])
        ahead = np.array([np.sin(yaw), 0, np.cos(yaw)])
        if heel:
            toe = ankle + turn @ (self.rig[f'toe3-1.{s}'] - self.rig[f'foot.{s}'])
            tip = axis_angle(np.cross(UP, ahead), heel)
            ankle, turn = toe + tip @ (ankle - toe), tip @ turn
        return ankle, turn, ahead

    def pose(self, hip_height, hip_z, lean, heel=0.0):
        rig, p = self.rig, self.p
        pelvis = rx(lean * 0.68 - p['round_back'] * 0.62)
        rig.start(np.array([0, hip_height, hip_z]), pelvis)
        self.knees = {}
        for s in 'LR':
            sign = 1 if s == 'L' else -1
            ankle, turn, ahead = self.foot(s, heel)
            self.knees[s] = rig.leg(s, ankle, turn, self.knee_pole(s, sign, ankle, ahead))
        chest = rx(lean - 3 + p['round_back'] * 0.62)
        look = lean * (0.42 if p['gaze'] else 0.9)
        rig.spine(chest, head=rx(look - 3))
        return chest

    def knee_pole(self, s, sign, ankle, ahead):
        """Point the knee so it travels in the vertical plane of the foot."""
        rig, hip = self.rig, self.rig.position(f'upperleg01.{s}')
        upper = np.linalg.norm(rig[f'lowerleg01.{s}'] - rig[f'upperleg01.{s}'])
        lower = np.linalg.norm(rig[f'foot.{s}'] - rig[f'lowerleg01.{s}'])
        outward = np.cross(UP, ahead)

        def off_line(extra):
            return (two_bone(hip, ankle, upper, lower, ry(sign * extra) @ ahead) - ankle) @ outward * sign + self.p['knee_in']

        line = np.linalg.norm(ankle - hip)
        flexion = 180 - np.degrees(np.arccos(np.clip((upper ** 2 + lower ** 2 - line ** 2) / (2 * upper * lower), -1, 1)))
        most = 21.0 * smooth(flexion / 62)
        lo, hi = -35.0, most
        if off_line(most) < 0:
            return ry(sign * most) @ ahead
        for _ in range(18):
            extra = (lo + hi) / 2
            lo, hi = (extra, hi) if off_line(extra) < 0 else (lo, extra)
        return ry(sign * extra) @ ahead

    def bar(self, chest):
        rig = self.rig
        return rig.position('spine01') + chest @ (self.p['bar'] - rig['spine01'])

    def shin(self, s='L'):
        ankle, _, ahead = self.foot(s)
        v = self.knees[s] - ankle
        return np.degrees(np.arctan2(v @ ahead, v[1]))

    def knee_flexion(self, s='L', heel=0.0):
        ankle, _, _ = self.foot(s, heel)
        a, b = self.knees[s] - self.rig.position(f'upperleg01.{s}'), ankle - self.knees[s]
        return np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1, 1)))

    def solve(self, hip_height, extra_lean=0.0, heel=0.0):
        """Find hip depth front-to-back and torso lean for this hip height."""
        mid = MID_FOOT * np.cos(np.radians(self.p['toes']))
        hip_z, lean = self.near or (0.0, 10.0)

        def shin_error(z):
            self.pose(hip_height, z, lean, heel)
            flexion = self.knee_flexion(heel=heel)
            want = SHIN_STANDING * (1 - smooth(flexion / 50)) + self.p['shin'] * (max(flexion, 0) / BOTTOM_KNEE) ** 1.2 + heel * 0.6
            return self.shin() - want

        def bar_error(angle):
            return self.bar(self.pose(hip_height, hip_z, angle, heel))[2] - mid

        for _ in range(30):
            hip_z = root(shin_error, hip_z, 0.03, (-0.55, 0.12))
            new = root(bar_error, lean, 4.0, (-5.0, 85.0))
            if abs(new - lean) < 0.004:
                break
            lean = new
        self.lean, self.hip_z, self.near = lean, hip_z, (hip_z, lean)
        return self.pose(hip_height, hip_z, lean + extra_lean, heel)

    def height_for(self, knee, lo, hi):
        """Hip height that gives this knee bend."""
        for _ in range(24):
            y = (lo + hi) / 2
            self.solve(y)
            lo, hi = (y, hi) if self.knee_flexion() > knee else (lo, y)
        return (lo + hi) / 2

    def range(self):
        """Hip heights for standing tall with soft knees, and for the bottom."""
        top = 0.98
        while True:
            self.near = (0.02, 9.0)
            self.solve(top)
            if self.knee_flexion() >= STANDING_KNEE:
                break
            top -= 0.0004
        return top, self.height_for(BOTTOM_KNEE, 0.3, 0.8)

    def arms(self, chest):
        rig, p = self.rig, self.p
        bar = self.bar(chest)
        for s in 'LR':
            sign = 1 if s == 'L' else -1
            rig.shoulder(s, chest, retract=13, elevate=1)
            grip = bar + np.array([sign * p['grip'], 0, 0])
            along = unit(chest @ unit([sign * 0.10, 1.0, -0.20]))
            palm = unit(chest @ unit([-sign * 0.12, 0.20, 1.0]))
            hand = rig.hand_rotation(s, along, palm)
            wrist = grip - along * 0.093 - palm * 0.0285
            self.elbow = rig.arm(s, wrist, hand, chest @ unit([sign * 0.50, -1, -0.42]))
            rig.grip(s, grip, np.array([1.0, 0, 0]), BAR_RADIUS)
        return bar


def angles(squat):
    """The numbers lifters are measured on, in degrees."""
    rig = squat.rig
    hip, knee = rig.position('upperleg01.L'), squat.knees['L']
    thigh = knee - hip
    trunk = rig.position('neck01') - (rig.position('upperleg01.L') + rig.position('upperleg01.R')) / 2
    return {
        'knee': squat.knee_flexion(), 'shin': squat.shin(),
        'thigh_below_level': np.degrees(np.arcsin((knee[1] - hip[1]) / np.linalg.norm(thigh))),
        'trunk': np.degrees(np.arctan2(trunk[2], trunk[1])),
        'hip': np.degrees(np.arccos(np.clip(unit(thigh) @ (rig.r('root') @ -UP), -1, 1))),
    }


FPS = 24
PHASES = [('brace', 0.0, 1.6), ('down', 1.6, 4.2), ('depth', 4.2, 4.45), ('drive', 4.45, 5.7), ('finish', 5.7, 6.6)]
DURATION = PHASES[-1][2]
DOWN, UP_CURVE = speed_curve(0.24, 0.32), speed_curve(0.17, 0.26, dip=0.38)


def depth_at(t):
    if t < 1.6:
        return 0.0
    if t < 4.2:
        return float(DOWN((t - 1.6) / 2.6))
    if t < 4.45:
        return 1.0
    return float(1 - UP_CURVE((t - 4.45) / 1.25)) if t < 5.7 else 0.0


def effort(group, depth, rising):
    """Illustrative share of effort: more on the way up, most just above the bottom."""
    hard = np.exp(-((depth - 0.68) / 0.34) ** 2)
    if group == 'quads':
        return 0.30 + (0.70 * max(hard, depth * 0.8) if rising else 0.38 * depth)
    if group == 'glutes':
        return 0.22 + (0.78 * hard if rising else 0.30 * depth)
    if group == 'adductors':
        return 0.20 + (0.80 * max(hard, depth * 0.9) if rising else 0.32 * depth)
    if group == 'erectors':
        return 0.45 + 0.55 * depth * (1.0 if rising else 0.8)
    return 0.5 + 0.4 * depth


def take(rig, top, bottom, mistake=None):
    out = {'quats': [], 'root': [], 'bar': [], 'metrics': {k: [] for k in (
        'depth', 'knee', 'trunk', 'thigh', 'breath', 'quads', 'glutes', 'adductors', 'erectors', 'other')}}
    near = (0.02, 9.0)
    for i in range(int(round(DURATION * FPS)) + 1):
        t = i / FPS
        depth, rising = depth_at(t), 4.3 < t < 5.7
        squat, extra, heel, height = Squat(rig), 0.0, 0.0, top + (bottom - top) * depth
        up = np.clip((t - 4.45) / 1.25, 0, 1)
        if mistake == 'knees':
            late = ramp((depth - 0.35) / 0.4) * (1.0 if t > 4.2 else 0.55)
            squat.p['knee_in'] = 0.085 * late
        elif mistake == 'heels':
            heel = 13.0 * ramp((depth - 0.45) / 0.45)
            squat.p['shin'] += 5 * ramp((depth - 0.4) / 0.5)
        elif mistake == 'hips':
            surge = np.sin(np.pi * np.clip(up / 0.78, 0, 1)) ** 1.4 if t > 4.45 else 0.0
            extra, height = 24 * surge, height + 0.085 * surge
        elif mistake == 'back':
            squat.p['round_back'] = 34 * ramp((depth - 0.30) / 0.5)
        squat.near = near
        chest = squat.solve(height, extra_lean=extra, heel=heel)
        near = squat.near
        bar = squat.arms(chest)
        numbers = angles(squat)
        quats, root = rig.locals()
        out['quats'].append(quats)
        out['root'].append(root)
        out['bar'].append(bar)
        breath = ramp((t - 0.25) / 1.1) * (1 - ramp((t - 5.15) / 1.0))
        values = {'depth': depth, 'knee': numbers['knee'], 'trunk': numbers['trunk'], 'thigh': numbers['thigh_below_level'], 'breath': breath}
        values.update({g: effort(g, depth, rising) for g in ('quads', 'glutes', 'adductors', 'erectors', 'other')})
        for k, v in values.items():
            out['metrics'][k].append(v)
    return out


if __name__ == '__main__':
    from build_human import build
    _, _, _, meta, _ = build()
    rig = Rig(meta)
    top, bottom = Squat(rig).range()
    takes = {'good': take(rig, top, bottom)}
    for name in ('knees', 'heels', 'hips', 'back'):
        takes[name] = take(rig, top, bottom, name)
    good = takes['good']['metrics']
    low = int(np.argmax(good['depth']))
    print(f"standing: knee {good['knee'][0]:.0f}, trunk {good['trunk'][0]:.0f}; hips travel {(top - bottom) * 100:.0f} cm")
    print(f"bottom: knee {good['knee'][low]:.0f}, trunk {good['trunk'][low]:.0f}, thigh {good['thigh'][low]:.0f} below level, "
          f"steepest trunk {max(good['trunk']):.0f}, bar drift {np.ptp(np.array(takes['good']['bar'])[:, 2]) * 1000:.1f} mm")
    print('checks on the good rep:')
    if not check.squat(rig, takes['good'], FPS, TOES_OUT, MID_FOOT):
        raise SystemExit('the good rep failed its checks')
    export('squat.bin', FPS, takes, {'phases': PHASES, 'duration': DURATION, 'midFoot': [STANCE, MID_FOOT, TOES_OUT]})
