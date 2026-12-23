"""Chest work with dumbbells: the flat and incline presses, and the pullover."""
import numpy as np

from body import LEFT, SIDES, UP, UPRIGHT, mix, slerp_dir, smooth
from gear import Gear
from gym import bench, dumbbell
from moves.base import LYING, LYING_LABELS, fault, press_hand
from moves.curls import fingers_together, flat_bell
from moves.presses import PAD, SPINE, Flat, Incline, arm_arc, held, pin
from moves.pushdowns import thumb_to
from rig import axis_angle, rx, ry, rz, two_bone, unit
from studio import Exercise, Rep


def toward(a, b, degrees):
    """Turn direction `a` this far towards `b`."""
    return axis_angle(np.cross(a, b), degrees) @ a


def numbers_clear(height, *arc):
    """The elbow's number above his thighs, where no part of the rep crosses it, and the upper arm's angle on an arc wide enough to clear the arm."""
    return [{'t': 'tag', 'at': [0.3, height, 0.0], 'text': 'Elbow {elbow}°', 'view': 'side', 'side': 1}, *({**g, 'r': 0.25} for g in arc)]


class DumbbellPress(Exercise):
    """A dumbbell in each hand. The elbows swing down and out from the shoulders while the forearms stay upright under the weights."""

    clock = Rep('lower-first', ready=0.8, first=2.5, hold=0.3, second=1.5, dip=0.3)
    views = {**LYING, 'quarter': {'azimuth': 40, 'polar': 56}, 'back': {'azimuth': 0, 'polar': 68}}
    labels = {'front': 'Top', 'back': 'Feet end'}
    kg, bend = 20, 5.0           # the dumbbells, and how far the elbows stay bent at the top
    # out: upper arm to body, seen square-on to the chest. drop: how far below level the upper arms end. turn: the handles' angle to the
    # shoulder line. tip: forearms leaning outwards. lean: straight arms leaning towards the feet. ahead: the right arm's lead.
    # roll: of the ribs, to the left.
    arms = dict(out=55.0, drop=20.0, turn=20.0, tip=0.0, lean=0.0, ahead=0.0, roll=0.0)
    paths = [{'t': 'path', 'group': 'bellL'}, {'t': 'path', 'group': 'bellR', 'view': 'front'}]
    upright = {'t': 'line', 'a': 'lowerarm01.*', 'b': {'bone': 'lowerarm01.*', 'p': [0, 0.44, 0], 'world': 1}, 'view': 'front', 'both': 1}
    stacked = {'t': 'tag', 'at': {'bone': 'wrist.*', 'p': [0, 0.22, 0], 'world': 1}, 'text': 'Wrists over elbows', 'view': 'side', 'side': 1, 'from': 0.7, 'tone': 'brass'}

    def setup(self, b):
        self.gear = Gear()
        self.bench(b, self.gear)
        for s, _ in SIDES:
            dumbbell(self.gear.group(f'bell{s}'), self.kg)

    def pose(self, b, u, t, k):
        places = self.lay(b, k)
        if k.roll:
            b.chest = rz(-k.roll) @ b.chest
            b.spine(b.chest, head=b.r('head'))
        for s, sign in SIDES:
            down = u - k.ahead * (s == 'R')
            pin(b, 1 - down)
            places[f'bell{s}'] = self.press(b, s, sign, down, k)
        return places

    @staticmethod
    def bottom(sign, k):
        """Where an upper arm points at the bottom of the rep."""
        out, pad = np.radians(k.out), rx(k.get('back', 0.0))
        along, face = pad @ np.array([sign * np.sin(out), 0, np.cos(out)]), pad @ UP
        tilt = np.arctan2(-along[1], face[1]) - np.arcsin(np.sin(np.radians(k.drop)) / np.hypot(along[1], face[1]))
        return along * np.cos(tilt) + face * np.sin(tilt)

    def press(self, b, s, sign, u, k):
        """Pose one arm, `u` of the way down. Returns where its dumbbell is."""
        top, low = unit([-0.03 * sign, 1, np.tan(np.radians(k.lean))]), self.bottom(sign, k)
        # Half way between an even turn of the arm and an even drop of the weight.
        near, far = self.bend / 2, np.degrees(np.arccos(top @ low))
        level = np.degrees(np.arccos(mix(np.cos(np.radians(near)), np.cos(np.radians(far)), u)))
        upper = toward(top, low, (mix(near, far, u) + level) / 2)
        fore = slerp_dir(toward(top, low, -near), rz(-sign * k.tip) @ UP, smooth(u / 0.35))
        turn = rz(-sign * k.tip * 0.5) @ ry(-sign * k.turn)
        along, palm = (turn @ v for v in press_hand(12))
        point = b.blade(s, upper) + upper * b.upper + fore * b.fore + along * (b.HAND - 0.02) + palm * (b.PALM + 0.0165)
        b.hold(s, point, turn @ LEFT, along, palm, upper - fore + 0.05 * unit(low * [1, 0, 1]), radius=0.0165, deep=0.02)
        fingers_together(b, s)
        return point, turn @ rz(-90)

    def measure(self, b, u, t):
        upper = rx(-self.defaults.get('back', 0.0)) @ (b.position('lowerarm01.L') - b.position('upperarm01.L'))
        return {'elbow': b.elbow_angle('L'), 'out': np.degrees(np.arctan2(upper[0], upper[2])), 'knee': b.knee_angle('L'), 'wrist': b.wrist_bend('L')}


class DumbbellBenchPress(Flat, DumbbellPress):
    id = 'dumbbell-bench-press'
    defaults = {**Flat.posture, **DumbbellPress.arms, 'drop': 26.0}
    numbers = [('{out:far}°', 'upper arm to body'), ('{elbow:max}°', 'elbow bend at the bottom'), ('2.5 s', 'lowering'), ('1.5 s', 'pressing')]
    show = {'wide': {'view': 'back', 'mark': ['wrist.L', 'wrist.R']}, 'flare': {'view': 'front', 'mark': ['lowerarm01.L', 'lowerarm01.R']}, 'uneven': {'view': 'back', 'mark': ['wrist.R']}}
    mistakes = {
        'wide': lambda u, t, ex: {'tip': 28 * smooth((u - 0.3) / 0.6)},
        'flare': lambda u, t, ex: {'out': 55 + 33 * held(t, ex)},
        'uneven': lambda u, t, ex: ex.lopsided(u, t),
    }
    guides = [
        *DumbbellPress.paths, DumbbellPress.upright,
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['wide', 'flare', 'uneven']},
        {'t': 'line', 'a': {'group': 'bellL'}, 'b': {'group': 'bellR'}, 'view': 'front', 'take': 'uneven'},
        DumbbellPress.stacked, *numbers_clear(1.04, *arm_arc(45, 65, takes=('good', 'flare'))),
        fault('wide', 'Wrists outside elbows', 'lowerarm01.*', 'front', begin=0.5), fault('flare', 'Elbows too wide', 'lowerarm01.*', 'front', begin=0.5),
        fault('uneven', 'One arm ahead', {'mid': [{'group': 'bellL'}, {'group': 'bellR'}]}, 'front'),
    ]

    def lopsided(self, u, t):
        """The right arm finishes the press half a second early, and the ribs roll to the left under the slower one."""
        _, start, end = self.clock.phases[3]
        ahead = u - 1 + self.clock.curves[1](np.clip((t - start) / (end - start - 0.5), 0, 1)) if t > start else 0.0
        return {'ahead': ahead, 'roll': 8 * smooth(ahead / 0.28)}


class InclineDumbbellPress(Incline, DumbbellPress):
    id = 'incline-dumbbell-press'
    kg = 18
    views = {**DumbbellPress.views, 'front': {'azimuth': 0, 'polar': 32}, 'back': {'azimuth': 0, 'polar': 74}}
    defaults = {**Incline.posture, **DumbbellPress.arms, 'out': 45.0, 'drop': 30.0, 'turn': 25.0}
    include = [[0, 1.68, -0.25]]            # room for the dumbbells when the bench is too steep
    numbers = [('{bench:max}°', 'bench angle'), ('{out:far}°', 'upper arm to body'), ('2.5 s', 'lowering'), ('1.5 s', 'pressing')]
    show = {'steep': {'mark': ['spine02']}, 'arch': {'mark': ['spine04']}, 'drift': {'mark': ['wrist.L']}}
    mistakes = {
        'steep': lambda u, t, ex: {'back': 60.0},
        'arch': lambda u, t, ex: {'arch': 16 + 28 * smooth((t - 3.5) / 0.5) * (1 - smooth((t - 4.5) / 0.55))},
        'drift': lambda u, t, ex: {'lean': 16.0},
    }
    guides = [
        *DumbbellPress.paths, DumbbellPress.upright,
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['drift']},
        {'t': 'bones', 'ids': SPINE, 'view': 'side', 'take': 'arch', 'fault': ['arch']},
        DumbbellPress.stacked, *numbers_clear(1.24, *arm_arc(35, 55, 30)),
        fault('steep', 'Bench too steep', {'group': 'back', 'p': [0, -0.1, -0.5]}, side=-1), fault('arch', 'Back lifts off', {'bone': 'spine04', 'p': [0, 0.30, 0.05], 'world': 1}),
        fault('drift', 'Drifting forward', 'wrist.*'),
    ]

    def measure(self, b, u, t):
        return {**super().measure(b, u, t), 'bench': self.posture['back']}


class DumbbellPullover(Flat, Exercise):
    """One upright dumbbell held up by both palms. The hands never change their hold, so it hangs straight while the arms swing over."""

    id = 'dumbbell-pullover'
    clock = Rep('lower-first', ready=0.8, first=3.0, hold=0.3, second=1.5, dip=0.3)
    views, labels, first_view = LYING, LYING_LABELS, 'side'
    limits = {'wrist': 85}          # the palms stay level under the weight, so upright forearms bend the wrists right back
    # near, far: the line from shoulder to wrist at each end, back from vertical. wing: elbows turned outwards from pointing at the feet.
    defaults = {**Flat.posture, 'arch': 16.0, 'near': -7.5, 'far': 77.0, 'bend': 25.0, 'wing': 18.0}
    numbers = [('{swing:max}°', 'arm swing'), ('{elbow:max}°', 'elbow bend, fixed'), ('3 s', 'lowering'), ('1.5 s', 'pulling over')]
    inwards = 8.0                   # how far the fingers turn in, so the hands make a diamond round the handle
    handle = np.array([0.074, 0.023, 0.055])        # from the wrist to where the handle meets the top head: along the hand, out of the palm, to the thumb side
    include = [[0, 0.36, -1.13]]                    # room for the lower head behind the bench
    show = {'arch': {'mark': ['spine04']}, 'bend': {'mark': ['lowerarm01.L']}, 'flare': {'view': 'front', 'mark': ['lowerarm01.L', 'lowerarm01.R']}}
    mistakes = {
        'arch': lambda u, t, ex: {'bridge': 0.65 * smooth((u - 0.35) / 0.5), 'far': 88.0},
        'bend': lambda u, t, ex: {'bend': 25 + 63 * smooth((u - 0.2) / 0.8)},
        'flare': lambda u, t, ex: {'wing': 18 + 72 * smooth((u - 0.25) / 0.35), 'bend': 25 + 45 * smooth((u - 0.3) / 0.7)},
    }
    guides = [
        {'t': 'path', 'group': 'bell', 'view': 'side'},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*', 'wrist.*'], 'both': 1, 'fault': ['bend', 'flare']},
        {'t': 'bones', 'ids': SPINE, 'view': 'side', 'take': 'arch', 'fault': ['arch']},
        {'t': 'tag', 'at': {'bone': 'lowerarm01.*', 'p': [0, 0.20, 0], 'world': 1}, 'text': 'Elbow {elbow}°', 'view': 'side', 'side': 1, 'metric': 'elbow', 'good': [15, 35]},
        {'t': 'tag', 'at': {'bone': 'spine04', 'p': [0, 0.27, 0.05], 'world': 1}, 'text': 'Ribs down', 'view': 'side', 'side': 1, 'from': 0.4, 'tone': 'brass', 'wrong': {'arch': 'Back lifts off'}},
        {'t': 'tag', 'at': 'lowerarm01.*', 'text': 'Elbows narrow', 'view': 'front', 'from': 0.4, 'tone': 'brass', 'wrong': {'flare': 'Elbows wide'}},
    ]

    def bench(self, b, g):
        bench(g, top=PAD, z=0.02, back_length=0.765, seat_length=0.34)

    def setup(self, b):
        self.gear = Gear()
        self.bench(b, self.gear)
        flat_bell(self.gear.group('bell'), 0.080, 0.076)

    def pose(self, b, u, t, k):
        places = self.lay(b, k)
        b.blades(retract=mix(20, 4, smooth(u)), raise_=mix(-4, 2, smooth(u)))
        turn = np.radians(self.inwards)
        along = np.array([-np.sin(turn), 0, -np.cos(turn)])
        hold = np.stack([along, UP, np.cross(UP, along)], axis=1) @ self.handle           # left wrist to handle
        swing, wing = np.radians(mix(k.near, k.far, u)), np.radians(k.wing)
        reach = np.sqrt(b.upper ** 2 + b.fore ** 2 + 2 * b.upper * b.fore * np.cos(np.radians(k.bend)))
        elbow = np.array([np.sin(wing), np.cos(wing) * np.sin(swing), np.cos(wing) * np.cos(swing)])
        upper = UP
        for _ in range(8):
            shoulder = b.blade('L', upper)
            across = -hold[0] - shoulder[0]
            far = np.sqrt(reach ** 2 - across ** 2)
            wrist = shoulder + np.array([across, far * np.cos(swing), -far * np.sin(swing)])
            upper = unit(two_bone(shoulder, wrist, b.upper, b.fore, elbow) - shoulder)
        for s, sign in SIDES:
            side = np.array([sign, 1, 1])
            b.reach(s, wrist * side, b.hand_rotation(s, along * side, UP), elbow * side)
            self.cup(b, s)
        self.hands = wrist + hold
        return {'bell': (self.hands - UP * 0.066, UPRIGHT), **places}

    def cup(self, b, s):
        """Palm flat under the head, fingers up round its edge, thumbs crossing in front of the handle with the left one on top."""
        b.fingers(s, {2: (-8, 14, 32), 3: (0, 32, 36), 4: (22, 34, 28), 5: (38, 30, 24)})
        fingers_together(b, s, (-3, 6, 14, 21))
        down = 0.006 if s == 'L' else -0.013
        thumb_to(b, s, (0.047, down, 0.061), (0.062, down - 0.003, 0.098), (0.088, down - 0.004, 0.106))

    def measure(self, b, u, t):
        line = self.hands - b.position('upperarm01.L')
        return {'elbow': b.elbow_angle('L'), 'swing': np.degrees(np.arctan2(-line[2], line[1])), 'wrist': b.wrist_bend('L')}
