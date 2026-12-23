"""Floor work on a mat: planks, crunches, leg raises and the exercises that alternate sides."""
import numpy as np
from scipy.interpolate import PchipInterpolator

from animate import speed_curve
from body import FORWARD, PRONE, SIDES, SUPINE, UP, mix, slerp_dir, smooth
from gear import Gear
from gym import floor_mat
from moves.base import FLOOR_VIEWS, on_toes
from rig import axis_angle, blend, rx, ry, rz, two_bone, unit
from studio import Cycle, Exercise, Hold, Rep


def solve(f, lo, hi, rounds=26):
    """Where a rising or falling function crosses zero, or the nearer end if it never does."""
    first, last = f(lo), f(hi)
    if first * last > 0:
        return lo if abs(first) < abs(last) else hi
    rising = last > 0
    for _ in range(rounds):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if (f(mid) > 0) == rising else (mid, hi)
    return (lo + hi) / 2


def ease(t, start, end, back=None, length=1.0):
    """Rises from 0 to 1 between two times, and optionally falls back to 0 over the `length` seconds before `back`."""
    up = smooth((t - start) / (end - start))
    return float(up if back is None else up * (1 - smooth((t - back + length) / length)))


def aim(b, name, want, frame):
    """Turn one finger bone to point along `want`, a direction in the hand's own axes."""
    follow = {'1': '2', '2': '3'}.get(name[8])
    rest = unit((b[name[:8] + follow + name[9:]] if follow else b.tails[b.id[name]]) - b[name])
    turn = np.cross(rest, want)
    b.set(name, frame @ axis_angle(turn, np.degrees(np.arctan2(np.linalg.norm(turn), rest @ want))))


def hand_axes(b, s):
    """Fingers, palm and thumb side, in the hand's own axes."""
    along, palm = b.hand[s]
    radial = b[f'finger2-1.{s}'] - b[f'finger5-1.{s}']
    return along, palm, unit(radial - along * (radial @ along))


def rest_hand(b, s, floor, spread=1.5):
    """A relaxed open hand, palm down: every fingertip and the thumb come down just far enough to touch the mat."""
    hand, (along, palm, radial) = b.r(f'wrist.{s}'), hand_axes(b, s)
    for f in range(1, 6):
        names = [f'finger{f}-{k}.{s}' for k in (1, 2, 3)]
        fan = np.tan(np.radians(spread * (3.5 - f)))

        def tip(curl):
            for k, name in enumerate(names):
                if f == 1:
                    out = (1.0, 0.64, 0.38)[k]
                    aim(b, name, unit(along + radial * out + palm * curl * 0.045), hand)
                else:
                    a = np.radians(curl * (k + 1))
                    aim(b, name, unit(along * np.cos(a) + palm * np.sin(a) + radial * fan), hand)
            end = names[-1]
            return b.position(end)[1] + (b.r(end) @ (b.tails[b.id[end]] - b[end]))[1] - floor - (0.0085 if f == 1 else 0.0065)
        tip(solve(tip, -12, 24, 14))


def sway(p, rest, shape=smooth):
    """Side to side once per cycle: starts in the middle, +1 a quarter of the way round, -1 at three quarters. `rest` is the pause at each end."""
    move = 0.5 - rest
    q = (p + move / 2) % 1.0
    side = -1 if q >= 0.5 else 1
    return side * float(2 * shape(min(q % 0.5 / move, 1.0)) - 1)


def above(joint, height, along=0.0, across=0.0):
    """A place for a tag: above (or below) a joint. Chosen so the words stay clear of the body through the whole take at the phone's size."""
    return {'bone': joint, 'p': [across, height, along], 'world': 1}


def fault_tag(take, at, words, side=1, view='side', **more):
    """A tag that only appears while a mistake is shown."""
    return [{'t': 'tag', 'at': at, 'text': words, 'view': view, 'side': side, 'take': take, 'wrong': {take: words}, **more}]


def tidy(angle):
    """The limb solver always leaves about a degree in a straight joint; call that straight."""
    return 0.0 if angle < 2 else angle


class MatWork(Exercise):
    views = FLOOR_VIEWS
    mat = (2.0, 0.72, 0.03)        # length, width, middle

    def setup(self, b):
        self.gear = Gear()
        self.floor = floor_mat(self.gear, *self.mat)


# ---------------------------------------------------------------- face down

class Prone(MatWork):
    """Standing posture tipped face down: the arms pin the shoulders, the balls of the feet pin the far end."""

    feet = 0.135           # each foot from the midline
    heel = 76              # how far the feet stand up on their toes, 90 is vertical
    press = 0.003          # how far the toes push into the mat
    shoulder = (0.2, 0.32, 0.6)

    def trunk(self, b, slope, tuck=0.0, arch=0.0, head=0.0, retract=0.0, raise_=0.0, roll=0.0):
        """slope: how far the body line rises towards the head. arch: extra bend in the lower back, sagging (+) or piked (-)."""
        tip = PRONE @ rx(-slope)
        b.trunk((0, 0.5, 0), tip @ rx(arch * 0.55 - tuck) @ rz(roll), tip @ rx(2 - arch * 0.45), head=PRONE @ rx(head - slope), spread=(0.25, 0.5, 0.75, 0.95, 1.0))
        b.blades(retract, raise_)
        for s, _ in SIDES:
            b.blade(s, -UP)
        b.shift([0, *(np.array(self.shoulder) - b.position('upperarm01.L'))[1:]])

    def reach(self, b, bend):
        """Hip to ankle distance for a knee bend."""
        return np.sqrt(b.thigh ** 2 + b.shank ** 2 + 2 * b.thigh * b.shank * np.cos(np.radians(bend)))

    def planted_foot(self, b, s, bend):
        """The ball of the foot stays put; the ankle swings above it until the knee has this bend. Returns the foot and its pitch."""
        hip, far = b.position(f'upperleg01.{s}'), self.reach(b, bend) * 0.9999
        foot = lambda pitch: on_toes(b, s, self.feet, self.ball, self.floor - self.press, pitch)  # noqa: E731
        pitch = solve(lambda p: np.linalg.norm(foot(p)['ankle'] - hip) - far, 40, 125)
        return foot(pitch), pitch

    def plant(self, b, s, bend):
        b.leg_to(s, self.planted_foot(b, s, bend)[0], knee=b.r('root') @ unit([0, 0.1, 1]))

    def level(self, b, **trunk):
        """The slope at which straight legs reach the floor, and where that puts the balls of the feet."""
        stood = on_toes(b, 'L', self.feet, 0, self.floor - self.press, self.heel)['ankle']

        def ankle(slope):
            self.trunk(b, slope, **trunk)
            return b.position('upperleg01.L') + PRONE @ rx(-slope) @ (b['foot.L'] - b['upperleg01.L'])
        slope = solve(lambda x: ankle(x)[1] - stood[1], 0, 35)
        self.ball = ankle(slope)[2] - stood[2]
        return slope

    def straightness(self, b):
        """Bend at the hips seen from the side: 0 when shoulders, hips and ankles share the standing line."""
        side = lambda v: np.degrees(np.arctan2(v[1], v[2]))  # noqa: E731
        rest = lambda p, q: np.degrees(np.arctan2(*(b[q] - b[p])[[2, 1]]))  # noqa: E731
        line = lambda p, q: side(b.position(q) - b.position(p)) + rest(p, q)  # noqa: E731
        return line('upperleg01.L', 'neck01') - line('foot.L', 'upperleg01.L')


class Plank(Prone):
    id = 'plank'
    clock = Hold(8.0, ready=1.2)
    first_view = 'quarter'
    press = 0.007
    planted = ('wrist.L', 'wrist.R', 'lowerarm01.L', 'lowerarm01.R', 'toe3-1.L', 'toe3-1.R')
    defaults = dict(sag=0.0, pike=0.0, sink=0.0)
    numbers = [('{elbow:max}°', 'elbow bend'), ('{hip:min}°', 'hip and knee bend'), ('20-30 s', 'per hold')]
    show = {'sag': {'mark': ['root']}, 'pike': {'mark': ['root']}, 'sink': {'mark': ['spine01', 'head']}}
    mistakes = {
        'sag': lambda u, t, ex: {'sag': ease(t, 2.9, 5.3, 8.0, 1.5)},
        'pike': lambda u, t, ex: {'pike': ease(t, 0.7, 2.6, 8.0, 1.5)},
        'sink': lambda u, t, ex: {'sink': ease(t, 2.2, 4.2, 8.0, 1.5)},
    }
    guides = [
        {'t': 'line', 'a': 'neck01', 'b': 'foot.*', 'view': 'side'},
        {'t': 'bones', 'ids': ['neck01', 'upperleg01.*', 'lowerleg01.*', 'foot.*'], 'view': 'side', 'fault': ['sag', 'pike']},
        {'t': 'bones', 'ids': ['upperarm01.*', 'lowerarm01.*'], 'both': 1, 'fault': ['sink']},
        {'t': 'tag', 'at': above('root', 0.32, 0.2), 'text': 'One straight line', 'view': 'side', 'side': -1, 'tone': 'brass', 'wrong': {'sag': 'Hips too low', 'pike': 'Hips too high', 'sink': 'Chest dropping'}},
        {'t': 'tag', 'at': above('lowerarm01.*', -0.06), 'text': 'Elbow {elbow}°', 'view': 'side', 'side': -1},
    ]

    def setup(self, b):
        super().setup(b)
        self.elbow = self.floor + 0.0345
        self.shoulder = (0.2, self.elbow + b.upper, 0.51)
        self.up = self.level(b, tuck=8)

        def knees(slope):                       # thighs in line with the trunk
            self.trunk(b, slope)
            return b.position('upperleg01.L') + PRONE @ rx(-slope) @ (b['lowerleg01.L'] - b['upperleg01.L'])
        self.down = solve(lambda x: knees(x)[1] - self.floor - 0.047, self.up, 40)
        self.rest = solve(lambda bend: self.knee(b, bend) - self.floor - 0.047, 5, 48)

    def knee(self, b, bend):
        self.trunk(b, self.down)
        self.plant(b, 'L', bend)
        return b.position('lowerleg01.L')[1]

    def pose(self, b, u, t, k):
        up = ease(t, 0.6, 2.1, 8.0, 1.4)       # the knees rest on the mat before and after
        slope = mix(self.down, self.up, up) + 7 * k.sag - 13 * k.pike
        self.trunk(b, slope, tuck=8 * up, arch=19 * k.sag - 20 * k.pike, head=4 * k.sag + 34 * k.pike + 25 * k.sink, retract=17 * k.sink, raise_=9 * k.sink)
        for s, sign in SIDES:
            shoulder = b.blade(s, -UP)
            wrist = np.array([shoulder[0] - sign * 0.012, self.floor + 0.028, shoulder[2] + b.fore - 0.009])
            b.reach(s, wrist, b.hand_rotation(s, unit([-sign * 0.04, 0, 1]), -UP), -UP)
            rest_hand(b, s, self.floor)
            self.plant(b, s, self.rest * (1 - up))
        return {}

    def measure(self, b, u, t):
        return {'hip': abs(self.straightness(b)), 'knee': tidy(b.knee_angle('L')), 'elbow': b.elbow_angle('L')}


class MountainClimbers(Prone):
    id = 'mountain-climbers'
    clock = Cycle(('right', 'left'), 1.2, cycles=5)
    fps = 30
    first_view = 'side'
    planted = ('wrist.L', 'wrist.R')
    limits = {'wrist': 95}             # palms flat on the floor under upright arms
    heel = 72
    defaults = dict(pike=0.0, bounce=0.0, short=0.0, extra=0.0)
    numbers = [('{hip:max}°', 'hip bend in front'), ('{elbow:min}°', 'elbow bend'), ('0.6 s', 'per switch')]
    show = {'pike': {'mark': ['root']}, 'bounce': {'mark': ['root']}, 'short': {'mark': ['lowerleg01.L', 'lowerleg01.R']}}
    hurry = staticmethod(speed_curve(0.15, 0.15))
    mistakes = {
        'pike': lambda u, t, ex: {'pike': ease(t, 0, 0.9, 6.0, 0.9)},
        'bounce': lambda u, t, ex: {'bounce': ease(t, 0, 0.6, 6.0, 0.6)},
        'short': lambda u, t, ex: {'short': ease(t, 0.1, 0.9, 6.0, 0.8), 'extra': 5 * float(ex.hurry((t - 0.4) / 5.2))},
    }
    guides = [
        {'t': 'bones', 'ids': ['neck01', 'upperleg01.*'], 'view': 'side', 'fault': ['pike', 'bounce']},
        {'t': 'bones', 'ids': ['upperleg01.L', 'lowerleg01.L', 'foot.L'], 'view': 'side', 'fault': ['short']},
        {'t': 'bones', 'ids': ['upperleg01.R', 'lowerleg01.R', 'foot.R'], 'view': 'side', 'fault': ['short']},
        {'t': 'tag', 'at': above('root', 0.15), 'text': 'Hips low and level', 'view': 'side', 'side': -1, 'tone': 'brass',
         'wrong': {'pike': 'Hips too high', 'bounce': 'Hips bouncing', 'short': 'Knees stay back'}},
    ]

    def setup(self, b):
        super().setup(b)
        self.hand = np.array([0.205, self.floor - 0.002, 0.53])       # under the middle of the palm
        self.shoulder = self.above(b, 0)
        self.slope = self.level(b)

    def above(self, b, back):
        """Shoulder position over straight arms; `back` moves it behind the hands."""
        wrist = self.hand + [0, 0.030, -0.062]
        z = self.hand[2] - 0.02 - back
        return np.array([0.2, wrist[1] + np.sqrt((b.upper + b.fore) ** 2 * 0.9999 - (z - wrist[2]) ** 2 - 0.0004), z])

    @staticmethod
    def drive(p):
        """How far a knee is in: 1 as its cycle begins, 0 half a cycle later, with a short rest at each end."""
        gap = abs((p + 0.42) % 1.0 - 0.5)
        return float(1 - smooth((gap - 0.075) / 0.35))

    def pose(self, b, u, t, k):
        beat = u + k.extra
        come = {'R': self.drive(beat), 'L': self.drive(beat + 0.5)}
        air = 4 * come['L'] * come['R']                            # 1 in the middle of a switch, when neither foot is down
        lift = 0.026 * air * (1 - k.short) + k.bounce * (0.085 * air - 0.030 * (1 - air))
        self.shoulder = self.above(b, 0.10 * k.pike + 0.05 * k.bounce * np.sin(4 * np.pi * beat))
        tilt = (come['R'] - come['L']) * 2.5 * (1 - k.short)       # the hip on the driving side travels forward a touch
        self.trunk(b, self.slope - np.degrees(lift / 0.46) - 27 * k.pike, tuck=6, arch=12 * k.bounce * (1 - air) - 16 * k.pike, head=-6 + 24 * k.pike, retract=-4, roll=tilt)
        for s, sign in SIDES:
            b.flat(s, self.hand * [sign, 1, 1], unit([sign * 0.05, 0, 1]), UP, unit([sign * 0.35, 0, -1]))
            rest_hand(b, s, self.floor, 4)
            self.swing(b, s, sign, come[s], air, k)
        return {}

    def swing(self, b, s, sign, come, air, k):
        """Carry a leg from straight behind to knee under the ribs. The thigh turns and the foot skims the mat with the toes just clear."""
        hip = b.position(f'upperleg01.{s}')
        back, pitch = self.planted_foot(b, s, 0)
        line = back['ankle'] - hip
        start = np.degrees(np.arctan2(-line[1], -line[2]))                     # 0 points straight back, 90 straight down
        thigh, out = np.radians(mix(start, self.slope + 119, come)), np.radians(3 + 8 * air)
        knee = hip + b.thigh * np.array([sign * np.sin(out), -np.sin(thigh) * np.cos(out), -np.cos(thigh) * np.cos(out)])
        # The foot tips further as it comes in, and the toes uncurl once they leave the floor.
        turn = mix(mix(pitch, 119, smooth(come * 1.25)), pitch, k.short)
        toes = turn * smooth(come / 0.8) * (1 - k.short)
        high = self.floor + mix(-0.003, 0.005, smooth(come / 0.15)) - self.lowest(b, turn, toes)
        across = sign * mix(self.feet, 0.12, come) - knee[0]
        drop = np.clip(knee[1] - high, -b.shank, b.shank)
        ankle = knee + np.array([across, -drop, -np.sqrt(b.shank ** 2 - drop ** 2 - across ** 2)])
        ankle = mix(ankle, back['ankle'] + FORWARD * 0.17 * come, k.short)     # tiny steps: the toes shuffle along the floor
        foot = {**back, 'ankle': ankle, 'turn': rx(turn - pitch) @ back['turn'], 'toe': rx(toes) @ back['toe']}
        b.leg_to(s, foot, knee=unit(knee - (hip + ankle) / 2 + b.r('root') @ FORWARD * 0.02))

    @staticmethod
    def lowest(b, turn, toes):
        """Height of the lowest point of the shoe, measured from the ankle, when the foot and the toes are tipped this far."""
        foot, front, ball = rx(turn), rx(toes), np.array([0, *b.ball[1:]])
        under = [foot @ p for p in ([0, -0.088, -0.05], [0, -0.091, 0.10])] + [foot @ ball + front @ p for p in ([0, -0.043, 0], [0, -0.037, 0.056], [0, 0.004, 0.062])]
        return min(p[1] for p in under)

    def measure(self, b, u, t):
        trunk = b.position('upperleg01.R') - b.position('neck01')
        thigh = b.position('lowerleg01.R') - b.position('upperleg01.R')
        bend = np.degrees(np.arccos(np.clip(unit(trunk) @ unit(thigh), -1, 1)))
        return {'hip': bend, 'knee': b.knee_angle('R'), 'elbow': tidy(b.elbow_angle('L')), 'height': b.position('root')[1] * 100}


# ---------------------------------------------------------------- on the back

SPINE = ('root', 'spine05', 'spine04', 'spine03', 'spine02', 'spine01')
NECK = ('neck01', 'neck02', 'neck03', 'head')


class OnBack(MatWork):
    """Lying on the back, head towards -z. Angles are the forward pitch of each part of the body from lying flat."""

    flat = np.array([-13.0, -14, -9, 3, 7, -1])      # pelvis to chest with the tailbone tucked: the whole back meets the mat
    rest = np.array([-9.0, -15, -13, -4])            # neck to head, the back of the head on the mat
    hips = 0.0

    def setup(self, b):
        super().setup(b)
        angles = np.arange(-20, 101, 10)
        self.level = PchipInterpolator(angles, [self.seated(b, a) for a in angles])

    def seated(self, b, pitch):
        """Height of the hips that presses the seat of the shorts lightly into the mat when the pelvis is rolled this far up."""
        b.trunk((0, 0.2, 0), SUPINE @ rx(pitch))
        for s, _ in SIDES:
            b.leg_by(s, flex=45 + pitch, knee=90)
        cloth = b.mesh['shorts']
        seat = cloth['position'][:, 1] > 0.86
        low = np.sort(b.skin(cloth['position'][seat], cloth['index'][seat], cloth['weight'][seat])[:, 1])[:4].mean()
        return 0.2 + self.floor - 0.015 - low

    def back(self, b, spine, neck, turn=0.0, roll=0.0, lift=0.0, face=0.0):
        """Pose the trunk part by part. `turn` twists it to the left, most of it between the shoulder blades, and `face` turns the head further.
        `roll` rocks the pelvis on its own."""
        share = np.array([0, 0.03, 0.10, 0.28, 0.68, 1.0]) * turn + np.array([1, 0.9, 0.7, 0.4, 0.15, 0]) * roll
        parts = [SUPINE @ rx(p) @ ry(t) for p, t in zip(spine, share)]
        b.trunk((0, float(self.level(spine[0])) + lift + 0.0006 * abs(roll), self.hips), parts[0], parts[-1])
        for name, R in zip(SPINE[1:], parts[1:]):
            b.set(name, R)
        for name, p, f in zip(NECK, neck, (0.25, 0.5, 0.78, 1)):
            b.set(name, SUPINE @ rx(p) @ ry(turn + face * f))
        b.set('jaw', b.r('head'))

    def feet(self, b, width, ahead, toes=4, heel=0.0, lift=0.0):
        for s, sign in SIDES:
            foot = b.foot(s, width, self.hips + ahead - lift * 0.7, toes=toes, heel=heel, y=self.floor - 0.003 + lift, pitch=-110 * lift)
            b.leg_to(s, foot, knee=unit([sign * 0.06, 1, 0.1]))

    def leg(self, b, s, raised, knee, spine=None, out=-3.0, ankle=-20.0):
        """One free leg: how far the thigh is raised above the floor, and the knee bend."""
        tilt = (self.flat if spine is None else spine)[0]
        b.leg_by(s, flex=raised + tilt, out=out, knee=knee, ankle=ankle)

    def hands_to_head(self, b, spot, elbow, palm, tip=0.168, curl=(12, 26, 40)):
        """Fingertips resting on the head, hands in line with the forearms. Spot and palm are in the head's axes, elbow in the chest's."""
        skull = b.r('head')
        for s, sign in SIDES:
            side = np.array([sign, 1, 1])
            goal, pole = b.position('head') + skull @ (np.array(spot) * side), b.chest @ unit(np.array(elbow) * side)
            shoulder = b.blade(s, pole)
            for _ in range(4):
                joint = two_bone(shoulder, goal, b.upper, b.fore + tip, pole)
                shoulder = b.blade(s, unit(joint - shoulder))
            along = unit(goal - joint)
            b.reach(s, joint + along * b.fore, b.hand_rotation(s, along, skull @ unit(np.array(palm) * side)), pole)
            hand, (a, p) = b.r(f'wrist.{s}'), b.hand[s]
            for f in range(2, 6):
                for k in range(3):
                    angle = np.radians(curl[k])
                    aim(b, f'finger{f}-{k + 1}.{s}', unit(a * np.cos(angle) + p * np.sin(angle)), hand)


    def arms_down(self, b, out=24, soft=10):
        """Arms along the sides, palms down on the mat next to the hips."""
        for s, sign in SIDES:
            away = np.array([sign * np.sin(np.radians(out)), 0, np.cos(np.radians(out))])
            shoulder = b.blade(s, away)
            drop = shoulder[1] - self.floor - 0.028
            wrist = shoulder + away * np.sqrt(b.fore ** 2 + b.upper ** 2 + 2 * b.fore * b.upper * np.cos(np.radians(soft)) - drop ** 2) - UP * drop
            b.reach(s, wrist, b.hand_rotation(s, away, -UP), unit([sign * 0.8, -0.6, -0.3]))
            rest_hand(b, s, self.floor)

    # Wrist, fingers, palm and elbow in the chest's own axes, for the left arm; the right one is mirrored unless it has its own.
    CROSSED = {'R': ((0.072, 1.400, 0.158), (0.80, 0.52, -0.30), (-0.25, -0.1, -1), (-0.35, -1, 0.45)),
               'L': ((-0.070, 1.392, 0.205), (-0.74, 0.44, -0.50), (0.45, -0.1, -1), (0.35, -1, 0.45))}
    AHEAD = ((0.15, 1.42, 0.50), (-0.1, 0.1, 1), (-0.6, -1, 0.1), (0.5, -1, 0))
    OPENING = ((0.28, 1.34, 0.36), (0.1, 0.25, 1), (-1, -0.1, 0.1), (0.35, -1, 0.1))
    APART = ((0.60, 1.25, -0.066), (1, -0.4, 0.05), (0.1, 0.1, 1), (0.2, -1, -0.3))

    def fold_arms(self, b, fling=0.0, fall=0.0):
        """Arms crossed on the chest, each hand on the opposite shoulder, the left forearm over the right. They can fly forward or fall open."""
        centre = b.position('spine01') - b.chest @ b['spine01']

        def frame(s, sign, pose):
            wrist, along, palm, elbow = (np.array(v) * [sign, 1, 1] for v in pose)
            return wrist, b.hand_rotation(s, unit(along), unit(palm)), elbow
        for s, sign in SIDES:
            late = 0.0 if s == 'L' else 0.2                    # the outer arm leaves first
            wrist, hand, elbow = frame(s, 1, self.CROSSED[s])
            for other, amount in ((self.AHEAD, fling), (self.OPENING, 2 * min(fall, 0.5)), (self.APART, 2 * max(fall - 0.5, 0))):
                amount = np.clip((amount - late) / (1 - late), 0, 1)
                to, turn, pole = frame(s, sign, other)
                wrist, hand, elbow = mix(wrist, to, amount), blend(hand, turn, amount), slerp_dir(elbow, pole, amount)
            b.reach(s, centre + b.chest @ wrist, b.chest @ hand, b.chest @ elbow)
            b.open(s, 10, spread=0.5)


def quick_reps(t, start, up, down, bounce, count):
    """Fast careless reps: up, dropped, and a rebound off the floor that starts the next one."""
    beat = up + down + bounce
    x = t - start
    if not 0 <= x < beat * count:
        return 0.0
    x %= beat
    if x < up:
        return float(np.sin(np.pi / 2 * x / up) ** 1.4)
    if x < up + down:
        return float(np.cos(np.pi / 2 * (x - up) / down) ** 0.8)
    return 0.34 * float(np.sin(np.pi * (x - up - down) / bounce))


class Crunch(OnBack):
    id = 'crunch'
    clock = Rep('lift-first', ready=0.7, first=2.0, hold=0.5, second=2.0)
    fps = 25
    first_view = 'side'
    defaults = dict(go=None, curl=1.0, tug=0.0, rise=0.0, hop=0.0, nod=0.0)
    numbers = [('{curl:max}°', 'curl of the upper back'), ('{knee:max}°', 'knee bend'), ('2 s', 'up'), ('2 s', 'down')]
    show = {'neck': {'mark': ['neck02']}, 'high': {'mark': ['spine04']}, 'bounce': {'mark': ['spine01']}}
    mistakes = {
        'neck': lambda u, t, ex: {'curl': 0.42, 'tug': smooth(u / 0.4)},
        'high': lambda u, t, ex: {'rise': smooth((u - 0.25) / 0.75)},
        'bounce': lambda u, t, ex: {'go': quick_reps(t, 0.2, 0.4, 0.4, 0.2, 5), 'hop': 0.02 * quick_reps(t + 0.1, 0.2, 0.2, 0.2, 0.6, 5), 'nod': 15 * quick_reps(t + 0.1, 0.2, 0.4, 0.4, 0.2, 5)},
    }
    guides = [
        {'t': 'bones', 'ids': ['spine05', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['high', 'bounce']},
        {'t': 'tag', 'at': above('spine01', 0.44, -0.1), 'text': 'Curl {curl}°', 'view': 'side', 'side': 1, 'take': 'good'},
        {'t': 'tag', 'at': above('spine04', -0.21, 0.3), 'text': 'Lower back stays down', 'view': 'side', 'side': -1, 'tone': 'brass', 'take': 'good'},
        *fault_tag('neck', above('head', 0.38), 'Neck pulled forward'),
        *fault_tag('high', above('spine05', -0.2), 'Lower back lifts off'),
        *fault_tag('bounce', above('spine01', 0.5, -0.2), 'Bouncing off the floor', -1),
    ]

    def pose(self, b, u, t, k):
        u = u if k.go is None else k.go
        # The head leads and the upper back follows one part at a time; nothing below the ribs moves.
        curl = np.array([0, 0, 0, 6 * u ** 1.4, 18 * u ** 1.15, 30 * u]) * k.curl + np.array([42, 42, 40, 36, 32, 28]) * k.rise
        spine = self.flat + curl
        neck = mix(self.rest, spine[-1] + np.array([4, 8, 12, 15]), min(u * 1.2, 1)) + np.array([12, 24, 32, 37]) * k.tug + np.array([0.3, 0.6, 0.8, 1]) * k.nod
        self.back(b, spine, neck, lift=k.hop)
        self.feet(b, 0.135, 0.63, heel=9 * k.rise)
        b.blades(retract=6 - 10 * k.tug, raise_=2)
        self.hands_to_head(b, mix(np.array([0.072, 0.05, -0.062]), np.array([0.030, 0.065, -0.098]), k.tug), mix(np.array([1, 0.1, -0.1]), np.array([0.45, 0.1, 1]), k.tug), (-0.2 - 0.5 * k.tug, 0, 1))
        return {}

    def measure(self, b, u, t):
        up = b.chest @ UP
        return {'curl': np.degrees(np.arctan2(up[1], -up[2])) - self.flat[-1], 'knee': b.knee_angle('L'), 'elbow': b.elbow_angle('L')}


class SitUp(OnBack):
    id = 'sit-up'
    clock = Rep('lift-first', ready=0.7, first=2.0, hold=0.3, second=3.0)
    fps = 25
    first_view = 'side'
    defaults = dict(go=None, snap=0.0, fling=0.0, fall=0.0, stiff=0.0, hop=0.0, feet=0.0)
    numbers = [('{rise:max}°', 'torso travel'), ('{knee:max}°', 'knee bend'), ('2 s', 'up'), ('3 s', 'down')]
    show = {'throw': {'mark': ['head', 'wrist.L']}, 'feet': {'mark': ['foot.L', 'foot.R']}, 'drop': {'mark': ['spine01']}}
    # Pelvis to chest, then neck to head. The head leads, the back curls off the mat from the top, then the rounded trunk folds at the hips.
    # The chest turns at an even rate throughout, so the clock's tempo is what you see.
    first = np.array([-13.0, -14, -9, 4, 10, 8, 13, 18, 22, 25])
    curled = np.array([-12.5, -13, -5, 14, 30, 34, 38, 42, 45, 47])
    tall = np.array([59.0, 64, 71, 78, 86, 94, 95, 96, 95, 93])
    mistakes = {
        'throw': lambda u, t, ex: {'go': u if t > 2.7 else 1 - (1 - np.clip((t - 0.75) / 0.6, 0, 1)) ** 2.4, 'snap': ease(t, 0.55, 0.8, 1.7, 0.6),
                                   'fling': ease(t, 0.66, 1.05, 4.0, 1.5), 'hop': 0.024 * np.sin(np.pi * np.clip((t - 0.7) / 0.35, 0, 1))},
        'feet': lambda u, t, ex: {'feet': smooth((u - 0.26) / 0.18) * (1 - smooth((u - 0.68) / 0.12)) if t < 2.8 else 0.0},
        'drop': lambda u, t, ex: {'go': u if t < 3 else fallen(t - 3, 0.55, 0.03), 'stiff': ease(t, 2.85, 3.1, 5.4, 1.2), 'fall': ease(t, 3.0, 3.5, 5.8, 1.3)},
    }
    guides = [
        {'t': 'bones', 'ids': ['spine05', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['throw', 'drop']},
        {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*', 'foot.*'], 'view': 'side', 'fault': ['feet']},
        {'t': 'tag', 'at': above('lowerleg01.*', 0.2, 0.3), 'text': 'Knee {knee}°', 'view': 'side', 'side': 1, 'take': 'good'},
        {'t': 'tag', 'at': above('foot.*', -0.16), 'text': 'Feet stay flat', 'view': 'side', 'side': -1, 'tone': 'brass', 'take': 'good'},
        *fault_tag('throw', above('root', 0.7, 0.2), 'Thrown up'),
        *fault_tag('feet', above('root', -0.16, 0.35), 'Feet leave the floor', -1),
        *fault_tag('drop', above('spine01', 0.6, 0.1), 'Falling back'),
    ]

    def pose(self, b, u, t, k):
        u = u if k.go is None else k.go
        lying = np.concatenate([self.flat, self.rest])
        trunk = mix(PchipInterpolator((0, 0.13, 0.36, 1), (lying, self.first, self.curled, self.tall))(np.clip(u, 0, 1)), mix(lying, 82, u), k.stiff)
        self.back(b, trunk[:6], trunk[6:] + np.array([10, 22, 32, 40]) * k.snap, lift=k.hop)
        self.feet(b, 0.135, 0.572, lift=0.095 * k.feet)
        b.blades(retract=-10, raise_=0)
        self.fold_arms(b, k.fling, k.fall)
        return {}

    def measure(self, b, u, t):
        line = b.position('neck01') - (b.position('upperleg01.L') + b.position('upperleg01.R')) / 2
        return {'rise': np.degrees(np.arctan2(line[1], -line[2])), 'knee': b.knee_angle('L'), 'elbow': b.elbow_angle('L')}


def fallen(x, time, bounce):
    """1 to 0 under gravity, then one small rebound."""
    return 1 - (x / time) ** 2 if x < time else bounce * max(np.sin(np.pi * min((x - time) / 0.22, 1)), 0)


ARCH = np.array([28.0, 31, 20, -7, -19, -1])             # pelvis tipped forward, lower back 4 cm off the mat, shoulders still down


class LyingLegRaise(OnBack):
    id = 'lying-leg-raise'
    clock = Rep('lift-first', ready=0.7, first=2.0, hold=0.3, second=3.0)
    fps = 25
    first_view = 'side'
    hips = -0.12
    mat = (2.0, 0.78, 0.0)
    planted = ('wrist.L', 'wrist.R')
    low, high = 7.8, 90.0                                  # legs above the floor; the low end holds the heels 10 cm up
    defaults = dict(raised=None, knee=2.0, arch=0.0)
    numbers = [('{legs:max}°', 'hip bend at the top'), ('{heel:min} cm', 'heels off the floor at the bottom'), ('3 s', 'lowering')]
    show = {'arch': {'mark': ['spine04']}, 'drop': {'mark': ['foot.L']}, 'knees': {'mark': ['lowerleg01.L']}}
    mistakes = {
        'arch': lambda u, t, ex: {'arch': 1 - smooth(u / (0.42 if t > 2.9 else 0.36))},
        'drop': lambda u, t, ex: dropped(t),
        'knees': lambda u, t, ex: {'knee': 2 + 58 * np.sin(np.pi * min(u / 0.97, 1)) ** 0.9},
    }
    guides = [
        {'t': 'arc', 'o': 'upperleg01.*', 'a': {'bone': 'upperleg01.*', 'p': [0, 0, 0.3], 'world': 1}, 'b': 'foot.*', 'metric': 'legs', 'label': 'Legs', 'view': 'side', 'r': 0.3, 'from': 0.4, 'take': 'good'},
        {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*', 'foot.*'], 'both': 1, 'fault': ['drop', 'knees']},
        {'t': 'bones', 'ids': ['spine05', 'spine04', 'spine03', 'spine02', 'spine01'], 'view': 'side', 'fault': ['arch']},
        {'t': 'tag', 'at': above('root', -0.25, 0.3), 'text': 'Back stays flat', 'view': 'side', 'side': -1, 'tone': 'brass', 'take': 'good'},
        *fault_tag('arch', above('spine04', -0.28, 0.3), 'Lower back lifts', -1, to=0.36),
        *fault_tag('drop', above('root', -0.25, 0.5), 'Legs dropped', -1),
        *fault_tag('knees', above('root', -0.25, 0.5), 'Knees bending', -1),
    ]

    def pose(self, b, u, t, k):
        raised = mix(self.low, self.high, u) if k.raised is None else k.raised
        spine = self.flat + ARCH * k.arch
        self.back(b, spine, self.rest)
        for s, _ in SIDES:
            self.leg(b, s, raised, k.knee, spine)
        b.blades(retract=0, raise_=-4)
        self.arms_down(b, out=14)
        self.raised = raised
        return {}

    def measure(self, b, u, t):
        soles = [b.touch(b.limb(f'foot.{s}', f'toe3-1.{s}'), -UP) for s, _ in SIDES]
        return {'legs': self.raised, 'knee': b.knee_angle('L'), 'heel': (-max(soles) - self.floor) * 100}


def dropped(t):
    """Legs fall, bounce off the mat straight into the next lift, and fall again."""
    low, high, mat = LyingLegRaise.low, LyingLegRaise.high, 0.9
    hit = lambda x: 0.5 * np.exp(-((x - 0.08) / 0.12) ** 2)  # noqa: E731
    if t < 3.0:
        return {}
    if t < 4.8:
        x = t - 3.0
        raised = mat + (high - mat) * (1 - (x / 0.6) ** 2) if x < 0.6 else mat + 5 * np.sin(np.pi * min((x - 0.6) / 0.34, 1)) + (high - mat) * smooth((x - 0.74) / 1.0)
        return {'raised': raised, 'arch': hit(x - 0.6)}
    x = t - 4.8
    raised = mat + (high - mat) * (1 - (x / 0.6) ** 2) if x < 0.6 else mat + 4 * np.sin(np.pi * min((x - 0.6) / 0.3, 1)) + (low - mat) * smooth((x - 0.7) / 0.45)
    return {'raised': raised, 'arch': hit(x - 0.6)}


TOP = {'front': {'azimuth': 90, 'polar': 14}, 'quarter': {'azimuth': 56, 'polar': 68}, 'side': {'azimuth': 90, 'polar': 84}, 'back': {'azimuth': 180, 'polar': 62}}
TOP_LABELS = {'front': 'Top', 'back': 'Head end'}


class DeadBug(OnBack):
    id = 'dead-bug'
    clock = Cycle(('reach', 'return', 'switch', 'reset'), 9.0)
    views, labels = TOP, TOP_LABELS
    first_view = 'quarter'
    hips = -0.02
    planted = ('root', 'spine01')
    defaults = dict(one=None, two=None, arch=0.0, drift=0.0, roll=0.0)
    numbers = [('{knee:start}°', 'hips and knees in the middle'), ('{gap:min} cm', 'stop above the floor'), ('2 s', 'each way')]
    show = {'arch': {'mark': ['spine04']}, 'rush': {'view': 'quarter', 'mark': ['root']}, 'drift': {'mark': ['lowerleg01.R']}}
    mistakes = {
        'arch': lambda u, t, ex: {'arch': smooth((max(ex.reaches(t)) - 0.55) / 0.42)},
        'rush': lambda u, t, ex: rushed(t),
        'drift': lambda u, t, ex: {'drift': 1.0},
    }
    guides = [
        *({'t': 'bones', 'ids': [f'upperleg01.{s}', f'lowerleg01.{s}', f'foot.{s}'], 'take': take, 'fault': ['rush']} for s in 'LR' for take in ('good', 'arch', 'rush')),
        *({'t': 'bones', 'ids': [f'upperleg01.{s}', f'lowerleg01.{s}', f'foot.{s}'], 'take': 'drift', 'from': half, 'to': half + 0.5, 'fault': ['drift'] * (s == waits)}
          for s in 'LR' for waits, half in (('R', 0), ('L', 0.5))),           # the waiting leg is the other one in the second half
        *({'t': 'bones', 'ids': [f'upperarm01.{s}', f'lowerarm01.{s}', f'wrist.{s}'], 'fault': ['rush']} for s in 'LR'),
        {'t': 'bones', 'ids': ['spine05', 'spine04', 'spine03', 'spine02'], 'view': 'side', 'fault': ['arch']},
        {'t': 'tag', 'at': above('spine04', -0.2), 'text': 'Lower back stays down', 'view': 'side', 'side': -1, 'tone': 'brass', 'take': 'good'},
        *fault_tag('arch', above('spine04', -0.28, 0.3), 'Lower back lifts', -1),
        *fault_tag('rush', above('spine04', -0.2), 'No stop in the middle', -1),
        *fault_tag('drift', above('root', 0.85, -0.2), 'Waiting leg drifts'),
    ]

    @staticmethod
    def reaches(t):
        """How far the left leg with the right arm, and the right leg with the left arm, are stretched out."""
        return tuple(float(smooth((t - a) / 2) * (1 - smooth((t - a - 2) / 2))) for a in (0.25, 4.75))

    def pose(self, b, u, t, k):
        one, two = self.reaches(t) if k.one is None else (k.one, k.two)
        spine = self.flat + ARCH * k.arch
        self.back(b, spine, self.rest, roll=k.roll)
        b.blades(retract=0, raise_=2)
        for s, sign in SIDES:
            out, other = (one, two) if s == 'L' else (two, one)
            self.leg(b, s, mix(90, 7.2, out) - 31 * k.drift * other, mix(90, 2, out) - 8 * k.drift * other, spine, out=mix(0, -1, out), ankle=-14)
            self.raised_arm(b, s, mix(90, 170.5, two if s == 'L' else one) - 18 * k.drift * (one if s == 'L' else two))
        return {}

    def raised_arm(self, b, s, angle, soft=4):
        """A straight arm, palm inwards: 0 along the side, 90 straight up, 180 past the ear."""
        a = np.radians(angle)
        upper = SUPINE @ unit([0.03 * (1 if s == 'L' else -1), -np.cos(a), np.sin(a)])
        b.bend(s, upper, SUPINE @ np.array([0, np.sin(a), np.cos(a)]), soft, turn=0, grip=False)

    def measure(self, b, u, t):
        low = max(b.touch(b.limb(f'foot.{s}', f'toe3-1.{s}'), -UP) for s, _ in SIDES)
        return {'knee': b.knee_angle('R'), 'gap': (-low - self.floor) * 100}


def rushed(t):
    """Both sides at once, about a second for a full left and right, with the hips rocking along."""
    on, turn = ease(t, 0.1, 0.9, 9.0, 0.8), 2 * np.pi * t * 8 / 9
    return {'one': on * (0.5 - 0.5 * np.cos(turn)) * 0.9, 'two': on * (0.5 + 0.5 * np.cos(turn)) * 0.9, 'roll': 9 * on * np.cos(turn + 0.5)}


class BicycleCrunch(OnBack):
    id = 'bicycle-crunch'
    clock = Cycle(('right', 'left'), 4.4)
    fps = 30
    views, labels = TOP, TOP_LABELS
    first_view = 'quarter'
    planted = ('root',)
    defaults = dict(side=None, turn=40.0, curl=1.0, tug=0.0, low=31.0, arch=0.0, roll=0.0, nod=0.0, range=1.0)
    include = [(0.1, 0.2, 1.04)]                          # room for the leg when it drops too low
    numbers = [('{knee:start}°', 'hips and knees in the middle'), ('{turn:max}°', 'shoulder turn'), ('{long:min}°', 'straight leg off the floor'), ('1 s', 'pause each side')]
    show = {'fast': {'view': 'quarter', 'mark': ['lowerleg01.L', 'lowerleg01.R']}, 'neck': {'view': 'quarter', 'mark': ['neck02']}, 'back': {'mark': ['spine04']}}
    mistakes = {
        'fast': lambda u, t, ex: pedalled(t),
        'neck': lambda u, t, ex: {'tug': ease(t, 0, 0.6, 4.4, 0.6), 'turn': mix(40.0, 9.0, ease(t, 0, 0.6, 4.4, 0.6)), 'curl': mix(1.0, 0.2, ease(t, 0, 0.6, 4.4, 0.6))},
        'back': lambda u, t, ex: {'low': 9.0, 'arch': smooth((abs(ex.rock(u)) - 0.35) / 0.6)},
    }
    guides = [
        *({'t': 'bones', 'ids': [f'upperleg01.{s}', f'lowerleg01.{s}', f'foot.{s}'], 'view': 'side', 'fault': ['fast', 'back']} for s in 'LR'),
        {'t': 'bones', 'ids': ['upperarm01.L', 'neck01', 'upperarm01.R'], 'view': 'front', 'fault': ['fast', 'neck']},
        {'t': 'bones', 'ids': ['upperleg01.L', 'root', 'upperleg01.R'], 'view': 'front'},
        {'t': 'bones', 'ids': ['spine05', 'spine04', 'spine03', 'spine02'], 'view': 'side', 'fault': ['back']},
        {'t': 'tag', 'at': above('spine04', -0.2), 'text': 'Lower back stays down', 'view': 'side', 'side': -1, 'tone': 'brass', 'take': 'good'},
        {'t': 'tag', 'at': above('root', 0.6, -0.3, 0.3), 'text': 'Shoulders turn {turn}°', 'view': 'front', 'take': 'good'},
        *fault_tag('fast', above('spine04', -0.2), 'Legs spin, shoulders do not', -1),
        *fault_tag('neck', above('head', 0.42), 'Neck pulled forward'),
        *fault_tag('back', above('spine04', -0.22, 0.3), 'Lower back lifts', -1),
    ]

    @staticmethod
    def rock(u):
        """+1 right knee in, -1 left knee in, a second's rest at each end."""
        return sway(u, 1 / 4.4)

    def pose(self, b, u, t, k):
        side = self.rock(u) if k.side is None else k.side
        far = abs(side)
        spine = self.flat + np.array([0, 0, 1, 6 + 2 * far, 14 + 6 * far, 21 + 10 * far]) * k.curl + ARCH * 0.8 * k.arch
        neck = spine[-1] + np.array([4, 7, 10, 12]) * mix(0.6, 1, k.curl) + np.array([10, 22, 31, 37]) * k.tug + np.array([0.3, 0.6, 0.8, 1]) * k.nod
        self.back(b, spine, neck, turn=-k.turn * side, roll=k.roll, face=-26 * k.tug * side)
        b.blades(retract=4 - 12 * k.tug, raise_=2)
        for s, sign in SIDES:
            come, away = max(-side * sign, 0) * k.range, max(side * sign, 0) * k.range
            self.leg(b, s, 90 + 28 * come - (90 - k.low) * away, 90 + 25 * come - 88 * away, spine, out=-3 - 4 * come)
        self.hands_to_head(b, mix(np.array([0.072, 0.05, -0.062]), np.array([0.030, 0.065, -0.098]), k.tug), mix(np.array([1, 0.15, 0.32]), np.array([0.45, 0.1, 1]), k.tug), (-0.2 - 0.5 * k.tug, 0, 1))
        return {}

    def measure(self, b, u, t):
        legs = [b.position(f'foot.{s}') - b.position(f'upperleg01.{s}') for s, _ in SIDES]
        return {'knee': b.knee_angle('R'), 'turn': np.degrees(np.arccos(np.clip(b.chest[0, 0], -1, 1))), 'long': min(np.degrees(np.arctan2(v[1], v[2])) for v in legs)}


def pedalled(t):
    """About a third of a second a side, half the range, with the hips and head rocking."""
    on, turn = ease(t, 0, 0.6, 4.4, 0.6), 2 * np.pi * t / 4.4
    fast = float(np.sin(7 * turn))
    return {'side': mix(BicycleCrunch.rock(t / 4.4), fast, on), 'turn': mix(40.0, 12.0, on), 'range': mix(1.0, 0.62, on), 'roll': 10 * on * fast, 'nod': 9 * on * float(np.cos(14 * turn))}


# ---------------------------------------------------------------- sitting and turning

def weight_plate(group, r=0.125, t=0.034):
    """A small plate held by its rim, its face along z."""
    group.plate((0, 0, 0), (0, 0, 1), r=r, t=t, face=1, text='5 KG', ghost=False)


BESIDE = {'bone': 'foot.*', 'p': [0.07, 0.12, 0], 'world': 1}       # the empty mat next to the near shoe


class RussianTwist(OnBack):
    id = 'russian-twist'
    clock = Cycle(('right', 'left'), 3.4)
    fps = 25
    views = FLOOR_VIEWS
    first_view = 'quarter'
    mat = (1.75, 0.72, 0.12)
    hips = -0.22
    even = staticmethod(speed_curve(0.34, 0.34))
    plate = np.array([0, 1.205, 0.385])                   # in the chest's own axes: a forearm's length in front of the lower breastbone
    defaults = dict(side=None, turn=40.0, slump=0.0, reach=0.0, arms=0.0, knees=0.0)
    numbers = [('{lean:max}°', 'lean back'), ('{turn:max}°', 'turn to each side'), ('{knee:max}°', 'knee bend'), ('1.5 s', 'side to side')]
    show = {'arms': {'view': 'front', 'mark': ['spine01']}, 'slump': {'mark': ['spine03']}, 'knees': {'view': 'front', 'mark': ['lowerleg01.L', 'lowerleg01.R']}}
    mistakes = {
        'arms': lambda u, t, ex: {'side': mix(ex.swing(u), np.sin(6 * np.pi * u), ease(t, 0, 0.5, 3.4, 0.5)), 'turn': mix(40.0, 8.0, ease(t, 0, 0.5, 3.4, 0.5)),
                                  'reach': ease(t, 0, 0.5, 3.4, 0.5), 'arms': 50 * ease(t, 0, 0.5, 3.4, 0.5)},
        'slump': lambda u, t, ex: {'slump': ease(t, 0, 0.9, 3.4, 0.7)},
        'knees': lambda u, t, ex: {'knees': 1.0},
    }
    guides = [
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['slump']},
        {'t': 'line', 'a': above('root', 0.02), 'b': above('root', 0.62), 'view': 'side', 'take': 'good'},
        {'t': 'tag', 'at': above('root', -0.18, -0.12), 'text': 'Lean {lean}°', 'view': 'side', 'side': -1, 'take': 'good'},
        {'t': 'bones', 'ids': ['upperarm01.L', 'neck01', 'upperarm01.R'], 'view': 'front', 'fault': ['arms']},
        {'t': 'bones', 'ids': ['upperleg01.*', 'lowerleg01.*', 'foot.*'], 'both': 1, 'fault': ['knees']},
        {'t': 'path', 'group': 'plate', 'view': 'front'},
        {'t': 'tag', 'at': above('root', -0.1, -0.2, 0.3), 'text': 'Turn {turn}°', 'view': 'front', 'take': 'good'},
        *fault_tag('arms', BESIDE, 'Arms only', view='front'),
        *fault_tag('slump', above('root', -0.18, -0.12), 'Back rounds', -1),
        *fault_tag('knees', above('foot.L', 0, 0, 0.05), 'Knees swing', view='front'),
    ]

    def setup(self, b):
        super().setup(b)
        weight_plate(self.gear.group('plate'))

    def swing(self, u):
        """+1 turned right, -1 turned left: an even speed with a soft stop at each end."""
        return sway(u, 0.2 / 3.4, self.even)

    def pose(self, b, u, t, k):
        side = self.swing(u) if k.side is None else k.side
        spine = np.array([40.6, 41.6, 42.6, 43.6, 44.6, 45.6]) + np.array([-22, -15, -4, 9, 19, 25]) * k.slump
        neck = np.array([52.0, 60, 68, 75]) + np.array([24, 22, 8, -4]) * k.slump
        self.back(b, spine, neck, turn=-k.turn * side, roll=(-0.08 * k.turn + 15 * k.knees) * side)
        self.sit(b, side, k)
        b.blades(retract=2 - 14 * k.reach, raise_=0)
        return {'plate': self.hold_plate(b, np.radians(-k.arms * side), k.reach)}

    def sit(self, b, side, k):
        """Heels down in front. Swaying knees tip away from the weight, and the outer foot lifts."""
        for s, sign in SIDES:
            light = 0.035 * k.knees * max(side * sign, 0) ** 2
            foot = b.foot(s, 0.11, self.hips + 0.652, toes=5, y=self.floor - 0.008 + light, pitch=12)
            b.leg_to(s, foot, knee=unit([sign * 0.10 + 0.62 * k.knees * side, 1, 0.1]))

    def hold_plate(self, b, swing, reach):
        """A hand on each side of the rim: fingers across the far face, thumb across the near one."""
        centre = b.position('spine01') - b.chest @ b['spine01']
        at = self.plate + np.array([0, 0.03, 0.15 - 0.13 * (1 - np.cos(swing)) / 0.357]) * reach
        turn = ry(np.degrees(swing))
        at = turn @ (at * [0, 0, 1]) + at * [0, 1, 0]
        frame = b.chest @ turn
        for s, sign in SIDES:
            along, palm = frame @ np.array([0, 0, 1.0]), frame @ np.array([-sign, 0, 0.0])
            wrist = centre + b.chest @ at + frame @ np.array([sign * (0.125 + 0.027), 0, -0.080])
            b.reach(s, wrist, b.hand_rotation(s, along, palm), b.chest @ unit([sign * 0.5, -1, -0.35]))
            hand, (a, p, r) = b.r(f'wrist.{s}'), hand_axes(b, s)
            for f in range(2, 6):
                fan = 0.10 * (3.5 - f)
                for n, (x, y) in enumerate(((0.26, 0.97), (0.05, 1.0), (-0.02, 1.0))):
                    aim(b, f'finger{f}-{n + 1}.{s}', unit(a * x + p * y + r * fan), hand)
            for n, want in enumerate(((0.34, 0.55, 0.76), (0.10, 0.90, 0.42), (0.02, 0.98, 0.20))):
                aim(b, f'finger1-{n + 1}.{s}', unit(a * want[0] + p * want[1] + r * want[2]), hand)
        return centre + b.chest @ at, frame

    def measure(self, b, u, t):
        line = b.position('neck01') - (b.position('upperleg01.L') + b.position('upperleg01.R')) / 2
        return {'lean': np.degrees(np.arctan2(-line[2], line[1])), 'turn': np.degrees(np.arccos(np.clip(b.chest[0, 0], -1, 1))), 'knee': b.knee_angle('L'), 'elbow': b.elbow_angle('L')}


# ---------------------------------------------------------------- on one side

def on_side(tilt, roll=0.0):
    """Lying on the left side, head towards +x, chest facing forward. tilt: how far the head end is raised. roll: top side tipping forward."""
    return rz(tilt - 90) @ ry(roll)


class SidePlank(MatWork):
    id = 'side-plank'
    clock = Hold(8.0, ready=1.2)
    mat = (0.80, 1.95, 0.13)
    first_view = 'front'
    views = {'front': {'azimuth': 0, 'polar': 82}, 'quarter': {'azimuth': 34, 'polar': 74}, 'side': {'azimuth': 90, 'polar': 78}, 'back': {'azimuth': 180, 'polar': 78}}
    labels = {'side': 'Head end'}
    planted = ('lowerarm01.L', 'wrist.L', 'foot.L', 'foot.R')
    defaults = dict(sag=0.0, roll=0.0, out=0.0)
    numbers = [('{elbow:max}°', 'elbow bend'), ('{waist:min}°', 'bend at waist and knees'), ('20-30 s', 'each side')]
    show = {'sag': {'view': 'front', 'mark': ['root']}, 'roll': {'view': 'side', 'mark': ['upperarm01.R']}, 'elbow': {'view': 'front', 'mark': ['lowerarm01.L']}}
    mistakes = {
        'sag': lambda u, t, ex: {'sag': ease(t, 3.2, 5.4, 8.0, 1.6)},
        'roll': lambda u, t, ex: {'roll': ease(t, 1.6, 3.2, 8.0, 1.6)},
        'elbow': lambda u, t, ex: {'out': ease(t, 0.05, 0.6, 8.0, 0.8)},
    }
    guides = [
        {'t': 'line', 'a': 'neck01', 'b': {'mid': ['foot.L', 'foot.R']}, 'view': 'front'},
        {'t': 'bones', 'ids': ['neck01', 'spine03', 'root', {'mid': ['lowerleg01.L', 'lowerleg01.R']}, {'mid': ['foot.L', 'foot.R']}], 'view': 'front', 'fault': ['sag', 'roll']},
        {'t': 'bones', 'ids': ['upperarm01.L', 'lowerarm01.L'], 'view': 'front', 'fault': ['elbow']},
        {'t': 'bones', 'ids': ['upperarm01.R', 'upperarm01.L', 'lowerarm01.L'], 'view': 'side', 'fault': ['roll']},
        {'t': 'line', 'a': 'lowerarm01.L', 'b': above('lowerarm01.L', 0.75), 'view': 'side'},
        {'t': 'tag', 'at': above('foot.R', 0.42, 0, -0.1), 'text': 'One straight line', 'view': 'front', 'tone': 'brass', 'take': 'good'},
        {'t': 'tag', 'at': above('lowerarm01.L', -0.24, 0.1, 0.2), 'text': 'Elbow under shoulder', 'view': 'front', 'take': 'good'},
        {'t': 'tag', 'at': above('upperarm01.R', 0.05, 0.1), 'text': 'Shoulders stacked', 'view': 'side', 'side': -1, 'tone': 'brass', 'take': 'good'},
        *fault_tag('sag', above('foot.R', 0.40), 'Hips too low', view='front'),
        *fault_tag('roll', above('lowerarm01.L', 0.1, 0.05), 'Rolling forward', -1),
        *fault_tag('elbow', above('lowerarm01.L', -0.1), 'Elbow too far out', view='front'),
    ]

    def setup(self, b):
        super().setup(b)
        self.elbow, self.tilt = np.array([0.50, self.floor + 0.0345, 0.05]), 16.0
        self.centre = (b['upperleg01.L'] + b['upperleg01.R']) / 2
        self.leg = (b.thigh + b.shank) * 0.9999
        # The lower shoe stands on its outer edge and the upper one rests on it, square to a straight body.
        self.foot = {'L': np.array([0.0, self.floor + 0.064, 0.0])}
        for _ in range(6):
            self.foot['R'] = self.foot['L'] + on_side(self.tilt) @ np.array([-0.108, 0, 0])
            self.tilt = self.straight(b, self.elbow)
            shoulder = self.lie(b, self.tilt + self.lean, None, self.elbow)
            self.foot['L'] += [self.elbow[0] - shoulder[0], 0, 0]      # slide the feet until the shoulder is above the elbow
            self.elbow[2] = shoulder[2] - 0.0055
        cloth = b.mesh['shorts']

        def hip(slope):
            self.lie(b, slope, self.chest(b, slope, self.elbow), self.elbow)
            self.legs(b)
            return np.sort(b.skin(cloth['position'], cloth['index'], cloth['weight'])[:, 1])[:4].mean() - self.floor + 0.012
        self.up, self.down = self.tilt + self.lean, solve(hip, -4, self.tilt, 16)
        self.thigh = np.flatnonzero(np.isin(b.owner, [j for j, n in enumerate(b.names) if n.startswith(('upperleg', 'lowerleg01')) and n.endswith('.R')]))
        self.hand = [self.settle_hand(b, up) for up in (0.0, 1.0)]

    def lie(self, b, slope, chest, elbow, roll=0.0, shrug=0.0, head=None):
        """`slope` is how far the lower leg rises from its foot. Straight legs and planted feet then decide where the hips are and how they tilt.

        The chest bends sideways from the hips, or stays in line when it is None. Returns the lower shoulder.
        """
        left, right = b['upperleg01.L'] - self.centre, b['upperleg01.R'] - self.centre

        def hips(tilt):
            R = on_side(tilt, roll)
            side = (R @ left)[2]
            a, flat = np.radians(slope), np.sqrt(self.leg ** 2 - side ** 2)
            return R, self.foot['L'] + [flat * np.cos(a), flat * np.sin(a), side] - R @ left
        tilt = solve(lambda x: np.linalg.norm(hips(x)[1] + hips(x)[0] @ right - self.foot['R']) - self.leg, self.tilt - 30, self.tilt + 30, 22)
        pelvis, at = hips(tilt)
        self.hip = tilt
        chest = tilt if chest is None else chest
        b.trunk(at, pelvis, on_side(chest, roll), head=on_side(chest if head is None else head, roll * 0.6), spread=(0.22, 0.46, 0.7, 0.9, 1.0))
        b.blades(retract=-4, raise_=shrug - 5)
        shoulder = b.blade('L', -UP)
        for _ in range(3):
            shoulder = b.blade('L', unit(elbow - shoulder))
        return shoulder

    def straight(self, b, elbow):
        """Tilt of a body that is one straight line from these feet and rests on this elbow. Also notes how much steeper the lower leg is than the body."""
        def miss(slope):
            shoulder = self.lie(b, slope, None, elbow)
            return np.linalg.norm(shoulder - elbow) - b.upper if elbow is not self.elbow else shoulder[1] - elbow[1] - b.upper
        slope = solve(miss, 6, 36)
        self.lie(b, slope, None, elbow)
        self.lean = slope - self.hip
        return self.hip

    def chest(self, b, slope, elbow, roll=0.0, shrug=0.0):
        """How far the chest bends up from the hips for the shoulder to sit an upper arm's length from the elbow."""
        return solve(lambda chest: np.linalg.norm(self.lie(b, slope, chest, elbow, roll, shrug) - elbow) - b.upper, self.tilt - 14, self.tilt + 70)

    def pose(self, b, u, t, k):
        up = ease(t, 0.6, 2.1, 8.0, 1.4)
        lifted = self.body(b, up, k.sag, k.roll, k.out)
        self.free_hand(b, lifted, mix(*self.hand, lifted))
        return {}

    def body(self, b, up, sag=0.0, rolled=0.0, out=0.0):
        """Everything but the free arm. `up` is 0 with the hip on the mat and 1 in the straight line. Returns where between the two the hips really are."""
        elbow, top = self.elbow, self.up
        if out:
            elbow = elbow + [0.13 * out, 0, 0]
            top = self.straight(b, elbow) + self.lean
        slope, roll, shrug = mix(self.down, top, up) - 8.2 * sag, 28 * rolled, 9 * out * up
        chest = self.chest(b, slope, elbow, roll, shrug)
        shoulder = self.lie(b, slope, chest, elbow, roll, shrug, mix(chest, self.hip + 6, 0.3))
        wrist = elbow + [0, -0.0065, np.sqrt(b.fore ** 2 - 0.0065 ** 2)]
        b.reach('L', wrist, b.hand_rotation('L', unit([0.03, 0, 1]), -UP), elbow - (shoulder + wrist) / 2)
        rest_hand(b, 'L', self.floor)
        self.legs(b)
        return float(np.clip((slope - self.down) / (self.up - self.down), 0, 1))

    def legs(self, b):
        """Both legs reach the stacked feet, which never move."""
        for s, sign in SIDES:
            turn = on_side(self.tilt) @ ry(-sign * b.foot_yaw)
            b.leg_to(s, {'ankle': self.foot[s], 'turn': turn, 'toe': turn, 'ahead': turn[:, 2], 'sign': sign}, knee=b.r('root')[:, 2])

    wrist = (0.84, 0.95)           # height of the free wrist on the standing body: on the thigh at the start, on the hip in the hold

    def hip_axes(self, b, up):
        """The standing body's axes, carried by the thigh where the hand starts and by the pelvis where it ends."""
        return blend(b.r('upperleg01.R'), b.r('root'), smooth((mix(*self.wrist, up) - 0.80) / 0.13))

    def free_hand(self, b, up, how):
        """The free hand lies on the side of the hip. It starts lower, on the thigh, where the bent waist brings the shoulder close.

        `how` holds its distance from the midline, its slope, and the curl of each finger and of the thumb; see `settle_hand`."""
        (out, slope), curls, frame = how[:2], how[2:], self.hip_axes(b, up)
        a, ahead = np.radians(slope), np.radians(mix(12, 21, up))
        along = unit([-np.sin(a), -np.cos(ahead) * np.cos(a), np.sin(ahead) * np.cos(a)])
        wrist = b.position('upperleg01.R') + frame @ (np.array([-out, mix(*self.wrist, up), 0.0]) - b['upperleg01.R'])
        b.reach('R', wrist, b.hand_rotation('R', frame @ along, frame @ unit([np.cos(a), -np.sin(a), 0.05])), b.chest @ unit([-1, -0.1, -0.15]))
        hand, (along, palm, radial) = b.r('wrist.R'), hand_axes(b, 'R')
        for f, curl in zip(range(2, 6), curls):
            for n, share in enumerate((1.0, 2.0, 2.8)):
                c = np.radians(curl * share)
                aim(b, f'finger{f}-{n + 1}.R', unit(along * np.cos(c) + palm * np.sin(c) + radial * 0.035 * (3.5 - f)), hand)
        for n, side in enumerate((1.0, 0.70, 0.45)):
            aim(b, f'finger1-{n + 1}.R', unit(along + radial * side + palm * curls[4] * 0.045), hand)

    def settle_hand(self, b, up):
        """Find the numbers that lay the free hand on the shorts and the thigh: heel of the hand and knuckles first, then every fingertip."""
        self.body(b, up)
        frame, hip, joint = self.hip_axes(b, up), b.position('upperleg01.R'), b['upperleg01.R']
        layers = ((b.mesh['shorts'], slice(None)), (b.flesh, self.thigh))
        at, ahead = [np.concatenate([b.skin(m['position'][i] + m['normal'][i] * step, m['index'][i], m['weight'][i]) for m, i in layers]) for step in (0, 1e-3)]
        outward = (ahead - at) @ -frame[:, 0] * 1e3
        at = (at - hip) @ frame + joint
        at = at[(outward > 0.3) & (at[:, 0] < -0.12) & (np.abs(at[:, 1] - 0.82) < 0.22) & (np.abs(at[:, 2]) < 0.11)]
        terms = lambda y, z: np.stack([(10 * y - 8.2) ** i * (10 * z) ** j for i in range(5) for j in range(4)], axis=-1)  # noqa: E731
        shape = np.linalg.lstsq(terms(at[:, 1], at[:, 2]), -at[:, 0], rcond=None)[0]        # a smooth surface through hip and thigh

        def gap(point):
            x, y, z = (point - hip) @ frame + joint
            height = lambda dy, dz: terms(y + dy, z + dz) @ shape  # noqa: E731
            steep = np.hypot(height(0.005, 0) - height(-0.005, 0), height(0, 0.005) - height(0, -0.005)) * 100
            return (-x - height(0, 0)) / np.sqrt(1 + steep ** 2)

        def tip(f):
            name = f'finger{f}-3.R'
            return b.position(name) + b.r(name) @ (b.tails[b.id[name]] - b[name])
        how = np.array([0.22, 0.0, 6, 6, 6, 6, 4.0])
        for _ in range(12):
            self.free_hand(b, up, how)
            how[0] += 0.7 * (0.032 - gap(b.position('wrist.R')))
            how[1] += 0.7 * np.degrees((0.018 - gap(b.position('finger3-1.R'))) / 0.09)
        for n, f in enumerate((2, 3, 4, 5, 1)):
            def off(curl):
                how[2 + n] = curl
                self.free_hand(b, up, how)
                return gap(tip(f)) - (0.0085 if f == 1 else 0.0065)
            how[2 + n] = solve(off, -3, 20, 14)
        return how

    def measure(self, b, u, t):
        bend = np.degrees(np.arccos(np.clip(b.chest[:, 1] @ b.r('root')[:, 1], -1, 1)))
        return {'elbow': b.elbow_angle('L'), 'waist': bend, 'knee': tidy(b.knee_angle('L')), 'height': b.position('root')[1] * 100}
