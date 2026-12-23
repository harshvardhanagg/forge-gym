"""Raises: standing still while the arms swing from the shoulders."""
import numpy as np

from body import FORWARD, LEFT, SIDES, UP, UPRIGHT, mix, slerp_dir, smooth
from gear import Gear, pointing
from gym import barbell, d_handle, dumbbell, ring, tower
from moves.base import Standing
from moves.overhead import ARM, TRUNK, beside, fault, lasting, place_arm, raised, through
from rig import axis_angle, rx, rz, unit
from studio import Exercise, Rep, Values


def lift_of(b, s='L'):
    """How far the upper arm is raised: 0 hanging, 90 level with the floor."""
    return np.degrees(np.arccos(np.clip(-unit(b.position(f'lowerarm01.{s}') - b.position(f'upperarm01.{s}'))[1], -1, 1)))


def poke(b, degrees, nod=0.0):
    """Push the head forwards on the neck (a common fault), tipping it by `nod`."""
    for bone, share in (('neck01', 1.0), ('neck02', 1.0), ('neck03', 0.8)):
        b.set(bone, b.chest @ rx(degrees * share))
    b.set('head', rx(nod))
    b.set('jaw', rx(nod))


class LateralRaise(Standing):
    id = 'lateral-raise'
    clock = Rep('lift-first', ready=0.8, first=1.5, hold=0.5, second=2.0)
    defaults = {**Standing.defaults, 'width': 0.175, 'knee': 5, 'lean': 2.5, 'low': 10, 'high': 90, 'ahead': 15, 'elbow': 10, 'hand': 0.0, 'u': None}
    first_view = 'front'
    numbers = [('{raise:max}°', 'arm height, level with shoulders'), ('{elbow:max}°', 'elbow bend, held all rep'), ('2 s', 'lowering')]
    show = {'swing': {'mark': ['spine02']}, 'shrug': {'view': 'front', 'mark': ['shoulder01.L', 'shoulder01.R']},
            'bent': {'view': 'front', 'mark': ['lowerarm01.L', 'lowerarm01.R']}}
    HEAVE = {'lean': through((0, 2.5), (0.4, 3), (0.85, 16), (1.25, -12), (1.9, -4), (2.6, 2.5), (4.8, 2.5)),
             'knee': through((0, 5), (0.4, 6), (0.85, 27), (1.2, 4), (1.6, 8), (2.2, 5), (4.8, 5)),
             'u': through((0, 0), (0.78, 0), (1.3, 0.96), (1.5, 1), (2.6, 1), (3.5, 0), (4.8, 0))}
    mistakes = {
        'swing': lambda u, t, ex: {name: float(curve(t)) for name, curve in ex.HEAVE.items()},
        'shrug': lambda u, t, ex: {'shrug': 20 * min(u * 3.2, 1)},
        'bent': lambda u, t, ex: {'elbow': 10 + 60 * u, 'high': 70, 'hand': 68 * u},
    }

    def setup(self, b):
        self.gear = Gear()
        for s, _ in SIDES:
            dumbbell(self.gear.group(f'bell{s}'), 8)
        self.pose(b, 1.0, 0.0, Values(self.defaults))
        elbow = b.position('lowerarm01.L')
        self.guides = [
            {'t': 'line', 'a': [0.30, elbow[1], 0.05], 'b': [0.90, elbow[1], 0.20], 'view': 'front', 'both': 1},
            {'t': 'bones', 'ids': ARM, 'both': 1, 'fault': ['bent']},
            {'t': 'bones', 'ids': TRUNK, 'view': 'side', 'fault': ['swing']},
            {'t': 'tag', 'at': [0.22, 0.88, 0], 'text': 'Arms {raise}°', 'view': 'front', 'from': 0.6, 'wrong': {'shrug': 'Shoulders up', 'bent': 'Elbows too low'}},
            fault([0, 1.20, -0.12], -1, swing='Body swings'),
        ]

    def pose(self, b, u, t, k):
        u = u if k.u is None else k.u
        self.stand(b, k)
        places = {}
        for s, _ in SIDES:
            toward = b.way(s, 0, np.sin(np.radians(k.hand)), np.cos(np.radians(k.hand)), frame=UPRIGHT)
            point, _, frame = b.bend(s, raised(b, s, mix(k.low, k.high, u), k.ahead), toward, k.elbow, turn=7 * u, radius=0.0165)
            places[f'bell{s}'] = (point, frame)
        return places

    def measure(self, b, u, t):
        return {'raise': lift_of(b), 'elbow': b.elbow_angle('L'), 'lean': b.lean()}


class CableLateralRaise(Standing):
    """One arm at a time: the left arm works and the machine stands on his right, so the cable crosses in front of him."""

    id = 'cable-lateral-raise'
    clock = Rep('lift-first', ready=0.7, first=1.5, hold=0.5, second=2.5)
    defaults = {**Standing.defaults, 'width': 0.15, 'toes': 4, 'knee': 5, 'lean': 1.5, 'low': -12, 'high': 90, 'ahead': 15, 'elbow': 15,
                'side': 0.0, 'shift': 0.0, 'hike': 0.0, 'u': None}
    first_view = 'front'
    numbers = [('{raise:max}°', 'arm height, level with shoulder'), ('{elbow:max}°', 'elbow bend, held all rep'), ('2.5 s', 'lowering')]
    show = {'lean': {'view': 'front', 'mark': ['spine02']}, 'shrug': {'view': 'front', 'mark': ['shoulder01.L'], 'at': 1.4}, 'snap': {'view': 'front', 'mark': ['wrist.L']}}
    RUSH = through((2.7, 1), (2.85, 0.9), (3.2, 0.0), (3.34, 0.07), (3.5, 0), (5.2, 0))
    mistakes = {
        'lean': lambda u, t, ex: {'side': 18 * smooth((u - 0.2) / 0.5), 'shift': 0.065 * smooth((u - 0.2) / 0.5), 'high': 80},
        'shrug': lambda u, t, ex: {'hike': 21 * smooth(u * 3.2)},
        'snap': lambda u, t, ex: {'u': u if t < 2.7 else float(ex.RUSH(t)), 'side': 8 * np.exp(-((t - 3.28) / 0.16) ** 2),
                                  'ahead': 15 + 9 * np.exp(-((t - 3.28) / 0.25) ** 2)},
    }
    guides = [
        {'t': 'bones', 'ids': ['upperarm01.L', 'lowerarm01.L', 'wrist.L'], 'fault': ['snap']},
        {'t': 'bones', 'ids': TRUNK, 'view': 'front', 'fault': ['lean']},
        {'t': 'tag', 'at': [0.26, 0.76, 0], 'text': 'Arm {raise}°', 'view': 'front', 'from': 0.4,
         'wrong': {'lean': 'Body tilted', 'shrug': 'Shoulder up', 'snap': 'Too fast'}},
    ]

    def setup(self, b):
        self.gear = Gear()
        w = self.gear.world
        self.tower = tower(self.gear, (-0.67, 0, 0.14), LEFT, 0.15, 2.1)
        # A grab rail on the front post for the free hand.
        self.rail = np.array([-0.580, 1.16, 0.34])
        w.tube([self.rail + [-0.06, 0.13, 0], self.rail + [0, 0.13, 0], self.rail - [0, 0.13, 0], self.rail - [0.06, 0.13, 0]], 0.014, 'steel', bend=0.03, ghost=False)
        d_handle(self.gear.group('handle'))
        self.gear.cable(self.tower['out'], ('handle', (0, 0, 0.150)))

    def pose(self, b, u, t, k):
        u = u if k.u is None else k.u
        feet = {s: b.foot(s, k.width, 0, toes=k.toes) for s, _ in SIDES}
        b.stand(feet, rz(k.side * 0.2) @ rx(k.lean * 0.6), rz(k.side) @ rx(k.lean), head=rz(k.side * 0.7 - k.hike * 0.25), knee=k.knee, z=self.hips, x=k.shift)
        b.blades(retract=5)
        b.bias['L'][1] = k.hike
        lift, ahead = np.radians(mix(k.low, k.high, u)), np.tan(np.radians(k.ahead))
        arm = b.way('L', np.sin(lift), -np.cos(lift), ahead, frame=rz(k.side * 0.5))
        point, axis, _ = b.bend('L', arm, FORWARD, k.elbow, turn=mix(-25, 5, u), radius=0.0155)
        b.hold('R', self.rail, UP, None, FORWARD + LEFT, unit([-0.4, -1, -0.3]), radius=0.014)
        line = self.tower['out'] - point
        z = unit(line - axis * (line @ axis))
        frame = np.stack([np.cross(axis, z), axis, z], axis=1)
        return {'handle': (point, frame), **self.pulled(self.tower, point + z * 0.15)}

    def measure(self, b, u, t):
        return {'raise': lift_of(b), 'elbow': b.elbow_angle('L')}


class FrontRaise(Standing):
    id = 'front-raise'
    clock = LateralRaise.clock
    defaults = {**Standing.defaults, 'width': 0.175, 'knee': 5, 'lean': 1.0, 'low': 15.5, 'high': 90, 'elbow': 10, 'hips': 0.0, 'poke': 0.0, 'u': None}
    numbers = [('{raise:max}°', 'arm height, level with shoulders'), ('{elbow:max}°', 'elbow bend, held all rep'), ('2 s', 'lowering')]
    views = {'front': {'azimuth': 0, 'polar': 75}, 'quarter': {'azimuth': 38, 'polar': 73}}      # high enough to see the front of the shoulders over raised arms
    show = {'lean': {'mark': ['spine03'], 'at': 1.2}, 'shrug': {'view': 'back', 'mark': ['shoulder01.L', 'shoulder01.R'], 'at': 1.7}, 'drop': {'mark': ['wrist.L']}}
    THROW = through((0, 0), (0.8, 0), (1.35, 0.97), (1.6, 1), (2.8, 1), (4.5, 0), (4.8, 0))
    FALL = through((2.8, 1), (2.95, 0.88), (3.22, -0.02), (3.42, 0.14), (3.66, 0.0), (3.8, 0.02), (4.0, 0), (4.8, 0))
    mistakes = {
        'lean': lambda u, t, ex: {'u': float(ex.THROW(t)), 'lean': 1 - 18 * np.sin(np.pi * min(ex.THROW(t) * 0.78, 1)) ** 0.8,
                                  'hips': 0.07 * np.sin(np.pi * min(ex.THROW(t) * 0.78, 1)) ** 0.8},
        'shrug': lambda u, t, ex: {'shrug': 20 * smooth((u - 0.12) / 0.3), 'poke': 14 * smooth((u - 0.12) / 0.3)},
        'drop': lambda u, t, ex: {'u': u if t < 2.8 else float(ex.FALL(t))},
    }

    def setup(self, b):
        self.gear = Gear()
        for s, _ in SIDES:
            dumbbell(self.gear.group(f'bell{s}'), 8)
        self.pose(b, 1.0, 0.0, Values(self.defaults))
        elbow = b.position('lowerarm01.L')
        self.guides = [
            {'t': 'line', 'a': [0.2, elbow[1], 0.05], 'b': [0.2, elbow[1], 0.85], 'view': 'side'},
            {'t': 'bones', 'ids': ARM, 'both': 1},
            {'t': 'bones', 'ids': TRUNK, 'view': 'side', 'fault': ['lean']},
            {'t': 'tag', 'at': [0, 1.0, 0.20], 'text': 'Arms {raise}°', 'view': 'side', 'from': 0.5, 'take': 'good'},
            fault([0, 0.95, 0.50], lean='Leaning back', drop='Dropped too fast'),
            fault([0.22, 1.0, 0], view='front', when={'from': 0.3}, shrug='Shoulders up'),
        ]

    def pose(self, b, u, t, k):
        u = u if k.u is None else k.u
        feet = {s: b.foot(s, k.width, 0, toes=k.toes) for s, _ in SIDES}
        b.stand(feet, rx(min(k.lean, 0) * 0.2 + 0.6), rx(k.lean), knee=k.knee, z=-0.004 - 0.020 * u + k.hips)
        poke(b, k.poke)
        b.blades(retract=5, raise_=k.shrug)
        lift = np.radians(mix(k.low, k.high, u))
        places = {}
        for s, sign in SIDES:
            arm = unit([-sign * 0.02, -np.cos(lift), np.sin(lift)])
            toward = np.array([-sign * 0.64, np.sin(lift) * 0.77, np.cos(lift) * 0.77])       # elbows point out and down
            point, _, frame = b.bend(s, arm, toward, k.elbow, turn=mix(-50, -42, u), radius=0.0165)
            places[f'bell{s}'] = (point, frame)
        return places

    def measure(self, b, u, t):
        return {'raise': lift_of(b), 'elbow': b.elbow_angle('L'), 'lean': b.lean()}


class RearDeltFly(Exercise):
    id = 'rear-delt-fly'
    clock = LateralRaise.clock
    defaults = dict(lean=75.0, knee=20.0, low=2.0, high=90.0, ahead=0.0, elbow=15.0, round_back=0.0)
    numbers = [('{lean:start}°', 'torso lean from upright'), ('{sweep:max}°', 'arm sweep to shoulder height'),
               ('{elbow:max}°', 'elbow bend, held all rep'), ('2 s', 'lowering')]
    show = {'upright': {'mark': ['spine02']}, 'jerk': {'mark': ['spine02']}, 'round': {'mark': ['spine04']}}
    views = {'quarter': {'azimuth': 38, 'polar': 68}, 'back': {'azimuth': 180, 'polar': 58}}     # from above, where the working muscles are
    include = [(0, 1.60, 0.30)]                         # room for his head when he stands too upright
    JERK = through((0, 0), (0.7, 0), (1.15, 1), (2.6, 0.85), (4.2, 0), (4.8, 0))
    mistakes = {
        'upright': lambda u, t, ex: {'lean': 75 - 34 * lasting(ex, t, 0.8), 'ahead': 28 * lasting(ex, t, 0.8)},
        'jerk': lambda u, t, ex: {'lean': 75 - 20 * float(ex.JERK(t)), 'knee': 20 - 11 * float(ex.JERK(t))},
        'round': lambda u, t, ex: {'round_back': 36 * lasting(ex, t, 0.8) * (1 - 0.25 * u)},
    }
    guides = [
        {'t': 'bones', 'ids': ['root', 'spine04', 'spine03', 'spine02', 'spine01', 'neck01'], 'view': 'side', 'fault': ['upright', 'jerk', 'round']},
        {'t': 'bones', 'ids': ARM, 'view': 'front', 'both': 1},
        {'t': 'tag', 'at': beside('spine02', 0, 0.24), 'text': 'Torso {lean}°', 'view': 'side', 'side': -1,
         'wrong': {'upright': 'Too upright', 'jerk': 'Chest jerks up', 'round': 'Back rounded'}},
        {'t': 'tag', 'at': [0.10, 1.40, 0], 'text': 'Arms {sweep}°', 'view': 'front', 'from': 0.5},
    ]

    def setup(self, b):
        self.gear = Gear()
        for s, _ in SIDES:
            dumbbell(self.gear.group(f'bell{s}'), 6)
        self.hip = -0.15
        self.pose(b, 0.0, 0.0, Values(self.defaults))

    def body(self, b, k, z):
        """Bent at the hips with a flat back and the neck in line with it."""
        feet = {s: b.foot(s, 0.15, 0, toes=3) for s, _ in SIDES}
        b.stand(feet, rx(k.lean + 4 - k.round_back * 0.8), rx(k.lean - 4 + k.round_back * 0.45), head=rx(k.lean * 0.78 - 2 + k.round_back * 0.75), knee=k.knee, z=z)

    def arms(self, b, u, k):
        b.blades(retract=mix(-8, 13, smooth((u - 0.45) / 0.55)), raise_=-3)
        places, lift = {}, np.radians(mix(k.low, k.high, u))
        for s, sign in SIDES:
            # The small elbow bend points the forearms inwards at the bottom, down at the top, and always a little towards the head.
            bend = np.array([-sign * np.cos(lift), -np.sin(lift), 0]) * 0.82 + FORWARD * 0.57
            point, _, frame = b.bend(s, raised(b, s, np.degrees(lift), k.ahead), bend, k.elbow, turn=mix(55, 47, u), radius=0.0165)
            places[f'bell{s}'] = (point, frame)
        return places

    def pose(self, b, u, t, k):
        def build(z):
            self.hip = z
            self.body(b, k, z)
            places = self.arms(b, u, k)
            return places, [(6, at) for at, _ in places.values()]
        return b.balance(build, self.hip, over=0.062, rounds=12)

    def measure(self, b, u, t):
        return {'lean': b.lean(), 'sweep': lift_of(b), 'elbow': b.elbow_angle('L'), 'knee': b.knee_angle('L')}


class UprightRow(Standing):
    """The elbows lead up and out; the forearms hang from them and the bar slides up close to the body."""

    id = 'upright-row'
    clock = Rep('lift-first', ready=0.8, first=1.5, hold=0.3, second=2.0)
    defaults = {**Standing.defaults, 'width': 0.15, 'knee': 5, 'lean': 1.0, 'high': 85.0, 'ahead': 25.0, 'grip': 0.28, 'kink': -13.0, 'away': 0.0, 'wobble': 0.0, 'u': None}
    first_view = 'front'
    numbers = [('{raise:max}°', 'highest arm angle'), ('{elbow:max}°', 'elbow bend at the top'), ('2 s', 'lowering')]
    show = {'high': {'view': 'front', 'mark': ['lowerarm01.L', 'lowerarm01.R']}, 'narrow': {'view': 'front', 'mark': ['wrist.L', 'wrist.R'], 'at': 2.4},
            'swing': {'mark': ['spine02'], 'at': 1.2}}
    HEAVE = {'lean': through((0, 1), (0.35, 1.5), (0.8, 14), (1.2, -12), (1.9, -4), (2.6, 1), (4.6, 1)),
             'knee': through((0, 5), (0.35, 6), (0.8, 24), (1.15, 4), (1.6, 7), (2.2, 5), (4.6, 5)),
             'away': through((0, 0), (0.45, 0), (1.05, 0.13), (1.6, 0.03), (2.1, 0), (4.6, 0)),
             'u': through((0, 0), (0.78, 0), (1.5, 0.95), (1.8, 1), (2.6, 1), (4.0, 0), (4.6, 0))}
    mistakes = {
        'high': lambda u, t, ex: {'high': 118.0, 'shrug': 15 * u, 'kink': -13 - 19 * smooth(u)},
        'narrow': lambda u, t, ex: {'grip': 0.09, 'ahead': 60.0, 'high': 92.0, 'kink': -13 - 25 * smooth(u * 1.4),
                                    'away': 0.012 + 0.016 * smooth(u / 0.5),        # room for the thumbs
                                    'wobble': 3.5 * lasting(ex, t) * np.sin(2 * np.pi * t / 1.15)},
        'swing': lambda u, t, ex: {name: float(curve(t)) for name, curve in ex.HEAVE.items()},
    }

    def setup(self, b):
        self.gear = Gear()
        barbell(self.gear.group('bar'), (10,), shaft=0.56, sleeve=0.22, text=False)
        k = Values(self.defaults)
        # The bar rises in one straight line that just clears the thighs, the waistband and the ribs.
        self.stand(b, k)
        skin = np.concatenate([b.skinned(b.front()), b.skin(*[b.mesh['shorts'][n] for n in ('position', 'index', 'weight')])])
        self.line = skin[(skin[:, 1] > 0.78) & (skin[:, 1] < 1.24)][:, 2].max() + 0.0145 + 0.004
        self.pose(b, 1.0, 0.0, k)
        top = b.position('upperarm01.L')[1]
        self.guides = [
            {'t': 'line', 'a': [0.18, top, 0.1], 'b': [0.62, top, 0.1], 'view': 'front', 'both': 1},
            {'t': 'bones', 'ids': ARM, 'both': 1, 'fault': ['high', 'narrow']},
            {'t': 'bones', 'ids': TRUNK, 'view': 'side', 'take': 'swing', 'fault': ['swing']},
            {'t': 'path', 'group': 'bar', 'view': 'side'},
            {'t': 'tag', 'at': [0.22, 0.58, 0], 'text': 'Arms {raise}°', 'view': 'front', 'from': 0.3, 'wrong': {'high': 'Elbows too high', 'narrow': 'Hands too close'}},
            fault([0, 1.20, -0.12], -1, swing='Body swings'),
        ]

    def pose(self, b, u, t, k):
        u = u if k.u is None else k.u
        self.stand(b, k)
        b.blades(retract=4, raise_=-3 + k.shrug)
        z, long = self.line + b.PALM + 0.0145 + k.away, b.fore + b.HAND
        tilt, arms = rz(k.wobble), {}
        for s, sign in SIDES:
            shoulder = b.blade(s, raised(b, s, 18, 70))
            hanging = np.array([sign * k.grip, 0, z]) - shoulder * [1, 0, 1]
            hanging[1] = -np.sqrt(b.upper ** 2 + long ** 2 + 2 * b.upper * long * np.cos(np.radians(7)) - hanging @ hanging)
            hanging = axis_angle(FORWARD, sign * 4) @ hanging           # nearly straight at the start, elbows pointing out
            upper = slerp_dir(hanging, raised(b, s, k.high, k.ahead), u)
            elbow, along = b.blade(s, upper) + upper * b.upper, -UP
            for _ in range(8):                                          # the forearm slopes just enough to meet the bar
                flat = np.array([sign * k.grip, 0, z]) - along * b.HAND * [1, 0, 1] - elbow * [1, 0, 1]
                flat *= min(1, 0.985 * b.fore / np.linalg.norm(flat))
                fore = flat / b.fore - UP * np.sqrt(1 - flat @ flat / b.fore ** 2)
                along = axis_angle(FORWARD, -sign * mix(8, k.kink, u)) @ fore       # most of the way back to square with the bar
            arms[s] = place_arm(b, s, upper, fore, along, -FORWARD, tilt @ LEFT, unit([sign, 0.3, 0.0]))
        bar = (arms['L'] + arms['R']) / 2
        return {'bar': (bar, tilt)}

    def measure(self, b, u, t):
        return {'raise': lift_of(b), 'elbow': b.elbow_angle('L'), 'lean': b.lean()}


class FacePull(Standing):
    """Each half of the rope is taut between a hand and the clip on the end of the cable."""

    id = 'face-pull'
    clock = Rep('lift-first', ready=0.7, first=1.5, hold=0.5, second=2.5)
    defaults = {**Standing.defaults, 'width': 0.15, 'toes': 3, 'knee': 15, 'lean': 0.0, 'far': 88.0, 'lift': 90.0, 'bend': 120.0, 'turn_up': 55.0, 'hips': 0.0}
    half = 0.247                                        # rope from the thumb side of the hand to the clip
    views = {'front': {'azimuth': 20, 'polar': 82}}     # past the edge of the machine he faces
    include = [(0, 1.55, 1.36), (0, 1.25, -0.42)]       # the tower's front, and room for elbows that travel behind him
    numbers = [('{level:far}°', 'upper arms, level with shoulders'), ('{elbow:far}°', 'elbow bend at the end'), ('2.5 s', 'return')]
    show = {'rock': {'mark': ['spine02']}, 'low': {'mark': ['lowerarm01.L']}, 'turn': {'mark': ['wrist.L']}}
    ROCK = through((0, 0), (0.6, 0), (1.35, -23), (2.6, -21), (3.7, 9), (4.6, 3), (5.2, 0))
    mistakes = {
        'rock': lambda u, t, ex: {'lean': float(ex.ROCK(t)), 'hips': -0.0042 * min(float(ex.ROCK(t)), 0), 'far': 50.0, 'bend': 82.0, 'turn_up': 10.0},
        'low': lambda u, t, ex: {'lift': 45.0, 'far': 118.0, 'bend': 128.0, 'turn_up': 40.0},
        'turn': lambda u, t, ex: {'turn_up': -20.0, 'bend': 96.0},
    }
    guides = [
        {'t': 'bones', 'ids': ARM, 'both': 1, 'fault': ['low', 'turn']},
        {'t': 'bones', 'ids': TRUNK, 'view': 'side', 'fault': ['rock']},
        {'t': 'tag', 'at': beside('spine03', 0.15), 'text': 'Elbow {elbow}°', 'view': 'side', 'from': 0.3,
         'wrong': {'low': 'Elbow too low', 'turn': 'Hands too low', 'rock': 'Body rocking'}},
        {'t': 'tag', 'at': [0.14, 1.15, 0.1], 'text': 'Elbows level', 'view': 'front', 'from': 0.5, 'tone': 'brass',
         'wrong': {'low': 'Elbows too low', 'turn': 'Hands too low'}},
    ]

    def setup(self, b):
        self.gear = Gear()
        self.tower = tower(self.gear, (0, 0, 1.45), -FORWARD, 1.52, 2.2)
        for s, _ in SIDES:
            hand = self.gear.group(f'rope{s}')         # the part inside the fist, with a rubber stop at the little-finger end
            hand.rod((0, -0.052, 0), (0, 0.052, 0), 0.0135, 'rope', round_=True, ghost=False)
            hand.lathe([(0.001, -0.028), (0.019, -0.026), (0.023, -0.018), (0.023, 0.0), (0.0135, 0.008)], (0, -0.052, 0), (0, 1, 0), 'rubber', ghost=False)
            self.gear.cable((f'rope{s}', (0, 0.047, 0)), ('clip', (0, 0, 0)), r=0.0130, m='rope')
        clip = self.gear.group('clip')
        clip.rod((0, -0.022, 0), (0, 0.022, 0), 0.0215, 'chrome', round_=True, ghost=False)
        ring(clip, (0, 0.040, 0))
        self.gear.cable(self.tower['out'], ('clip', (0, 0.062, 0)))

    def pose(self, b, u, t, k):
        feet = {s: b.foot(s, k.width, 0, toes=k.toes) for s, _ in SIDES}
        b.stand(feet, rx(k.lean * 0.6), rx(k.lean), head=rx(k.lean * 0.4), knee=k.knee, z=-0.022 + k.hips)
        b.blades(retract=mix(-10, 15, smooth(u * 1.5)), raise_=-6 * u)              # the shoulder blades start the pull
        v = np.clip((u - 0.06) / 0.94, 0, 1)
        sweep, lift = np.radians(mix(-6, k.far, v)), mix(91, k.lift, v)
        elbow, up = mix(5, k.bend, 1 - (1 - v) ** 1.6), np.radians(k.turn_up * smooth((v - 0.55) / 0.45))
        places, ends = {}, []
        for s, sign in SIDES:
            upper = raised(b, s, lift, 90 - np.degrees(sweep))
            level = np.array([-sign * np.cos(sweep), 0, np.sin(sweep)])
            point, axis, frame = b.bend(s, upper, level * np.cos(up) + UP * np.sin(up), elbow, turn=0, radius=0.0135)
            places[f'rope{s}'] = (point, frame)
            ends.append(point + axis * 0.047)
        middle = (ends[0] + ends[1]) / 2
        spread = np.linalg.norm(ends[0] - ends[1]) / 2
        clip = middle + unit(self.tower['out'] - middle) * np.sqrt(max(self.half ** 2 - spread ** 2, 1e-4))
        turn = pointing(clip, self.tower['out'])
        return {**places, 'clip': (clip, turn), **self.pulled(self.tower, clip + turn @ np.array([0, 0.062, 0]))}

    def measure(self, b, u, t):
        return {'level': lift_of(b), 'elbow': b.elbow_angle('L'), 'lean': b.lean()}


class Shrug(Standing):
    id = 'shrug'
    clock = Rep('lift-first', ready=0.8, first=1.5, hold=1.0, second=2.0)
    defaults = {**Standing.defaults, 'width': 0.15, 'toes': 4, 'knee': 4, 'lean': 1.0, 'low': -6.0, 'high': 13.5, 'back': 3.0, 'elbow': 0.4,
                'poke': 0.0, 'nod': 0.0, 'swing': 0.0, 'u': None}
    first_view = 'front'
    numbers = [('{rise:max} cm', 'shoulder lift'), ('{elbow:max}°', 'elbow bend'), ('1 s', 'hold at the top'), ('2 s', 'lowering')]
    show = {'roll': {'mark': ['shoulder01.L']}, 'short': {'view': 'front', 'mark': ['shoulder01.L', 'shoulder01.R']}, 'chin': {'mark': ['head']}}

    @staticmethod
    def rolling(u, t, ex):
        """The shoulders draw a circle: forwards on the way up, backwards on the way down, with the weights swinging along."""
        angle = 2 * np.pi * smooth((t - 0.8) / 4.2)
        return {'u': (1 - np.cos(angle)) / 2, 'back': 3 - 16 * np.sin(angle), 'swing': 4 * np.sin(angle)}

    @staticmethod
    def bouncing(u, t, ex):
        """Six quick half reps, each started with a dip of the knees."""
        beat = max(t - 0.5, 0) / 0.8 % 1
        up = np.sin(np.pi * beat) ** 2
        dip = np.exp(-((beat - 0.98) / 0.13) ** 2) + np.exp(-((beat + 0.02) / 0.13) ** 2) if 0.7 < t < 5.2 else 0.0
        return {'u': 0.32 * up, 'elbow': 0.4 + 13 * up, 'knee': 4 + 9 * dip}

    mistakes = {
        'roll': rolling,
        'short': bouncing,
        'chin': lambda u, t, ex: {'poke': 30 * smooth(u), 'nod': -10 * smooth(u)},
    }
    guides = [
        {'t': 'path', 'group': 'bellL', 'view': 'side'},
        {'t': 'line', 'a': [0.21, 1.30, 0.035], 'b': [0.21, 1.80, 0.035], 'view': 'side'},
        {'t': 'tag', 'at': [0.20, 1.64, 0], 'text': 'Up {rise} cm', 'view': 'front', 'from': 0.2, 'tone': 'brass', 'wrong': {'short': 'Too short'}},
        fault(beside('upperarm01.*', -0.10), -1, roll='Shoulders circle'),
        fault([0, 1.62, 0.21], chin='Chin forward'),
    ]

    def setup(self, b):
        self.gear = Gear()
        for s, _ in SIDES:
            dumbbell(self.gear.group(f'bell{s}'), 14)

    def pose(self, b, u, t, k):
        u = u if k.u is None else k.u
        self.stand(b, k)
        if k.poke:
            poke(b, k.poke, k.nod)
        b.blades(retract=k.back, raise_=mix(k.low, k.high, u))
        places = {}
        for s, _ in SIDES:
            arm = unit(raised(b, s, 8.5, 20) + FORWARD * np.tan(np.radians(k.swing)))
            point, _, frame = b.bend(s, arm, FORWARD, k.elbow, turn=0, radius=0.0165)
            places[f'bell{s}'] = (point, frame)
        return places

    def measure(self, b, u, t):
        tip = b.position('upperarm01.L')[1]
        self.bottom = tip if u == 0 and not hasattr(self, 'bottom') else getattr(self, 'bottom', tip)
        return {'rise': (tip - self.bottom) * 100, 'elbow': b.elbow_angle('L')}
